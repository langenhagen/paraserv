#!/usr/bin/env python3
r"""Listen to the microphone and type each spoken turn into the active CLI.

Silero VAD (vad.py) cuts the microphone stream at pauses of
settings.MIN_SILENCE_MS. Each turn goes to the Parakeet server, and the transcript
goes to the inject socket of the newest running wrapper.
Enter follows right away if the turn ends with settings.SUBMIT_KEYWORD, and
otherwise after settings.SUBMIT_SILENCE_MS of silence, unless the last turn ends
with settings.HOLD_PHRASE. Neither the keyword nor the phrase is sent to the CLI.
A turn that ends with settings.CLEAR_PHRASE clears the whole prompt field with
Ctrl+U instead.
Enter, hold, and clear each play their sound (settings.SUBMIT_SOUND,
settings.HOLD_SOUND, settings.CLEAR_SOUND) when configured.

Two settings ignore short utterances. settings.MIN_SPEECH_MS drops a turn with
too little speech before transcription (vad.py), so nothing is typed.
settings.MIN_SUBMIT_CHARS keeps a short transcript that passed it from
triggering the Enter after settings.SUBMIT_SILENCE_MS.

While a turn is still running, every settings.PARTIAL_SECONDS of new speech
re-transcribes the audio so far and shows it in the prompt field as a
provisional transcript: backspace over the previous provisional text, then
type the new one. The pause at the end of the turn replaces it with the
final transcript the same way. settings.PARTIAL_SECONDS = 0 disables
provisional transcripts.

While the active wrapper's marker file exists, the listener discards the
microphone audio and drops an unfinished turn together with its provisional
transcript. Ctrl+\ in that wrapper creates or removes its own marker file.
A turn that ends with settings.PAUSE_PHRASE creates it for the active wrapper:
the listener types the text before the phrase as usual, drops the phrase, and
pauses. The active wrapper is the one whose inject socket was created last.

The listener reloads config.py when the file changes, so listener settings,
replacements, and keyphrases apply without a restart. If the new config.py
fails to load, the listener logs the error and keeps the old settings.

All personal settings, replacements, and keyphrase actions live in the
gitignored config.py next to this listener; config.sample.py documents them.
A turn ending with a phrase from settings.KEYPHRASES runs its action instead
of typing the phrase.

pclaude, popencode, pollama, and ppi start the listener detached. A lock file
ensures that at most one listener per user runs, so sessions of these wrappers
share one microphone. The listener exits once no wrapper is running.
If closing the microphone stream hangs, for example in a Core Audio deadlock
when the default input device changes at that moment, the listener force-exits
after STREAM_CLOSE_TIMEOUT_S so that it does not keep the microphone open.

Usage:

    listener.py      listen until no wrapper is running anymore
"""

import logging
import os
import re
import shutil
import socket
import subprocess  # nosec B404
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from pathlib import Path

import numpy as np
import sounddevice as sd

import settings
from parakeet_client import connect_or_start_server, transcribe
from paraserv_protocol import (
    INJECT_SOCKET_GLOB,
    LISTENER_LOCK_PATH,
    SAMPLE_RATE,
    STATE_DIR,
    acquire_single_instance_lock,
    ensure_state_dir,
    paused_path_for_inject,
)
from vad import SpeechSegmenter

# Check this often whether any wrapper still runs.
SESSION_CHECK_INTERVAL_S = 2.0

# Force-exit if closing the microphone stream takes longer than this.
STREAM_CLOSE_TIMEOUT_S = 5.0

# Check this often whether config.py changed.
FILE_CHECK_INTERVAL_S = 5.0

# The terminal's delete-previous-character keystroke, same as a real backspace.
BACKSPACE = b"\x7f"

# Ctrl+U: both CLIs delete one line of the prompt field, as shown on screen.
# Text longer than the terminal is wide continues on the next line, so a long
# message fills several. 50 Ctrl+U clear messages of up to 50 lines, also text
# typed by hand; extra ones on an empty prompt do nothing. In Claude Code,
# Ctrl+Y brings the whole text back. Claude Code ignores 100 in one write as a
# paste.
CLEAR_PROMPT = b"\x15" * 50

# Linux sound players in order of preference, with their quiet-mode flags.
LINUX_PLAYERS = {
    "paplay": [],
    "pw-play": [],
    "aplay": [],
    "ffplay": ["-nodisp", "-autoexit", "-loglevel", "quiet"],
}

CONFIG_PATH = settings.CONFIG_PATH

logger = logging.getLogger("paraserv-listener")


class NoWrapperError(Exception):
    """No wrapper accepts connections anymore, so the listener has nothing to type into."""


def _connect_inject(path: Path) -> socket.socket | None:
    """Connect to a wrapper inject socket; remove it and return None if stale."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(str(path))
    except FileNotFoundError:
        sock.close()
        return None
    except ConnectionRefusedError:
        # No process listens anymore: the wrapper was killed before cleaning up.
        sock.close()
        logger.info("removing stale socket %s", path)
        path.unlink(missing_ok=True)
        return None
    return sock


def _inject_paths_newest_first() -> list[Path]:
    """Return wrapper inject socket paths, newest first."""
    # A socket can vanish between glob() and stat() when its wrapper exits.
    with_times = []
    for path in STATE_DIR.glob(INJECT_SOCKET_GLOB):
        with suppress(FileNotFoundError):
            with_times.append((path.stat().st_mtime, path))
    return [path for _, path in sorted(with_times, reverse=True)]


def _active_paused_path() -> Path | None:
    """Return the pause marker of the wrapper receiving speech, or None."""
    paths = _inject_paths_newest_first()
    return paused_path_for_inject(paths[0]) if paths else None


def _connect_newest_inject() -> socket.socket | None:
    """Connect to the newest live wrapper inject socket, or return None."""
    for path in _inject_paths_newest_first():
        if (sock := _connect_inject(path)) is not None:
            return sock
    return None


def _send(data: bytes) -> None:
    """Send data to the newest wrapper; raise NoWrapperError if none is running."""
    if (sock := _connect_newest_inject()) is None:
        raise NoWrapperError
    with sock:
        sock.sendall(data)


def _play_sound(sound: str | None, name: str) -> None:
    """Play a configured sound file, if any, without blocking the listener.

    name is the setting's name, used in log messages.
    """
    if not sound:
        return
    sound_path = Path(sound).expanduser()
    if not sound_path.is_absolute():
        sound_path = Path(__file__).resolve().parent / sound_path
    if not sound_path.is_file():
        logger.warning("%s not found: %s", name, sound_path)
        return

    if sys.platform == "darwin":
        command = ["afplay", str(sound_path)]
    else:
        player = next((name for name in LINUX_PLAYERS if shutil.which(name)), None)
        if player is None:
            logger.warning("no audio player found for %s: %s", name, sound_path)
            return
        command = [player, *LINUX_PLAYERS[player], str(sound_path)]

    try:
        # Detached fire-and-forget: the listener must not wait for the player.
        subprocess.Popen(  # noqa: S603  # nosec B603
            command,  # pylint: disable=consider-using-with
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
    except OSError as error:
        logger.warning("failed to play %s %s: %s", name, sound_path, error)


def _send_enter() -> None:
    """Play the submit sound and send Enter to the newest wrapper."""
    _play_sound(settings.SUBMIT_SOUND, "SUBMIT_SOUND")
    _send(b"\r")


def _apply_replacements(text: str) -> str:
    """Apply the replacements from config.py; an empty one deletes the phrase."""
    replacements = settings.REPLACEMENTS
    for heard, replacement in sorted(
        replacements.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        suffix = "" if replacement else r",?\s*"
        pattern = rf"(?<!\w){re.escape(heard)}(?!\w){suffix}"
        # Escape backslashes so re.sub inserts the replacement literally.
        literal = replacement.replace("\\", r"\\")
        text = re.sub(pattern, literal, text, flags=re.IGNORECASE)
    return re.sub(r"\s+([,.?!])", r"\1", text).strip()


def _strip_trailing_phrase(text: str, phrase: str) -> tuple[str, bool]:
    """Remove the phrase from the end of text; return the rest and whether it was there.

    Case and punctuation between and after the phrase's words do not matter.
    Commas and spaces before the phrase go too, so for "roger", "Fix it, Roger."
    becomes "Fix it" and "Fix it. Roger." becomes "Fix it.".
    """
    words = r"\W+".join(re.escape(word) for word in phrase.split())
    match = re.search(rf"[\s,]*\b{words}\W*$", text, flags=re.IGNORECASE)
    if match is None:
        return text, False
    return text[: match.start()], True


def _submit_wait_s() -> float:
    """Return how long after a turn ends Enter follows without the submit keyword."""
    extra_silence_s = (settings.SUBMIT_SILENCE_MS - settings.MIN_SILENCE_MS) / 1000
    return max(settings.SUBMIT_DELAY_S, extra_silence_s)


def _type_turn(
    text: str,
    turn_end: float,
    enter_due: float | None,
) -> float | None:
    """Type a finished turn into the newest wrapper and decide when Enter follows.

    Return when to press Enter for the typed text, or None if nothing waits for
    Enter. Raise NoWrapperError if no wrapper is running.
    """
    if settings.CLEAR_PHRASE:
        text, clear_said = _strip_trailing_phrase(text, settings.CLEAR_PHRASE)
        if clear_said:
            _play_sound(settings.CLEAR_SOUND, "CLEAR_SOUND")
            _send(CLEAR_PROMPT)
            return None
    submit_said = hold_said = False
    if settings.SUBMIT_KEYWORD:
        text, submit_said = _strip_trailing_phrase(text, settings.SUBMIT_KEYWORD)
    if settings.HOLD_PHRASE and not submit_said:
        text, hold_said = _strip_trailing_phrase(text, settings.HOLD_PHRASE)
        if hold_said:
            _play_sound(settings.HOLD_SOUND, "HOLD_SOUND")
    if text:
        _send(f"{text} ".encode())
    if submit_said:
        time.sleep(settings.SUBMIT_DELAY_S)
        _send_enter()
        return None
    if hold_said or settings.SUBMIT_SILENCE_MS <= 0:
        return None
    # A short turn alone, such as "Okay.", gets no Enter; it joins the Enter of
    # longer text before it that still waits.
    if (text and len(text) >= settings.MIN_SUBMIT_CHARS) or enter_due is not None:
        return turn_end + _submit_wait_s()
    return None


def _apply_keyphrase(text: str) -> str:
    """Run the action for a trailing keyphrase; return text without the phrase.

    The longest matching phrase wins, so a short phrase cannot shadow a longer
    one. A failing action is logged and the listener carries on.
    """
    for phrase, action in sorted(
        settings.KEYPHRASES.items(),
        key=lambda item: len(item[0]),
        reverse=True,
    ):
        if not phrase.strip():
            continue
        rest, matched = _strip_trailing_phrase(text, phrase)
        if matched:
            logger.info("keyphrase: %r", phrase)
            try:
                action()
            except Exception:  # pylint: disable=broad-exception-caught
                # Keyphrase actions are user code; a failure must not stop the listener.
                logger.exception("keyphrase action failed for %r", phrase)
            return rest
    return text


def _update_partial(shown: str, text: str) -> None:
    """Replace a provisional transcript with a new one in a single write."""
    _send(BACKSPACE * len(shown) + text.encode())


def _require_wrapper() -> None:
    """Raise NoWrapperError unless some wrapper inject socket accepts connections."""
    if (sock := _connect_newest_inject()) is None:
        raise NoWrapperError
    sock.close()


def _force_exit() -> None:
    """Exit without cleanup; the kernel releases the microphone and the lock."""
    logger.error(
        "closing the microphone stream hung for %.0f s; force-exiting",
        STREAM_CLOSE_TIMEOUT_S,
    )
    logging.shutdown()
    os._exit(1)


@contextmanager
def _force_exit_if_close_hangs() -> Iterator[None]:
    """On leaving, start a timer that force-exits unless the process ends first.

    Put it after sd.InputStream in the same with statement: it exits first, so
    the timer runs while the stream closes. Core Audio can deadlock in that
    close, observed when the default input device changed at the same moment.
    """
    try:
        yield
    finally:
        timer = threading.Timer(STREAM_CLOSE_TIMEOUT_S, _force_exit)
        timer.daemon = True
        timer.start()


def listen() -> None:
    """Record, segment, transcribe, and inject until no wrapper runs anymore."""
    try:
        _listen()
    except NoWrapperError:
        logger.info("no wrapper running; exiting")


def _listen() -> None:
    """Run the listening loop; raise NoWrapperError once no wrapper runs."""
    segmenter = SpeechSegmenter(
        settings.MIN_SILENCE_MS,
        settings.MAX_SEGMENT_SECONDS,
        settings.MIN_SPEECH_MS,
    )
    pending_chunks: list[np.ndarray] = []
    lock = threading.Lock()
    partial_shown = ""
    partial_checked_samples = 0
    partial_audio_samples = int(settings.PARTIAL_SECONDS * SAMPLE_RATE)
    paused = False
    # When to press Enter for the typed turns after SUBMIT_SILENCE_MS, or None.
    enter_due: float | None = None

    def callback(
        indata: np.ndarray,
        _frames: int,
        _time: object,
        status: sd.CallbackFlags,
    ) -> None:
        """Collect incoming microphone chunks from the stream callback."""
        if status:
            logger.warning("microphone: %s", status)
        with lock:
            pending_chunks.append(indata[:, 0].copy())

    def drop_partial() -> None:
        """Backspace over the shown provisional transcript and forget it."""
        nonlocal partial_shown, partial_checked_samples
        if partial_shown:
            _update_partial(partial_shown, "")
        partial_shown = ""
        partial_checked_samples = 0

    with (
        sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=callback,
        ),
        _force_exit_if_close_hangs(),
    ):
        logger.info("listening")
        next_session_check = time.monotonic() + SESSION_CHECK_INTERVAL_S
        config_mtime = CONFIG_PATH.stat().st_mtime
        next_file_check = time.monotonic() + FILE_CHECK_INTERVAL_S
        while True:
            sd.sleep(settings.POLL_MS)
            if time.monotonic() >= next_file_check:
                next_file_check = time.monotonic() + FILE_CHECK_INTERVAL_S
                if (mtime := CONFIG_PATH.stat().st_mtime) != config_mtime:
                    config_mtime = mtime
                    if settings.reload():
                        segmenter.set_limits(
                            settings.MIN_SILENCE_MS,
                            settings.MAX_SEGMENT_SECONDS,
                            settings.MIN_SPEECH_MS,
                        )
                        partial_audio_samples = int(
                            settings.PARTIAL_SECONDS * SAMPLE_RATE,
                        )
            with lock:
                fresh = pending_chunks.copy()
                pending_chunks.clear()
            active_paused = _active_paused_path()
            if (active_paused is not None and active_paused.exists()) != paused:
                paused = not paused
                logger.info("paused" if paused else "resumed")
                if paused:
                    segmenter.flush()  # drop the unfinished turn
                    drop_partial()
            if fresh and not paused:
                for segment in segmenter.feed(np.concatenate(fresh)):
                    turn_end = time.monotonic()
                    drop_partial()
                    text = _apply_replacements(transcribe(segment))
                    text = _apply_keyphrase(text)
                    logger.info("heard: %r", text)
                    pause_said = False
                    if settings.PAUSE_PHRASE:
                        text, pause_said = _strip_trailing_phrase(
                            text,
                            settings.PAUSE_PHRASE,
                        )
                    enter_due = _type_turn(text, turn_end, enter_due)
                    if pause_said:
                        if (paused_file := _active_paused_path()) is not None:
                            paused_file.touch()
                            paused = True
                            segmenter.flush()  # drop the speech after the phrase
                            logger.info("paused by the pause phrase")
                        break

                current = segmenter.current_segment
                if current is None and partial_shown:
                    # The segmenter dropped the turn for too little speech.
                    drop_partial()
                if (
                    not paused
                    and settings.PARTIAL_SECONDS > 0
                    and current is not None
                    and len(current) - partial_checked_samples >= partial_audio_samples
                ):
                    partial_checked_samples = len(current)
                    partial_text = _apply_replacements(transcribe(current))
                    if partial_text != partial_shown:
                        _update_partial(partial_shown, partial_text)
                        partial_shown = partial_text
            # Speaking again before enter_due adds the new turn to the same prompt.
            if (
                enter_due is not None
                and time.monotonic() >= enter_due
                and segmenter.current_segment is None
            ):
                enter_due = None
                _send_enter()
            if time.monotonic() >= next_session_check:
                _require_wrapper()
                next_session_check = time.monotonic() + SESSION_CHECK_INTERVAL_S


def main() -> None:
    """Start the Parakeet server if needed, then listen."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ensure_state_dir()
    lock_file = acquire_single_instance_lock(LISTENER_LOCK_PATH)
    if lock_file is None:
        logger.info("another listener is already running; exiting")
        return
    with lock_file:
        # Load the model before the first turn, not during it.
        connect_or_start_server().close()
        listen()


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        main()

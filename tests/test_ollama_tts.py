"""Tests for ollama_tts with a fake qtts that appends its stdin to a file."""

import sys

import pytest

import ollama_tts
from ollama_tts import ResponseSpeaker, _clean, _to_prose

# One chat turn as the PTY delivers it: prompt with echo, spinner, reply, next prompt.
TURN = (
    "\x1b[?2004h>>> say hi\x1b[K\r\n"
    "⠋ ⠙\r\n"
    "Hello **world**, see [docs](http://x.y).\r\n"
    "\x1b[1mBold\x1b[0m line\r\n"
    "```\r\nnot spoken\r\n```\r\n"
    "- list item\r\n"
    ">>> "
).encode()


@pytest.fixture(name="spoken")
def spoken_fixture(tmp_path, monkeypatch):
    """Return (speaker, output file); the fake qtts writes its stdin to the file."""
    out = tmp_path / "spoken.txt"
    fake = (
        sys.executable,
        "-c",
        "import sys; open(sys.argv[1], 'a').write(sys.stdin.read())",
        str(out),
    )
    monkeypatch.setattr(
        ollama_tts,
        "STOP_PLAYBACK_COMMAND",
        (sys.executable, "-c", "pass"),
    )
    return ResponseSpeaker(command=fake), out


def test_clean_removes_ansi_spinner_and_control():
    """Clean removes ansi spinner and control."""
    assert _clean("\x1b[1;32mhi\x1b[0m ⠋\r\x07") == "hi"
    assert _clean("\x1b]0;title\x07text") == "text"


def test_to_prose_removes_markdown_markers():
    """To prose removes markdown markers."""
    assert _to_prose("## Title") == "Title"
    assert _to_prose("1. **bold** and *em* and `code`") == "bold and em and code"
    assert _to_prose("[link](http://a.b) text") == "link text"


def test_reply_lines_are_streamed_without_prompt_echo_or_ansi(spoken):
    """Reply lines are streamed without prompt echo or ansi."""
    speaker, out = spoken
    speaker(TURN)
    speaker.close()
    assert out.read_text() == "Hello world, see docs.\nBold line\nlist item\n"


def test_chunked_output_gives_the_same_result(spoken):
    """Chunked output gives the same result."""
    speaker, out = spoken
    for start in range(0, len(TURN), 5):
        end = start + 5
        speaker(TURN[start:end])
    speaker.close()
    assert out.read_text() == "Hello world, see docs.\nBold line\nlist item\n"


def test_echo_on_next_line_after_bare_prompt_is_skipped(spoken):
    """Echo on next line after bare prompt is skipped."""
    speaker, out = spoken
    speaker(b">>> \x1b[K\r\nthe echo\r\nreply\r\n")
    speaker.close()
    assert out.read_text() == "reply\n"


def test_muted_speaker_sends_nothing(spoken):
    """Muted speaker sends nothing."""
    speaker, out = spoken
    speaker.toggle_mute()
    speaker(TURN)
    speaker.close()
    assert not out.exists()

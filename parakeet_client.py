#!/usr/bin/env python3
"""Parakeet speech-to-text client that talks to a running parakeet_server.py.

The microphone listener imports transcribe() from here. As a command, it
transcribes a WAV file, shows the server's state, or stops the server. Starts
the server in the background if it is not running; the server then keeps
running after this client exits. The server is never restarted automatically
after a failure.

Usage:

    parakeet_client.py FILE.wav        print the transcript of a 16 kHz mono
                                       16-bit WAV file
    parakeet_client.py --status        show the running server's state
    parakeet_client.py --stop-server   stop the running server, freeing its memory
    parakeet_client.py --help          show help
"""

# CLI output is intentional.
# ruff: noqa: T201

import argparse
import socket
import sys
import time
import wave
from contextlib import suppress
from pathlib import Path
from typing import NoReturn

import numpy as np

from paraserv_protocol import (
    SAMPLE_RATE,
    SERVER_LOG_PATH,
    SERVER_SOCKET_PATH,
    ensure_state_dir,
    read_frame,
    send_frame,
    spawn_detached,
)

SERVER_SCRIPT = Path(__file__).resolve().parent / "parakeet_server.py"
# First start downloads the model if it is not cached yet.
STARTUP_TIMEOUT_S = 600
STARTUP_POLL_INTERVAL_S = 0.1
# A status query waits for a transcription in progress; the server handles one
# request at a time.
STATUS_REPLY_TIMEOUT_S = 30


def _connect() -> socket.socket:
    """Connect to the server socket; raise OSError if no server listens."""
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    try:
        sock.connect(str(SERVER_SOCKET_PATH))
    except OSError:
        sock.close()
        raise
    return sock


def connect_or_start_server() -> socket.socket:
    """Connect to the running server, starting it first if necessary."""
    with suppress(FileNotFoundError, ConnectionRefusedError):
        return _connect()

    ensure_state_dir()
    print(f"paraserv: starting server, log: {SERVER_LOG_PATH}", file=sys.stderr)
    server_process = spawn_detached(SERVER_SCRIPT, SERVER_LOG_PATH)
    deadline = time.monotonic() + STARTUP_TIMEOUT_S
    while True:
        with suppress(FileNotFoundError, ConnectionRefusedError):
            return _connect()
        # Exit code 0 means another server won the start race; keep waiting for it.
        returncode = server_process.poll()
        if returncode not in {None, 0}:
            sys.exit(
                f"paraserv: server exited with code {returncode}, "
                f"see {SERVER_LOG_PATH}",
            )
        if time.monotonic() > deadline:
            sys.exit(
                f"paraserv: server not ready in {STARTUP_TIMEOUT_S} s, "
                f"see {SERVER_LOG_PATH}",
            )
        time.sleep(STARTUP_POLL_INTERVAL_S)


def transcribe(audio: np.ndarray) -> str:
    """Return the transcript of mono float32 audio at SAMPLE_RATE."""
    with connect_or_start_server() as sock, sock.makefile("rb") as rfile:
        send_frame(sock, {"command": "transcribe"}, audio.astype(np.float32).tobytes())
        frame = read_frame(rfile)
    if frame is None:
        sys.exit(f"paraserv: server hung up mid-request, see {SERVER_LOG_PATH}")
    header, _ = frame
    return header["text"]


def stop_server() -> None:
    """Ask the running server to exit; do nothing if none is running."""
    try:
        sock = _connect()
    except FileNotFoundError, ConnectionRefusedError:
        print("paraserv: server is not running", file=sys.stderr)
        return
    with sock, sock.makefile("rb") as rfile:
        send_frame(sock, {"command": "stop"})
        read_frame(rfile)
    print("paraserv: server stopped", file=sys.stderr)


def _format_uptime(seconds: int) -> str:
    """Return an uptime in seconds as days, hours, minutes, and seconds."""
    minutes, sec = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    days, hours = divmod(hours, 24)
    parts = []
    if days:
        parts.append(f"{days}d")
    if hours:
        parts.append(f"{hours}h")
    if minutes:
        parts.append(f"{minutes}m")
    if sec or not parts:
        parts.append(f"{sec}s")
    return " ".join(parts)


def _fail_status(message: str) -> NoReturn:
    """Print a status error and exit with code 1."""
    print(message, file=sys.stderr)
    raise SystemExit(1)


def status() -> None:
    """Print the running server's state; exit 1 if it cannot be queried."""
    try:
        sock = _connect()
    except FileNotFoundError, ConnectionRefusedError:
        _fail_status("paraserv: server is not running")

    with sock, sock.makefile("rb") as rfile:
        sock.settimeout(STATUS_REPLY_TIMEOUT_S)
        try:
            send_frame(sock, {"command": "status"})
            frame = read_frame(rfile)
        except TimeoutError:
            _fail_status(
                f"paraserv: no status reply from the server in "
                f"{STATUS_REPLY_TIMEOUT_S} s, see {SERVER_LOG_PATH}",
            )
        except (OSError, ValueError) as error:
            _fail_status(f"paraserv: bad status reply from the server: {error}")
        if frame is None:
            _fail_status(
                f"paraserv: server hung up before its status reply, "
                f"see {SERVER_LOG_PATH}",
            )
        header = frame[0]
        if header["type"] != "status":
            _fail_status(f"paraserv: unexpected status reply: {header['type']}")
        print(f"server: running (pid {header['pid']})")
        print(f"device: {header['device']}")
        print(f"model: {header['model']}")
        print(f"transcriptions: {header['transcriptions']}")
        print(f"uptime: {_format_uptime(header['uptime_s'])}")
        print(f"log: {header['log']}")


def read_wav(path: str) -> np.ndarray:
    """Return a 16 kHz mono 16-bit WAV file as float32 samples in [-1, 1]."""
    with wave.open(path, "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (
            SAMPLE_RATE,
            1,
            2,
        ):
            sys.exit(f"paraserv: {path} is not a {SAMPLE_RATE} Hz mono 16-bit WAV file")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768


def main() -> None:
    """Transcribe a WAV file, show the server's state, or stop the server."""
    parser = argparse.ArgumentParser(
        description="Transcribe speech with the background Parakeet server.",
    )
    parser.add_argument("file", nargs="?", help="16 kHz mono 16-bit WAV file")
    parser.add_argument(
        "--status",
        action="store_true",
        help="show the running Parakeet server's state and exit",
    )
    parser.add_argument(
        "--stop-server",
        action="store_true",
        help="stop the running Parakeet server and exit",
    )
    args = parser.parse_args()

    if args.status:
        status()
    elif args.stop_server:
        stop_server()
    elif args.file:
        print(transcribe(read_wav(args.file)))
    else:
        parser.print_usage()
        sys.exit(2)


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        main()

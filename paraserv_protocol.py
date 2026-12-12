r"""Shared file locations, process helpers, and message framing for paraserv.

The Parakeet server listens on a Unix domain socket. Every message in both
directions is one frame:

    4 bytes     big-endian length of the JSON header
    N bytes     JSON header (UTF-8)
    M bytes     raw payload; M is the header's "audio_bytes" value (default 0)

Requests (client -> server), one frame per connection:

    {"command": "transcribe", "audio_bytes": M} followed by M bytes of mono
    float32 PCM at SAMPLE_RATE
    {"command": "status"}
    {"command": "stop"}

Responses (server -> client):

    to "transcribe": {"type": "text", "text": "..."}
    to "status": {"type": "status", "pid": 84213,
                  "device": "gpu (MLX ...)", "model": "...",
                  "transcriptions": 42, "uptime_s": 900,
                  "log": ".../parakeet-server.log"}
    to "stop": {"type": "done"}, then the server exits

The server reads frames with read_frame_async and encodes replies with
encode_frame; clients use the blocking read_frame and send_frame.

Each pclaude, popencode, pollama, or ppi process listens on its own inject
socket, STATE_DIR/inject-<pid>.sock. It types the raw UTF-8 bytes of every
connection into the wrapped CLI's prompt field; "\r" submits.

Each wrapper has its own pause marker. While the newest wrapper's marker exists,
the listener discards the microphone audio. Ctrl+\ in a wrapper toggles only
that wrapper's marker; the listener marks the active wrapper when it hears
settings.PAUSE_PHRASE.
"""

import asyncio
import fcntl
import json
import os
import struct
import subprocess  # nosec B404
import sys
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any

if TYPE_CHECKING:
    import io
    import socket

# Parakeet and Silero VAD both take 16 kHz audio.
SAMPLE_RATE = 16000

HEADER_LENGTH = struct.Struct(">I")


def _state_dir() -> Path:
    """Return the per-user directory for the sockets, lock files, and log files.

    Uses $XDG_RUNTIME_DIR on Linux (set by systemd for login sessions and user
    services) and ~/.cache elsewhere, e.g. on macOS.
    """
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR")
    base = Path(runtime_dir) if runtime_dir else Path.home() / ".cache"
    return base / "paraserv"


STATE_DIR = _state_dir()
SERVER_SOCKET_PATH = STATE_DIR / "parakeet-server.sock"
SERVER_LOCK_PATH = STATE_DIR / "parakeet-server.lock"
SERVER_LOG_PATH = STATE_DIR / "parakeet-server.log"
LISTENER_LOCK_PATH = STATE_DIR / "listener.lock"
LISTENER_LOG_PATH = STATE_DIR / "listener.log"
INJECT_SOCKET_GLOB = "inject-*.sock"


def inject_socket_path(pid: int) -> Path:
    """Return the inject socket path of the wrapper process with this pid."""
    return STATE_DIR / f"inject-{pid}.sock"


def paused_path(pid: int) -> Path:
    """Return the pause marker path of the wrapper process with this pid."""
    return STATE_DIR / f"inject-{pid}.paused"


def paused_path_for_inject(socket_path: Path) -> Path:
    """Return the pause marker belonging to an inject socket."""
    return socket_path.with_suffix(".paused")


def ensure_state_dir() -> None:
    """Create the state directory, readable by the current user only."""
    STATE_DIR.mkdir(mode=0o700, parents=True, exist_ok=True)


def acquire_single_instance_lock(lock_path: Path) -> IO[str] | None:
    """Return the locked lock file, or None if another process holds the lock.

    The caller must keep the returned file object open for its lifetime.
    """
    lock_file = lock_path.open("w")  # stays open to hold the lock
    try:
        fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_file.close()
        return None
    return lock_file


def spawn_detached(script: Path, log_path: Path) -> subprocess.Popen[bytes]:
    """Run a Python script in its own session, logging to log_path.

    Ctrl-C in the calling terminal does not reach it, and the caller need not
    wait for it.
    """
    with log_path.open("ab") as log_file:
        # A with block would wait for the process; it must stay detached.
        # Fixed local script, no shell and no untrusted arguments.
        # pylint: disable-next=consider-using-with
        return subprocess.Popen(  # noqa: S603  # nosec B603
            [sys.executable, str(script)],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )


def encode_frame(header: dict[str, Any], audio: bytes = b"") -> bytes:
    """Return one frame with the given JSON header and optional audio payload."""
    if audio:
        header = header | {"audio_bytes": len(audio)}
    header_bytes = json.dumps(header).encode()
    return HEADER_LENGTH.pack(len(header_bytes)) + header_bytes + audio


def send_frame(sock: socket.socket, header: dict[str, Any], audio: bytes = b"") -> None:
    """Send one frame with the given JSON header and optional audio payload."""
    sock.sendall(encode_frame(header, audio))


def _mid_frame_error(received: int, expected_length: int) -> ConnectionError:
    """Return the error for a connection that ended in the middle of a frame."""
    msg = f"connection closed mid-frame ({received} of {expected_length} bytes)"
    return ConnectionError(msg)


def _exactly(data: bytes, expected_length: int) -> bytes:
    """Return data, or raise if the connection ended in the middle of a frame."""
    if len(data) != expected_length:
        raise _mid_frame_error(len(data), expected_length)
    return data


def read_frame(rfile: io.BufferedIOBase) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame; return (header, audio), or None if the peer closed the
    connection cleanly before the frame started.
    """
    length_bytes = rfile.read(HEADER_LENGTH.size)
    if not length_bytes:
        return None
    (header_length,) = HEADER_LENGTH.unpack(_exactly(length_bytes, HEADER_LENGTH.size))
    header = json.loads(_exactly(rfile.read(header_length), header_length))
    audio_length = header.get("audio_bytes", 0)
    audio = _exactly(rfile.read(audio_length), audio_length) if audio_length else b""
    return header, audio


async def _read_exactly_async(reader: asyncio.StreamReader, length: int) -> bytes:
    """Read exactly length bytes; raise if the connection ended before that."""
    try:
        return await reader.readexactly(length)
    except asyncio.IncompleteReadError as error:
        raise _mid_frame_error(len(error.partial), length) from error


async def read_frame_async(
    reader: asyncio.StreamReader,
) -> tuple[dict[str, Any], bytes] | None:
    """Read one frame like read_frame, for asyncio streams."""
    try:
        length_bytes = await reader.readexactly(HEADER_LENGTH.size)
    except asyncio.IncompleteReadError as error:
        if not error.partial:
            return None
        raise _mid_frame_error(len(error.partial), HEADER_LENGTH.size) from error
    (header_length,) = HEADER_LENGTH.unpack(length_bytes)
    header = json.loads(await _read_exactly_async(reader, header_length))
    audio_length = header.get("audio_bytes", 0)
    audio = await _read_exactly_async(reader, audio_length) if audio_length else b""
    return header, audio

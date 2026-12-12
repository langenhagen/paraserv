"""Tests for paraserv_protocol: framing and state-directory helpers."""

import asyncio
import socket
import stat
from pathlib import Path

import pytest

import paraserv_protocol as proto


@pytest.fixture(name="pair")
def pair_fixture():
    """Yield (writer socket, reader file) of a connected socket pair."""
    writer, reader = socket.socketpair()
    rfile = reader.makefile("rb")
    yield writer, rfile
    rfile.close()
    reader.close()
    writer.close()


def test_round_trip_without_audio(pair):
    """Round trip without audio."""
    writer, rfile = pair
    proto.send_frame(writer, {"command": "stop"})
    assert proto.read_frame(rfile) == ({"command": "stop"}, b"")


def test_round_trip_with_audio(pair):
    """Round trip with audio."""
    writer, rfile = pair
    proto.send_frame(writer, {"command": "transcribe"}, b"\x01\x02\x03\x04")
    frame = proto.read_frame(rfile)
    assert frame is not None
    header, audio = frame
    assert header == {"command": "transcribe", "audio_bytes": 4}
    assert audio == b"\x01\x02\x03\x04"


def test_clean_eof_returns_none(pair):
    """Clean eof returns none."""
    writer, rfile = pair
    writer.close()
    assert proto.read_frame(rfile) is None


def test_truncated_header_raises(pair):
    """Truncated header raises."""
    writer, rfile = pair
    writer.sendall(proto.HEADER_LENGTH.pack(50) + b'{"command"')
    writer.close()
    with pytest.raises(ConnectionError):
        proto.read_frame(rfile)


def test_truncated_audio_raises(pair):
    """Truncated audio raises."""
    writer, rfile = pair
    header = b'{"audio_bytes": 8}'
    writer.sendall(proto.HEADER_LENGTH.pack(len(header)) + header + b"123")
    writer.close()
    with pytest.raises(ConnectionError):
        proto.read_frame(rfile)


def test_path_naming():
    """Path naming."""
    assert proto.inject_socket_path(42) == proto.STATE_DIR / "inject-42.sock"
    assert proto.paused_path(42) == proto.STATE_DIR / "inject-42.paused"
    assert proto.paused_path_for_inject(
        proto.inject_socket_path(42),
    ) == proto.paused_path(42)
    assert proto.paused_path_for_inject(Path("/x/inject-7.sock")) == Path(
        "/x/inject-7.paused",
    )


def test_ensure_state_dir_mode(monkeypatch, tmp_path):
    """Ensure state dir mode."""
    state_dir = tmp_path / "a" / "paraserv"
    monkeypatch.setattr(proto, "STATE_DIR", state_dir)
    proto.ensure_state_dir()
    assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
    proto.ensure_state_dir()  # idempotent


def _read_async(data: bytes):
    """Feed data and EOF to read_frame_async; return its result."""

    async def run():
        reader = asyncio.StreamReader()
        reader.feed_data(data)
        reader.feed_eof()
        return await proto.read_frame_async(reader)

    return asyncio.run(run())


def test_async_read_matches_encode_frame():
    """read_frame_async reads what encode_frame wrote."""
    data = proto.encode_frame({"command": "transcribe"}, b"\x01\x02")
    assert _read_async(data) == (
        {"command": "transcribe", "audio_bytes": 2},
        b"\x01\x02",
    )


def test_async_clean_eof_returns_none():
    """read_frame_async returns None on a clean close."""
    assert _read_async(b"") is None


@pytest.mark.parametrize(
    "data",
    [
        proto.HEADER_LENGTH.pack(50)[:2],
        proto.HEADER_LENGTH.pack(50) + b'{"command"',
        proto.encode_frame({"command": "transcribe"}, b"12345678")[:-3],
    ],
    ids=["length", "header", "audio"],
)
def test_async_truncated_frame_raises(data):
    """read_frame_async raises when the connection ends mid-frame."""
    with pytest.raises(ConnectionError):
        _read_async(data)

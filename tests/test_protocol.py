"""Tests for paraserv_protocol: framing and state-directory helpers."""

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

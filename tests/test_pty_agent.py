"""Tests for pty_agent: key handling, the inject socket, and a run() round trip."""
# pylint: disable=protected-access

import os
import pty
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pty_agent
from paraserv_protocol import STATE_DIR, inject_socket_path, paused_path

ROOT = Path(__file__).resolve().parent.parent
DEADLINE_S = 10.0


def _take_pause_keys(data, marker):
    return pty_agent._take_keys(
        data,
        pty_agent.PAUSE_KEYS,
        lambda: pty_agent._toggle(marker),
    )


def test_take_pause_keys_toggles_per_key_and_strips_both_encodings(tmp_path):
    """Take pause keys toggles per key and strips both encodings."""
    marker = tmp_path / "m.paused"
    assert _take_pause_keys(b"a\x1cb", marker) == b"ab"
    assert marker.exists()
    assert _take_pause_keys(b"\x1b[92;5u", marker) == b""
    assert not marker.exists()
    # two keys in one chunk cancel out
    assert _take_pause_keys(b"x\x1c\x1b[92;5uy", marker) == b"xy"
    assert not marker.exists()


def test_take_voice_keys_calls_back_per_key_and_strips_them():
    """Take voice keys calls back per key and strips them."""
    calls = []
    data = b"a\x1db\x1b[93;5uc\x1d"
    keys = pty_agent.VOICE_KEYS
    assert pty_agent._take_keys(data, keys, lambda: calls.append(1)) == b"abc"
    assert len(calls) == 3


def test_read_inject_returns_what_the_client_sent():
    """Read inject returns what the client sent."""
    path = STATE_DIR / "t.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen()
    try:
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(str(path))
        client.sendall("hällo\r".encode())
        client.close()
        assert pty_agent._read_inject(server) == "hällo\r".encode()
    finally:
        server.close()


CHILD_CODE = """
import sys
sys.path.insert(0, {root!r})
import pty_agent
pty_agent._start_listener = lambda: None  # never start a real listener
sys.exit(pty_agent.run("cat", "test"))
"""


def _read_until(fd: int, needle: bytes, seen: bytearray) -> None:
    """Read from fd into seen until needle appears or the deadline passes."""
    deadline = time.monotonic() + DEADLINE_S
    while needle not in seen:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f"timed out waiting for {needle!r}, saw {bytes(seen)!r}"
        if select.select([fd], [], [], min(remaining, 0.1))[0]:
            seen += os.read(fd, 4096)


def _wait_for(condition, what: str) -> None:
    """Wait for."""
    deadline = time.monotonic() + DEADLINE_S
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.02)


def test_run_round_trip_in_a_pty():
    """Run round trip in a pty."""
    runtime_dir = Path(tempfile.mkdtemp(prefix="ps-"))
    master, slave = pty.openpty()
    env = os.environ | {"XDG_RUNTIME_DIR": str(runtime_dir)}
    proc = subprocess.Popen(  # pylint: disable=consider-using-with
        [sys.executable, "-c", CHILD_CODE.format(root=str(ROOT))],
        stdin=slave,
        stdout=slave,
        stderr=slave,
        env=env,
        cwd=ROOT,
    )
    os.close(slave)
    state_dir = runtime_dir / "paraserv"
    sock_path = state_dir / inject_socket_path(proc.pid).name
    marker = state_dir / paused_path(proc.pid).name
    seen = bytearray()
    try:
        _wait_for(sock_path.exists, "inject socket")
        client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        client.connect(str(sock_path))
        client.sendall(b"hello\r")
        client.close()
        _read_until(master, b"hello", seen)

        os.write(master, b"\x1c")
        _wait_for(marker.exists, "pause marker")
        os.write(master, b"\x1c")
        _wait_for(lambda: not marker.exists(), "pause marker removal")

        os.write(master, b"\x04")  # EOF ends cat
        deadline = time.monotonic() + DEADLINE_S
        while proc.poll() is None:  # drain output so the child cannot block
            assert time.monotonic() < deadline, "child did not exit"
            if select.select([master], [], [], 0.1)[0]:
                try:
                    os.read(master, 4096)
                except OSError:
                    break
        assert proc.wait(timeout=DEADLINE_S) == 0
        assert not sock_path.exists()
        assert not marker.exists()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        os.close(master)
        shutil.rmtree(runtime_dir, ignore_errors=True)

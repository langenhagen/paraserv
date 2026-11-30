#!/usr/bin/env python3
r"""Run an interactive CLI with speech input from the microphone listener.

Starts the command in a pseudo-terminal and forwards keystrokes, output, and
window resizes unchanged, so the CLI looks and works as before, typing included.
Also listens on the inject socket STATE_DIR/inject-<pid>.sock and types the text
of every connection into the CLI's prompt field; "\r" submits. Starts the
microphone listener (listener.py) in the background if it is not running.

Ctrl+\ pauses or resumes the listener for this wrapper only: it creates or
removes STATE_DIR/inject-<pid>.paused and does not reach the CLI.
With on_voice_key given, Ctrl+] calls it with the CLI's pid and does not reach
the CLI; the callback decides what muting means for that CLI.

The pclaude.py, popencode.py, pollama.py, and ppi.py entry points call run();
command-line arguments are passed to the wrapped command unchanged. Extra
arguments can be inserted before them. An optional output filter inspects each
chunk of the CLI's output without changing what the terminal shows.
"""

from __future__ import annotations

# CLI output is intentional; the child commands use fixed local arguments.
# ruff: noqa: T201, S603, S606
import fcntl
import os
import pty
import select
import signal
import socket
import subprocess  # nosec B404
import sys
import termios
import tty
from contextlib import suppress
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

from paraserv_protocol import (
    LISTENER_LOG_PATH,
    ensure_state_dir,
    inject_socket_path,
    paused_path,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

LISTENER_SCRIPT = Path(__file__).resolve().parent / "listener.py"
READ_SIZE = 65536
# Upper bound for reading one inject connection, so a stuck sender cannot
# freeze the terminal.
INJECT_READ_TIMEOUT_S = 1.0

# Ctrl+\ as a plain control byte, and as the CSI u sequence that terminals and
# tmux send instead once the wrapped CLI turns on extended key reporting.
PAUSE_KEYS = (b"\x1c", b"\x1b[92;5u")
# Ctrl+] in the same two encodings.
VOICE_KEYS = (b"\x1d", b"\x1b[93;5u")


def _write_all(fd: int, data: bytes) -> None:
    """Write all of data to fd, which may take several writes."""
    while data:
        written = os.write(fd, data)
        data = data[written:]


def _start_listener() -> None:
    """Start the microphone listener detached, logging to LISTENER_LOG_PATH.

    A listener that is already running makes the new one exit right away.
    """
    with LISTENER_LOG_PATH.open("ab") as log_file:
        # A with block would wait for the listener; it must stay detached.
        subprocess.Popen(  # pylint: disable=consider-using-with  # nosec B603
            [sys.executable, str(LISTENER_SCRIPT)],
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,  # Ctrl-C in this terminal must not reach it
        )


def _take_pause_keys(data: bytes, marker: Path) -> bytes:
    r"""Toggle this wrapper's pause once per Ctrl+\ in data; return data without them."""
    for key in PAUSE_KEYS:
        for _ in range(data.count(key)):
            if marker.exists():
                marker.unlink()
            else:
                marker.touch()
        data = data.replace(key, b"")
    return data


def _take_voice_keys(data: bytes, on_voice_key: Callable[[], None]) -> bytes:
    """Call on_voice_key once per Ctrl+] in data; return data without them."""
    for key in VOICE_KEYS:
        for _ in range(data.count(key)):
            on_voice_key()
        data = data.replace(key, b"")
    return data


def _read_inject(server: socket.socket) -> bytes:
    """Accept one inject connection and return everything it sent."""
    conn, _ = server.accept()
    with conn:
        conn.settimeout(INJECT_READ_TIMEOUT_S)
        chunks = []
        with suppress(TimeoutError):
            while chunk := conn.recv(READ_SIZE):
                chunks.append(chunk)
    return b"".join(chunks)


def _relay(
    master_fd: int,
    server: socket.socket,
    output_filter: Callable[[bytes], None] | None,
    marker: Path,
    on_voice_key: Callable[[], None] | None,
) -> None:
    """Shuttle bytes between the terminal, the CLI, and the inject socket.

    The output filter sees CLI output before it reaches the terminal. The marker
    is this wrapper's pause file. Returns once the CLI closes its side of the
    pseudo-terminal.
    """
    stdin_fd = sys.stdin.fileno()
    stdout_fd = sys.stdout.fileno()
    sources = [master_fd, stdin_fd, server]
    while True:
        readable, _, _ = select.select(sources, [], [])
        if master_fd in readable:
            try:
                data = os.read(master_fd, READ_SIZE)
            except OSError:  # EIO on Linux once the child closed the terminal
                return
            if not data:  # EOF on macOS once the child closed the terminal
                return
            if output_filter is not None:
                output_filter(data)
            _write_all(stdout_fd, data)
        if stdin_fd in readable:
            data = os.read(stdin_fd, READ_SIZE)
            if data:
                data = _take_pause_keys(data, marker)
                if on_voice_key is not None:
                    data = _take_voice_keys(data, on_voice_key)
                _write_all(master_fd, data)
            else:
                sources.remove(stdin_fd)
        if server in readable:
            _write_all(master_fd, _read_inject(server))


def run(
    command: str,
    name: str,
    output_filter: Callable[[bytes], None] | None = None,
    extra_args: Sequence[str] = (),
    on_voice_key: Callable[[int], None] | None = None,
) -> int:
    """Run command in a pseudo-terminal and return its exit code.

    on_voice_key is called with the CLI's pid on every Ctrl+] to mute or unmute
    its spoken replies.
    """
    if not sys.stdin.isatty():
        sys.exit(f"{name}: standard input must be a terminal")
    stdin_fd = sys.stdin.fileno()
    window_size = fcntl.ioctl(stdin_fd, termios.TIOCGWINSZ, b"\0" * 8)

    pid, master_fd = pty.fork()
    if pid == 0:
        # Child: give the new terminal the real one's size before the CLI reads it.
        fcntl.ioctl(sys.stdin.fileno(), termios.TIOCSWINSZ, window_size)
        try:
            os.execvp(command, [command, *extra_args, *sys.argv[1:]])  # nosec B606
        except OSError as error:
            print(f"{name}: cannot run {command}: {error}", file=sys.stderr)
            os._exit(127)

    def forward_window_size(_signum: int, _frame: object) -> None:
        """Copy the real terminal's size to the CLI's; the kernel then signals it."""
        size = fcntl.ioctl(stdin_fd, termios.TIOCGWINSZ, b"\0" * 8)
        fcntl.ioctl(master_fd, termios.TIOCSWINSZ, size)

    ensure_state_dir()
    wrapper_pid = os.getpid()
    socket_path = inject_socket_path(wrapper_pid)
    marker = paused_path(wrapper_pid)
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(socket_path))
    server.listen()
    _start_listener()

    signal.signal(signal.SIGWINCH, forward_window_size)
    saved_mode = tty.setraw(stdin_fd)
    try:
        _relay(
            master_fd,
            server,
            output_filter,
            marker,
            None if on_voice_key is None else partial(on_voice_key, pid),
        )
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, saved_mode)
        server.close()
        socket_path.unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        os.close(master_fd)
    _, status = os.waitpid(pid, 0)
    return os.waitstatus_to_exitcode(status)

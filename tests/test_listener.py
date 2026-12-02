"""Tests for listener.py: text handling, turn typing, and inject sockets."""
# pylint: disable=protected-access

import logging
import os
import socket
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import listener
import paraserv_protocol
import settings


@pytest.fixture(name="servers")
def servers_fixture() -> Iterator[list[socket.socket]]:
    """Collect server sockets created by make_inject; close them after the test."""
    created: list[socket.socket] = []
    yield created
    for server in created:
        server.close()


@pytest.fixture(name="make_inject")
def make_inject_fixture(servers: list[socket.socket]):
    """Return a factory creating a listening inject socket for a fake pid."""

    def make(pid: int, mtime: float | None = None) -> socket.socket:
        path = paraserv_protocol.inject_socket_path(pid)
        server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        server.bind(str(path))
        server.listen()
        servers.append(server)
        if mtime is not None:
            os.utime(path, (mtime, mtime))
        return server

    return make


# --- _apply_replacements ---


def test_replacements_case_insensitive_whole_word(monkeypatch) -> None:
    """Replacements case insensitive whole word."""
    monkeypatch.setattr(settings, "REPLACEMENTS", {"foo": "bar"})
    assert listener._apply_replacements("Foo and foobar FOO") == "bar and foobar bar"


def test_replacements_longest_first(monkeypatch) -> None:
    """Replacements longest first."""
    monkeypatch.setattr(settings, "REPLACEMENTS", {"a b": "X", "b": "Y"})
    assert listener._apply_replacements("a b c b") == "X c Y"


def test_replacements_empty_deletes_phrase_and_comma(monkeypatch) -> None:
    """Replacements empty deletes phrase and comma."""
    monkeypatch.setattr(settings, "REPLACEMENTS", {"um": ""})
    assert listener._apply_replacements("So um, fix it") == "So fix it"


def test_replacements_space_before_punctuation(monkeypatch) -> None:
    """Replacements space before punctuation."""
    monkeypatch.setattr(settings, "REPLACEMENTS", {"um": ""})
    assert listener._apply_replacements("Fix it um .") == "Fix it."


# --- _strip_trailing_phrase ---


def test_strip_trailing_phrase_examples() -> None:
    """Strip trailing phrase examples."""
    assert listener._strip_trailing_phrase("Fix it, Roger.", "roger") == (
        "Fix it",
        True,
    )
    assert listener._strip_trailing_phrase("Fix it. Roger.", "roger") == (
        "Fix it.",
        True,
    )


def test_strip_trailing_phrase_no_match() -> None:
    """Strip trailing phrase no match."""
    assert listener._strip_trailing_phrase("Roger that", "roger") == (
        "Roger that",
        False,
    )


# --- _submit_wait_s ---


def test_submit_wait_uses_larger_of_delay_and_extra_silence(monkeypatch) -> None:
    """Submit wait uses larger of delay and extra silence."""
    monkeypatch.setattr(settings, "MIN_SILENCE_MS", 1000)
    monkeypatch.setattr(settings, "SUBMIT_SILENCE_MS", 3000)
    monkeypatch.setattr(settings, "SUBMIT_DELAY_S", 0.1)
    assert listener._submit_wait_s() == 2.0
    monkeypatch.setattr(settings, "SUBMIT_DELAY_S", 5.0)
    assert listener._submit_wait_s() == 5.0


# --- _apply_keyphrase ---


def test_keyphrase_longest_wins_and_runs_action(monkeypatch) -> None:
    """Keyphrase longest wins and runs action."""
    calls = []
    monkeypatch.setattr(
        settings,
        "KEYPHRASES",
        {
            "now": lambda: calls.append("short"),
            "do it now": lambda: calls.append("long"),
        },
    )
    assert listener._apply_keyphrase("Please do it now.") == "Please"
    assert calls == ["long"]


def test_keyphrase_failing_action_is_logged(monkeypatch, caplog) -> None:
    """Keyphrase failing action is logged."""

    def boom() -> None:
        msg = "boom"
        raise RuntimeError(msg)

    monkeypatch.setattr(settings, "KEYPHRASES", {"go": boom})
    with caplog.at_level(logging.ERROR, logger="paraserv-listener"):
        assert listener._apply_keyphrase("Hello go") == "Hello"
    assert "keyphrase action failed" in caplog.text


def test_keyphrase_empty_phrase_skipped(monkeypatch) -> None:
    """Keyphrase empty phrase skipped."""
    calls = []
    monkeypatch.setattr(settings, "KEYPHRASES", {" ": lambda: calls.append(1)})
    assert listener._apply_keyphrase("Hello") == "Hello"
    assert not calls


# --- _type_turn ---


@pytest.fixture(name="turn")
def turn_fixture(monkeypatch):
    """Fix the settings and record _send payloads and played sounds."""
    for name, value in {
        "CLEAR_PHRASE": "clear message",
        "SUBMIT_KEYWORD": "roger",
        "HOLD_PHRASE": "hold it",
        "SUBMIT_SILENCE_MS": 3000,
        "MIN_SILENCE_MS": 1000,
        "MIN_SUBMIT_CHARS": 6,
        "SUBMIT_DELAY_S": 0.1,
    }.items():
        monkeypatch.setattr(settings, name, value)
    record: dict[str, Any] = {"sent": [], "sounds": [], "running": True}

    def fake_send(data: bytes) -> None:
        record["sent"].append(data)
        if not record["running"]:
            raise listener.NoWrapperError

    monkeypatch.setattr(listener, "_send", fake_send)
    monkeypatch.setattr(
        listener,
        "_play_sound",
        lambda _sound, name: record["sounds"].append(name),
    )
    monkeypatch.setattr(time, "sleep", lambda _s: None)
    return record


def test_type_turn_clear_phrase(turn) -> None:
    """Type turn clear phrase."""
    assert listener._type_turn("Fix it clear message", 10.0, None) is None
    assert turn["sent"] == [listener.CLEAR_PROMPT]
    assert turn["sounds"] == ["CLEAR_SOUND"]


def test_type_turn_submit_keyword(turn) -> None:
    """Type turn submit keyword."""
    assert listener._type_turn("Fix it, roger.", 10.0, None) is None
    assert turn["sent"] == [b"Fix it ", b"\r"]


def test_type_turn_hold_phrase_blocks_submit(turn) -> None:
    """Type turn hold phrase blocks submit."""
    assert listener._type_turn("Fix the bug hold it", 10.0, None) is None
    assert turn["sent"] == [b"Fix the bug "]
    assert turn["sounds"] == ["HOLD_SOUND"]


@pytest.mark.usefixtures("turn")
def test_type_turn_short_text_no_due() -> None:
    """Type turn short text no due."""
    assert listener._type_turn("Okay.", 10.0, None) is None


@pytest.mark.usefixtures("turn")
def test_type_turn_short_text_joins_pending_due() -> None:
    """Type turn short text joins pending due."""
    assert listener._type_turn("Okay.", 10.0, 5.0) == 12.0


@pytest.mark.usefixtures("turn")
def test_type_turn_long_text_sets_due() -> None:
    """Type turn long text sets due."""
    assert listener._type_turn("Please fix the bug.", 10.0, None) == 12.0


@pytest.mark.usefixtures("turn")
def test_type_turn_silence_zero_no_due(monkeypatch) -> None:
    """Type turn silence zero no due."""
    monkeypatch.setattr(settings, "SUBMIT_SILENCE_MS", 0)
    assert listener._type_turn("Please fix the bug.", 10.0, None) is None


def test_type_turn_no_wrapper(turn) -> None:
    """Type turn no wrapper."""
    turn["running"] = False
    with pytest.raises(listener.NoWrapperError):
        listener._type_turn("Please fix the bug.", 10.0, None)


# --- inject sockets ---


def test_paths_newest_first(make_inject) -> None:
    """Paths newest first."""
    now = time.time()
    make_inject(1, now - 20)
    make_inject(2, now)
    make_inject(3, now - 10)
    names = [p.name for p in listener._inject_paths_newest_first()]
    assert names == ["inject-2.sock", "inject-3.sock", "inject-1.sock"]


def test_connect_newest_skips_and_removes_stale(make_inject) -> None:
    """Connect newest skips and removes stale."""
    now = time.time()
    make_inject(1, now - 20)
    stale = make_inject(2, now)
    stale.close()  # bound socket file remains, nobody listens
    stale_path = paraserv_protocol.inject_socket_path(2)
    sock = listener._connect_newest_inject()
    assert sock is not None
    sock.close()
    assert not stale_path.exists()
    assert paraserv_protocol.inject_socket_path(1).exists()


def test_send_delivers_bytes(make_inject) -> None:
    """Send delivers bytes."""
    server = make_inject(1)
    listener._send(b"hello")
    conn, _ = server.accept()
    with conn:
        assert conn.recv(100) == b"hello"


def test_send_without_sockets() -> None:
    """Send without sockets."""
    with pytest.raises(listener.NoWrapperError):
        listener._send(b"hello")


def test_active_paused_path(make_inject) -> None:
    """Active paused path."""
    assert listener._active_paused_path() is None
    now = time.time()
    make_inject(1, now - 10)
    make_inject(2, now)
    expected = paraserv_protocol.paused_path(2)
    assert listener._active_paused_path() == expected
    assert isinstance(expected, Path)

"""Integration tests: parakeet_client against a ParakeetServer with a fake model."""

import os
import socket
import sys
import threading
import wave

import numpy as np
import pytest

import parakeet_client
import parakeet_server
from paraserv_protocol import SAMPLE_RATE, SERVER_LOG_PATH, SERVER_SOCKET_PATH


def test_import_does_not_load_models():
    """Import does not load models."""
    assert "mlx" not in sys.modules
    assert "mlx_audio" not in sys.modules
    assert "onnx_asr" not in sys.modules


@pytest.fixture(name="server")
def server_fixture():
    """Run a ParakeetServer with a fake transcriber; yield (server, thread)."""
    srv = parakeet_server.ParakeetServer(
        lambda audio: f"{len(audio)} samples",
        "cpu (fake)",
        "fake-model",
    )

    def loop():
        while not srv.stop_requested:
            srv.handle_request()

    thread = threading.Thread(target=loop, daemon=True)
    thread.start()
    yield srv, thread
    if thread.is_alive():  # test did not stop it: unblock handle_request
        srv.stop_requested = True
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(2)
            sock.connect(str(SERVER_SOCKET_PATH))
        thread.join(timeout=5)
    srv.server_close()


def test_transcribe_and_stop(server, capsys):
    """Transcribe and stop."""
    srv, thread = server
    audio = np.zeros(1234, dtype=np.float32)
    assert parakeet_client.transcribe(audio) == "1234 samples"
    assert parakeet_client.transcribe(audio[:10]) == "10 samples"
    assert thread.is_alive()

    parakeet_client.stop_server()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert srv.stop_requested
    assert "server stopped" in capsys.readouterr().err


def test_stop_server_not_running(capsys):
    """Stop server not running."""
    parakeet_client.stop_server()
    assert "server is not running" in capsys.readouterr().err


@pytest.mark.usefixtures("server")
def test_status_reports_server_details(capsys):
    """Status reports the pid, device, model, count, uptime, and log."""
    assert parakeet_client.transcribe(np.zeros(10, dtype=np.float32)) == "10 samples"

    parakeet_client.status()

    out = capsys.readouterr().out
    assert f"server: running (pid {os.getpid()})" in out
    assert "device: cpu (fake)" in out
    assert "model: fake-model" in out
    assert "transcriptions: 1" in out
    assert "uptime: " in out
    assert f"log: {SERVER_LOG_PATH}" in out


def test_status_server_not_running(capsys):
    """Status exits with code 1 when no server is running."""
    with pytest.raises(SystemExit) as exit_info:
        parakeet_client.status()
    assert exit_info.value.code == 1
    assert "server is not running" in capsys.readouterr().err


@pytest.mark.usefixtures("server")
def test_handler_tolerates_silent_client():
    """Handler tolerates silent client."""
    sock = socket.socket(socket.AF_UNIX)
    sock.settimeout(2)
    sock.connect(str(SERVER_SOCKET_PATH))
    sock.close()
    # Server must still be alive and serve the next request.
    assert parakeet_client.transcribe(np.zeros(5, dtype=np.float32)) == "5 samples"


def _write_wav(path, rate, channels, samples):
    """Write wav."""
    # pylint: disable=no-member  # wave.open(..., "wb") returns Wave_write
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(rate)
        wav.writeframes(samples.astype(np.int16).tobytes())


def test_read_wav_ok(tmp_path):
    """Read wav ok."""
    path = tmp_path / "ok.wav"
    _write_wav(path, SAMPLE_RATE, 1, np.array([0, 16384, -32768]))
    result = parakeet_client.read_wav(str(path))
    assert result.dtype == np.float32
    np.testing.assert_allclose(result, [0.0, 0.5, -1.0])


def test_read_wav_wrong_format(tmp_path):
    """Read wav wrong format."""
    path = tmp_path / "bad.wav"
    _write_wav(path, 44100, 1, np.zeros(10))
    with pytest.raises(SystemExit):
        parakeet_client.read_wav(str(path))

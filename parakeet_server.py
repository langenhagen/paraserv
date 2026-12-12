#!/usr/bin/env python3
"""Keep the Parakeet speech-to-text model loaded and transcribe audio clips.

Loads NVIDIA Parakeet TDT 0.6B v3 once, then serves requests on a Unix domain
socket, one at a time. See paraserv_protocol.py for the socket location and
the message format, and settings.DEVICE for the backend.

A lock file ensures that at most one server per user runs. A second server
exits with code 0 right away, without loading the model.

Usage:

    parakeet_server.py      load the model, then serve until stopped

Stop the server with:

    parakeet_client.py --stop-server

    ...or send a SIGTERM, or press Ctrl-C.
"""

# Only the selected backend is imported; loading the other takes seconds.
# ruff: noqa: PLC0415
# pylint: disable=import-outside-toplevel

import logging
import os
import signal
import socketserver
import sys
import time
import typing
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import cast

import numpy as np

import settings
from paraserv_protocol import (
    SAMPLE_RATE,
    SERVER_LOCK_PATH,
    SERVER_LOG_PATH,
    SERVER_SOCKET_PATH,
    acquire_single_instance_lock,
    ensure_state_dir,
    read_frame,
    send_frame,
)

MLX_REPO = "mlx-community/parakeet-tdt-0.6b-v3"
ONNX_MODEL = "nemo-parakeet-tdt-0.6b-v3"

logger = logging.getLogger("parakeet-server")

type Transcriber = Callable[[np.ndarray], str]


def _resolve_mlx_model_path(repo: str) -> Path:
    """Return the local model directory, downloading only if it is not cached.

    mlx-audio contacts Hugging Face whenever it gets a repo name, even for a
    cached model. Passing the cached directory instead keeps runs offline.
    """
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from mlx_audio.utils import (
        DEFAULT_ALLOW_PATTERNS,
        get_model_path,
    )

    try:
        # Fixed repo and patterns, cached locally; updates are intentional.
        # mlx-audio downloads only these patterns. Without them the cache
        # counts as incomplete because README.md and .gitattributes are missing.
        return Path(
            snapshot_download(  # nosec
                repo,
                local_files_only=True,
                allow_patterns=DEFAULT_ALLOW_PATTERNS,
            ),
        )
    except LocalEntryNotFoundError:
        logger.info("%s is not cached yet, downloading", repo)
        return get_model_path(repo)


def _load_transcriber(device: str) -> tuple[Transcriber, str, str]:
    """Load Parakeet for `device`.

    Return the audio -> text function and the device and model labels for
    logging and status queries.
    """
    # Import only the selected backend; each takes seconds to load.
    if device == "gpu":
        import mlx.core as mx
        from mlx_audio.stt import load

        device_label = f"gpu (MLX {mx.default_device()})"
        logger.info("device: %s", device_label)
        model = load(_resolve_mlx_model_path(MLX_REPO))

        def transcribe_gpu(audio: np.ndarray) -> str:
            """Transcribe with the loaded MLX model."""
            result = typing.cast("typing.Any", model).generate(mx.array(audio))
            return result.text.strip()

        return transcribe_gpu, device_label, MLX_REPO

    import onnx_asr

    # Without an explicit provider, onnxruntime on macOS also uses CoreML.
    device_label = "cpu (onnxruntime CPUExecutionProvider)"
    logger.info("device: %s", device_label)
    # onnx-asr looks in the Hugging Face cache before downloading.
    model = onnx_asr.load_model(
        ONNX_MODEL,
        quantization="int8",
        providers=["CPUExecutionProvider"],
    )

    def transcribe_cpu(audio: np.ndarray) -> str:
        """Transcribe with the loaded onnx-asr model."""
        return model.recognize(audio, sample_rate=SAMPLE_RATE).strip()

    return transcribe_cpu, device_label, f"{ONNX_MODEL} (int8)"


class TranscribeHandler(socketserver.StreamRequestHandler):
    """Handle one request: transcribe an audio clip, report status, or stop."""

    def handle(self) -> None:
        """Read the request frame and dispatch on its command."""
        server = cast("ParakeetServer", self.server)
        frame = read_frame(self.rfile)
        if frame is None:
            return
        request, audio_bytes = frame
        if request["command"] == "status":
            logger.info("status requested")
            send_frame(self.request, server.status_reply())
            return
        if request["command"] == "stop":
            logger.info("stop requested")
            server.stop_requested = True
            send_frame(self.request, {"type": "done"})
            return
        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        text = server.transcribe(audio)
        server.transcriptions += 1
        logger.info(
            "transcribe: %.1f s -> %d characters",
            len(audio) / SAMPLE_RATE,
            len(text),
        )
        try:
            send_frame(self.request, {"type": "text", "text": text})
        except BrokenPipeError, ConnectionResetError:
            logger.info("client disconnected before the transcript was sent")


class ParakeetServer(socketserver.UnixStreamServer):
    """Unix socket server that holds the loaded Parakeet model."""

    def __init__(self, transcribe: Transcriber, device: str, model: str) -> None:
        """Bind the socket and keep the transcriber and status details."""
        super().__init__(str(SERVER_SOCKET_PATH), TranscribeHandler)
        self.transcribe = transcribe
        self.device = device
        self.model = model
        self.started_at = time.monotonic()
        self.transcriptions = 0
        self.stop_requested = False

    def status_reply(self) -> dict[str, object]:
        """Return a status snapshot for one status query."""
        return {
            "type": "status",
            "pid": os.getpid(),
            "device": self.device,
            "model": self.model,
            "transcriptions": self.transcriptions,
            "uptime_s": int(time.monotonic() - self.started_at),
            "log": str(SERVER_LOG_PATH),
        }


def _raise_keyboard_interrupt(_signum: int, _frame: object) -> None:
    """Turn SIGTERM into the same clean shutdown path as Ctrl-C."""
    raise KeyboardInterrupt


def main() -> None:
    """Load the model once, then serve requests until stopped."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    ensure_state_dir()
    lock_file = acquire_single_instance_lock(SERVER_LOCK_PATH)
    if lock_file is None:
        logger.info("another parakeet server is already running; exiting")
        return

    signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)
    logger.info("loading model (log file for started servers: %s)", SERVER_LOG_PATH)
    transcribe, device, model = _load_transcriber(settings.DEVICE)
    # Run the model once, so that the first real request is as fast as later ones.
    transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32))

    # A socket file left over from a crashed server blocks bind(). Holding the
    # lock guarantees that no live server uses it.
    SERVER_SOCKET_PATH.unlink(missing_ok=True)
    server = ParakeetServer(transcribe, device, model)
    logger.info("ready on %s", SERVER_SOCKET_PATH)
    try:
        while not server.stop_requested:
            server.handle_request()
    except KeyboardInterrupt:
        logger.info("interrupted")
    finally:
        server.server_close()
        SERVER_SOCKET_PATH.unlink(missing_ok=True)
        lock_file.close()
        logger.info("stopped")


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        main()

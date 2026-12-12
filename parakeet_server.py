#!/usr/bin/env python3
"""Keep the Parakeet speech-to-text model loaded and transcribe audio clips.

Loads NVIDIA Parakeet TDT 0.6B v3 once, then serves requests on a Unix domain
socket with asyncio. Transcriptions run one at a time in a worker thread, so
status and stop requests are answered while the model is busy. See
paraserv_protocol.py for the socket location and the message format, and
settings.DEVICE for the backend.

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

import asyncio
import logging
import os
import signal
import sys
import time
import typing
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from pathlib import Path

import numpy as np

import settings
from paraserv_protocol import (
    SAMPLE_RATE,
    SERVER_LOCK_PATH,
    SERVER_LOG_PATH,
    SERVER_SOCKET_PATH,
    acquire_single_instance_lock,
    encode_frame,
    ensure_state_dir,
    read_frame_async,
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


class ParakeetServer:
    """Unix socket server that holds the loaded Parakeet model.

    Transcriptions run one at a time in a worker thread, so the event loop
    answers status and stop requests while the model is busy.
    """

    def __init__(self, transcribe: Transcriber, device: str, model: str) -> None:
        """Keep the transcriber and status details; bind later with serve()."""
        self.transcribe = transcribe
        self.device = device
        self.model = model
        self.started_at = time.monotonic()
        self.transcriptions = 0
        self.stop_event = asyncio.Event()
        self._executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="transcribe",
        )

    @staticmethod
    async def _reply(
        writer: asyncio.StreamWriter,
        header: dict[str, object],
    ) -> None:
        """Send one reply frame."""
        writer.write(encode_frame(header))
        await writer.drain()

    async def _dispatch(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Dispatch on the command of the request frame."""
        frame = await read_frame_async(reader)
        if frame is None:
            return
        request, audio_bytes = frame
        if request["command"] == "status":
            logger.info("status requested")
            await self._reply(writer, self.status_reply())
            return
        if request["command"] == "stop":
            logger.info("stop requested")
            await self._reply(writer, {"type": "done"})
            self.stop_event.set()
            return
        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        text = await asyncio.get_running_loop().run_in_executor(
            self._executor,
            self.transcribe,
            audio,
        )
        self.transcriptions += 1
        logger.info(
            "transcribe: %.1f s -> %d characters",
            len(audio) / SAMPLE_RATE,
            len(text),
        )
        try:
            await self._reply(writer, {"type": "text", "text": text})
        except BrokenPipeError, ConnectionResetError:
            logger.info("client disconnected before the transcript was sent")

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Read one request frame, answer it, and close the connection."""
        try:
            await self._dispatch(reader, writer)
        finally:
            writer.close()
            with suppress(ConnectionError):
                await writer.wait_closed()

    async def serve(self, on_ready: Callable[[], None]) -> None:
        """Bind the socket, call on_ready, and serve until a stop request."""
        listener = await asyncio.start_unix_server(
            self._handle,
            path=str(SERVER_SOCKET_PATH),
        )
        on_ready()
        await self.stop_event.wait()
        listener.close()
        await listener.wait_closed()
        self._executor.shutdown(wait=False)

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


async def _serve(transcribe: Transcriber, device: str, model: str) -> None:
    """Serve requests until a stop request, SIGTERM, or Ctrl-C."""
    server = ParakeetServer(transcribe, device, model)
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(signum, server.stop_event.set)
    await server.serve(lambda: logger.info("ready on %s", SERVER_SOCKET_PATH))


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
    try:
        asyncio.run(_serve(transcribe, device, model))
    finally:
        SERVER_SOCKET_PATH.unlink(missing_ok=True)
        lock_file.close()
        logger.info("stopped")


if __name__ == "__main__":
    with suppress(KeyboardInterrupt):
        main()

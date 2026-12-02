"""Tests for SpeechSegmenter with a scripted stand-in for the Silero model."""
# pylint: disable=protected-access

import numpy as np
import pytest

import vad
from vad import FRAME_SAMPLES, SpeechSegmenter


class FakeSession:  # pylint: disable=too-few-public-methods
    """Return one scripted speech probability per frame, then silence."""

    def __init__(self, probabilities: list[float]) -> None:
        """Store the scripted probabilities."""
        self.probabilities = probabilities.copy()
        self.calls = 0

    def run(self, _outputs: object, inputs: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return the next probability and pass the model state through."""
        probability = (
            self.probabilities[self.calls]
            if self.calls < len(self.probabilities)
            else 0.0
        )
        self.calls += 1
        return np.array([[probability]]), inputs["state"]


def make_segmenter(
    monkeypatch: pytest.MonkeyPatch,
    probabilities: list[float],
    **limits,
) -> tuple[SpeechSegmenter, FakeSession]:
    """Make segmenter."""
    session = FakeSession(probabilities)
    monkeypatch.setattr(vad, "resolve_vad_path", lambda: "unused.onnx")
    monkeypatch.setattr(vad.rt, "InferenceSession", lambda *_a, **_k: session)
    limits.setdefault("min_silence_ms", 64)  # 2 frames
    limits.setdefault("max_segment_seconds", 30)
    return SpeechSegmenter(**limits), session


def frames(count: int) -> np.ndarray:
    """Frames."""
    return np.ones(count * FRAME_SAMPLES, dtype=np.float32)


def test_segment_ends_after_silence_and_includes_pre_roll(monkeypatch):
    """Segment ends after silence and includes pre roll."""
    # frame 0 is silence (pre-roll), 1-2 speech, 3-4 silence ends the segment
    segmenter, _ = make_segmenter(monkeypatch, [0, 0.9, 0.9, 0, 0])
    segments = segmenter.feed(frames(5))
    assert [len(s) for s in segments] == [5 * FRAME_SAMPLES]
    assert segmenter.current_segment is None


def test_no_segment_before_enough_silence(monkeypatch):
    """No segment before enough silence."""
    segmenter, _ = make_segmenter(monkeypatch, [0.9, 0.9, 0])
    assert segmenter.feed(frames(3)) == []
    assert segmenter.current_segment is not None
    assert len(segmenter.current_segment) == 3 * FRAME_SAMPLES


def test_max_segment_seconds_forces_a_cut(monkeypatch):
    """Max segment seconds forces a cut."""
    segmenter, _ = make_segmenter(
        monkeypatch,
        [0.9] * 5,
        min_silence_ms=1000,
        max_segment_seconds=0.064,
    )
    segments = segmenter.feed(frames(5))
    assert [len(s) for s in segments] == [2 * FRAME_SAMPLES, 2 * FRAME_SAMPLES]


def test_short_speech_is_dropped(monkeypatch):
    """Short speech is dropped."""
    # min_speech_ms=200 needs 6 speech frames; only 2 occur
    segmenter, _ = make_segmenter(monkeypatch, [0.9, 0.9, 0, 0], min_speech_ms=200)
    assert segmenter.feed(frames(4)) == []
    assert segmenter.current_segment is None


def test_feed_accepts_odd_block_sizes(monkeypatch):
    """Feed accepts odd block sizes."""
    segmenter, session = make_segmenter(monkeypatch, [])
    segmenter.feed(np.zeros(700, dtype=np.float32))
    assert session.calls == 1
    segmenter.feed(np.zeros(324, dtype=np.float32))
    assert session.calls == 2
    segmenter.feed(np.zeros(100, dtype=np.float32))
    assert session.calls == 2


def test_flush_returns_unfinished_segment_and_resets(monkeypatch):
    """Flush returns unfinished segment and resets."""
    segmenter, _ = make_segmenter(monkeypatch, [0.9, 0.9])
    segmenter.feed(np.ones(2 * FRAME_SAMPLES + 100, dtype=np.float32))
    assert segmenter.current_segment is not None
    assert len(segmenter.current_segment) == 2 * FRAME_SAMPLES
    flushed = segmenter.flush()
    assert flushed is not None
    assert len(flushed) == 2 * FRAME_SAMPLES + 100
    assert segmenter.flush() is None
    assert segmenter.current_segment is None


def test_set_limits_arithmetic(monkeypatch):
    """Set limits arithmetic."""
    segmenter, _ = make_segmenter(monkeypatch, [])
    segmenter.set_limits(500, 30, 250)
    assert segmenter._min_silence_frames == 15  # 8000 // 512
    assert segmenter._max_segment_frames == 937  # 480000 / 512
    assert segmenter._min_speech_frames == 7  # 4000 // 512
    segmenter.set_limits(0, 0)
    assert segmenter._min_silence_frames == 1
    assert segmenter._max_segment_frames == 1
    assert segmenter._min_speech_frames == 0

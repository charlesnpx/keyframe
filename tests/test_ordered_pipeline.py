from threading import Event

import cv2
import numpy as np
import pytest

from keyframe.pipeline import streaming as stream
from keyframe.pipeline.orchestrator import ClipEmbedPhase


@pytest.fixture
def cache(tmp_path):
    obj = stream.CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    try:
        yield obj
    finally:
        obj.cleanup()


def test_mixed_order_retry_and_timing(cache, tmp_path):
    path = tmp_path / "tiny.mp4"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (24, 16))
    assert out.isOpened()
    try:
        for i in range(4):
            out.write(np.full((16, 24, 3), 60 * i, np.uint8))
    finally:
        out.release()

    def consume(provider):
        result = []
        for i in [5, 3, 4, 5]:
            with provider[i] as im:
                result.append(im.tobytes())
        return result

    times = {}
    provider, data = stream.overlap_candidate_ocr(
        path, {5: 3, 3: 0, 4: 3}, cache=cache, samples=None, consume=consume, timings=times,
    )
    assert data == consume(provider)
    assert data[0] == data[2] == data[3] != data[1]
    assert set(times) == {"candidate_cache", "ocr"}


def test_failed_producer_wakes_waiters_and_preserves_open_entries(cache, monkeypatch):
    first = Event()

    def produce(path, indices, samples, store, stop):
        store(3, np.zeros((8, 8, 3), np.uint8))
        assert first.wait(5)
        raise stream.FrameCacheError("disk error")

    def consume(provider):
        with provider[3] as image:
            assert image.getpixel((1, 1)) == (0, 0, 0)
        first.set()
        return provider[5]

    monkeypatch.setattr(stream, "_populate_cache", produce)
    with pytest.raises(stream.FrameCacheError, match="disk error"):
        stream.overlap_candidate_ocr(
            "dummy", {3: 3, 5: 5}, cache=cache, samples=None, consume=consume, timings={},
        )
    with cache.provider()[3] as im:
        assert im.size == (8, 8)


def test_ocr_failure_cancels_and_joins_producer(cache, monkeypatch):
    joined = Event()

    def produce(path, indices, samples, store, stop):
        if stop.wait(5):
            joined.set()
        raise stream.FrameDecodeCancelled()

    def consume(provider):
        raise RuntimeError("OCR failed")

    monkeypatch.setattr(stream, "_populate_cache", produce)
    with pytest.raises(RuntimeError, match="OCR failed"):
        stream.overlap_candidate_ocr(
            "dummy", {0: 0}, cache=cache, samples=None, consume=consume, timings={},
        )
    assert joined.is_set()


def test_missing_frame_cannot_hang(cache, monkeypatch):
    monkeypatch.setattr(stream, "_populate_cache", lambda *a: None)
    with pytest.raises(stream.FrameCacheError, match="missing candidate"):
        stream.overlap_candidate_ocr(
            "dummy", {0: 0}, cache=cache, samples=None, consume=lambda p: p[0], timings={},
        )


def test_clip_thread_scope(monkeypatch):
    import torch

    calls = []
    monkeypatch.setattr(torch, "get_num_threads", lambda: 8)
    monkeypatch.setattr(torch, "set_num_threads", calls.append)

    def fail(decoded):
        raise RuntimeError("inference error")

    phase = ClipEmbedPhase(None, "cpu")
    monkeypatch.setattr(phase, "_ordered_embed", fail)
    with pytest.raises(RuntimeError):
        phase._run_embed_once(None)
    assert not calls
    phase.device = "cuda:0"
    with pytest.raises(RuntimeError):
        phase._run_embed_once(None)
    assert calls == [1, 8]

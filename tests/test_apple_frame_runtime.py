"""Host-independent Apple routing checks plus one opt-in, offline Apple hardware test."""
import json
import os
import platform
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from keyframe.frame_preflight import (
    FrameRuntimePlatform,
    preflight_frame_runtime,
    resolve_frame_execution_device,
)
from keyframe.full_pipeline import resolve_frame_device
from keyframe.transcript import RuntimePlatform
from keyframe.transcript_cli import TranscriptRunConfig, preflight_transcript_run


def forbidden(*args, **kwargs):
    pytest.fail("Unexpected CUDA/Paddle route or CUDA-only Torch thread override")


def test_apple_silicon_dispatch_with_cuda_options_present(monkeypatch, tmp_path):
    monkeypatch.setenv("KEYFRAME_OCR_TOP1_DIR", str(tmp_path / "nonexistent"))
    preflight = preflight_transcript_run(
        TranscriptRunConfig(), environment={"HF_TOKEN": "fixture"},
        runtime_platform=RuntimePlatform("Darwin", "arm64", 14, 23),
        mps_probe=lambda: True, cuda_probe=forbidden, faster_whisper_probe=forbidden,
    )
    assert preflight.effective_backend == preflight.transcription_device == "mlx"
    assert preflight.effective_diarization_device == "mps"
    assert resolve_frame_device(preflight) == "mps"
    runtime = preflight_frame_runtime(
        FrameRuntimePlatform("Darwin", "arm64"), paddle_setup=forbidden,
    )
    assert runtime.paddle_runtime is None
    for available, target in ((True, "mps"), (False, "cpu")):
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: available)),
            cuda=SimpleNamespace(is_available=forbidden),
        )
        assert resolve_frame_execution_device(runtime, importer=lambda _: torch) == target


def test_apple_frames_ignore_optional_cuda_ocr_graph(monkeypatch, tmp_path):
    import cv2
    from keyframe import frames
    from keyframe.pipeline.config import KeyframeExtractionConfig
    from keyframe.pipeline.orchestrator import extract_keyframes

    video = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10, (96, 64))
    assert writer.isOpened()
    try:
        for i in range(12):
            frame = np.full((64, 96, 3), 20 * i, np.uint8)
            cv2.rectangle(frame, (2 + 3 * i, 4), (45 + 3 * i, 40), (10, 200, 80), -1)
            writer.write(frame)
    finally:
        writer.release()

    owner = threading.get_ident()
    batches, reads = [], []
    marker = object()

    def load(device):
        assert device == "mps"
        return marker

    class Encoder:
        def __init__(self, *, device, preloaded):
            assert device == "mps" and preloaded is marker

        def embed_images(self, batch, batch_size):
            batches.append(batch_size)
            return np.eye(len(batch), dtype=np.float32)

        def cleanup(self):
            pass

    def vision(image):
        assert threading.get_ident() == owner
        reads.append(image.size)
        # Above the Vision threshold (0.5), below the Paddle threshold (0.7).
        return [{"text": "TEST 42", "score": 0.6, "box": [1, 2, 35, 12]}]

    monkeypatch.setattr(frames, "_is_macos", lambda: True)
    monkeypatch.setattr(frames, "_load_clip", load)
    monkeypatch.setattr(frames, "CLIPEncoder", Encoder)
    monkeypatch.setattr(frames, "_ocr_apple_vision", vision)
    monkeypatch.setattr(frames.ModelPreloader, "_resolve_paddle_runtime", forbidden)
    monkeypatch.setattr(frames, "PaddleOCRClient", forbidden)
    monkeypatch.setattr(frames.torch, "set_num_threads", forbidden)

    def run(name):
        batches.clear()
        reads.clear()
        out = tmp_path / name
        result = extract_keyframes(
            video, out, KeyframeExtractionConfig(device="mps", sample_interval=0.2, pass1_clusters=2)
        )
        data = json.loads(result.manifest_path.read_bytes())
        assert data["metadata"]["runtime"]["frame_device"] == "mps"
        assert batches and reads and data["frames"]
        assert all("TEST 42" in row["ocr_text"] for row in data["frames"])
        pixels = []
        for row in data["frames"]:
            with Image.open(out / row["filename"]) as im:
                pixels.append(im.convert("RGB").tobytes())
        return list(batches), list(reads), data["frames"], pixels

    monkeypatch.delenv("KEYFRAME_OCR_TOP1_DIR", raising=False)
    before = run("default")
    monkeypatch.setenv("KEYFRAME_OCR_TOP1_DIR", str(tmp_path / "nonexistent"))
    assert run("with_cuda_setting") == before


@pytest.mark.hardware
def test_real_offline_mps_and_vision(monkeypatch, tmp_path):
    """Run explicitly on an Apple Silicon Mac. Does not load trained weights."""
    if os.environ.get("KEYFRAME_APPLE_SMOKE") != "1":
        pytest.skip("Opt in with KEYFRAME_APPLE_SMOKE=1 on an Apple Silicon Mac")
    import cv2
    from keyframe import frames

    assert (platform.system(), platform.machine().lower()) == ("Darwin", "arm64")
    assert frames.torch.backends.mps.is_available()
    monkeypatch.setenv("KEYFRAME_OCR_TOP1_DIR", str(tmp_path / "nonexistent"))
    preloader = frames.ModelPreloader(device="mps")
    assert preloader.get_ocr_engine() is None
    canvas = np.full((240, 1100, 3), 255, dtype=np.uint8)
    cv2.putText(canvas, "STATUS READY", (40, 155), cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 0), 6)
    image = Image.fromarray(canvas)
    rows = frames.read_text(image, None)
    assert "READY" in " ".join(row["text"].upper() for row in rows)

    class Probe:
        def encode_image(self, batch):
            assert batch.device.type == "mps"
            return batch.mean(dim=(2, 3))

    def prepare(im):
        return frames.torch.tensor(np.array(im), dtype=frames.torch.float32).permute(2, 0, 1)

    encoder = frames.CLIPEncoder(device="mps", preloaded=(Probe(), prepare, None))
    try:
        vectors = encoder.embed_images([image])
        np.testing.assert_allclose(vectors, np.full((1, 3), 3 ** -0.5), atol=0.002)
    finally:
        encoder.cleanup()
        preloader.shutdown()

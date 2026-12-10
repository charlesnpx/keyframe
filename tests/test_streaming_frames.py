from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from keyframe.pipeline.config import KeyframeExtractionConfig
from keyframe.pipeline.sampling import DecoderTimestampNormalizer, TargetTimeSampler
from keyframe.pipeline.streaming import (
    CandidateFrameCache,
    ClusteringWorkerError,
    FrameCacheError,
    _receive_worker_result,
    average_linkage_labels,
    cache_candidate_frames,
    stream_video_features,
)
from keyframe.visual import laplacian_sharpness, laplacian_sharpness_gray


def _video(path: Path, *, frames: int = 5) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (24, 16))
    assert writer.isOpened()
    try:
        for index in range(frames):
            writer.write(np.full((16, 24, 3), index * 30, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_streaming_pass_keeps_compact_metadata_and_caches_only_candidates(tmp_path):
    video = _video(tmp_path / "recording.mp4")
    batches = []

    def embed(images):
        batches.append(len(images))
        return np.ones((len(images), 3), dtype=np.float32)

    streamed = stream_video_features(video, 0.1, embed_images=embed)

    assert len(streamed.timestamps) == 5
    assert streamed.sampling_timing["source"] == "decoder_presentation_time"
    assert streamed.clip_embeddings.shape == (5, 3)
    assert len(streamed.pixel_digests) == 5
    assert streamed.frame_metrics.full_gray_stack.shape == (0, 0, 0)
    assert streamed.frame_metrics.content_gray_stack.shape == (0, 0, 0)
    assert streamed.frame_metrics.content_signature_stack.shape[0] == 5
    assert sum(batches) == 5

    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    provider = cache_candidate_frames(
        video,
        0.1,
        candidate_indices={1, 3},
        frame_sizes=streamed.frame_sizes,
        pixel_digests=streamed.pixel_digests,
        cache=cache,
    )
    first = provider[1]
    try:
        assert first.size == (24, 16)
    finally:
        first.close()
    with pytest.raises(KeyError):
        provider[0]
    cache_path = cache.path
    cache.cleanup()
    assert not cache_path.exists()


def test_candidate_cache_uses_recorded_source_frame_indices(tmp_path):
    video = _video(tmp_path / "recording.mp4", frames=5)
    streamed = stream_video_features(
        video,
        0.1,
        embed_images=lambda images: np.ones((len(images), 2), dtype=np.float32),
    )
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    provider = cache_candidate_frames(
        video,
        0.1,
        candidate_indices={1},
        frame_indices=[0, 3],
        frame_sizes=[streamed.frame_sizes[0], streamed.frame_sizes[3]],
        pixel_digests=[streamed.pixel_digests[0], streamed.pixel_digests[3]],
        cache=cache,
    )

    image = provider[1]
    try:
        assert np.asarray(image).mean() == pytest.approx(90, abs=4)
    finally:
        image.close()
        cache.cleanup()


def test_candidate_cache_rejects_union_above_configured_byte_limit(tmp_path):
    video = _video(tmp_path / "recording.mp4")
    streamed = stream_video_features(
        video,
        0.1,
        embed_images=lambda images: np.ones((len(images), 2), dtype=np.float32),
    )
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1)

    with pytest.raises(FrameCacheError, match="max_frame_cache_mb"):
        cache_candidate_frames(
            video,
            0.1,
            candidate_indices={0},
            frame_sizes=streamed.frame_sizes,
            pixel_digests=streamed.pixel_digests,
            cache=cache,
        )


@pytest.mark.parametrize("clusters", [0, 65])
def test_pass1_cluster_config_has_a_finite_safety_bound(clusters):
    with pytest.raises(ValueError, match="pass1_clusters"):
        KeyframeExtractionConfig(pass1_clusters=clusters)


def test_clustering_result_is_drained_before_the_worker_is_joined():
    calls = []

    class FakeWorker:
        exitcode = 0

        def is_alive(self):
            return True

        def join(self):
            calls.append("join")

    class FakeQueue:
        def get(self, timeout):
            calls.append(("get", timeout))
            return "ok", np.zeros((1024 * 1024,), dtype=np.int8)

    result = _receive_worker_result(FakeWorker(), FakeQueue(), timeout_seconds=1)

    assert result[0] == "ok"
    assert calls == [("get", 0.25)]


def test_clustering_worker_exit_without_result_is_controlled():
    class DeadWorker:
        exitcode = -9

        def is_alive(self):
            return False

        def join(self):
            pass

    class EmptyQueue:
        def get(self, timeout):
            from queue import Empty
            raise Empty

    with pytest.raises(ClusteringWorkerError, match="exited unexpectedly"):
        _receive_worker_result(DeadWorker(), EmptyQueue(), timeout_seconds=1)


def test_clustering_worker_timeout_is_controlled(monkeypatch):
    class LiveWorker:
        def is_alive(self):
            return True

        def join(self):
            pass

    class EmptyQueue:
        def get(self, timeout):
            from queue import Empty
            raise Empty

    clock = iter((0.0, 2.0))
    monkeypatch.setattr("keyframe.pipeline.streaming.time.monotonic", lambda: next(clock))

    with pytest.raises(ClusteringWorkerError, match="timed out"):
        _receive_worker_result(LiveWorker(), EmptyQueue(), timeout_seconds=1)


@pytest.mark.skipif(os.name == "nt", reason="isolated worker regression test requires Unix process limits")
def test_average_linkage_uses_a_spawned_worker_and_returns_labels():
    embeddings = np.asarray(
        [[1.0, 0.0], [0.9, 0.1], [0.0, 1.0], [0.1, 0.9]],
        dtype=np.float32,
    )

    labels = average_linkage_labels(embeddings, 2, max_memory_mb=2048)

    assert labels.shape == (4,)
    assert len(set(labels.tolist())) == 2


def _make_vfr_video(tmp_path: Path) -> Path:
    durations = [0.1, 0.25, 0.4, 0.15, 0.35, 0.2, 0.3, 0.25]
    lines: list[str] = []
    for index, duration in enumerate(durations):
        frame = np.full((32, 48, 3), (index * 31) % 256, dtype=np.uint8)
        cv2.rectangle(frame, (4 + index * 3, 4), (16 + index * 3, 24), (255, 200, 50), -1)
        image_path = tmp_path / f"vfr_frame_{index}.png"
        assert cv2.imwrite(str(image_path), frame)
        lines.append(f"file '{image_path.name}'")
        lines.append(f"duration {duration}")
    lines.append(f"file 'vfr_frame_{len(durations) - 1}.png'")
    concat_file = tmp_path / "vfr_concat.txt"
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    output_path = tmp_path / "synthetic_vfr.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-fps_mode",
            "vfr",
            "-c:v",
            "mpeg4",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ],
        check=True,
        capture_output=True,
    )
    return output_path


def _reference_full_read_samples(
    video_path: Path,
    interval_seconds: float,
) -> tuple[list[float], list[int], list[np.ndarray]]:
    cap = cv2.VideoCapture(str(video_path))
    assert cap.isOpened()
    normalizer = DecoderTimestampNormalizer()
    sampler = TargetTimeSampler(interval_seconds)
    timestamps: list[float] = []
    frame_indices: list[int] = []
    pixels: list[np.ndarray] = []
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            raw_seconds = float(cap.get(cv2.CAP_PROP_POS_MSEC)) / 1000.0
            ts = normalizer.observe(raw_seconds)
            if ts is None:
                frame_idx += 1
                continue
            decision = sampler.consider(ts)
            if decision is not None:
                timestamps.append(float(decision.timestamp))
                frame_indices.append(frame_idx)
                pixels.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            frame_idx += 1
        normalizer.finalize()
    finally:
        cap.release()
    return timestamps, frame_indices, pixels


def _make_cfr_video(path: Path, *, frames: int = 25, fps: float = 10.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 32))
    assert writer.isOpened()
    try:
        for index in range(frames):
            frame = np.full((32, 48, 3), (index * 10) % 256, dtype=np.uint8)
            cv2.rectangle(
                frame,
                (2 + (index % 10) * 3, 4),
                (12 + (index % 10) * 3, 26),
                ((index * 47) % 256, 200, 80),
                -1,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_grab_retrieve_matches_full_read_timestamps_and_pixels(tmp_path):
    cfr_video = _make_cfr_video(tmp_path / "cfr.mp4", frames=25)
    videos = [("cfr", cfr_video, 0.5)]
    if shutil.which("ffmpeg") is not None:
        videos.append(("vfr", _make_vfr_video(tmp_path), 0.5))

    for label, video_path, interval in videos:
        ref_timestamps, ref_indices, ref_pixels = _reference_full_read_samples(
            video_path, interval
        )
        captured_pixels: list[np.ndarray] = []

        def embed(images):
            for image in images:
                captured_pixels.append(np.asarray(image, dtype=np.uint8).copy())
            return np.ones((len(images), 3), dtype=np.float32)

        streamed = stream_video_features(video_path, interval, embed_images=embed)

        assert streamed.sampling_timing["decode_mode"] == "cv2_grab", label
        assert streamed.timestamps == pytest.approx(ref_timestamps), label
        assert streamed.frame_indices == ref_indices, label
        assert len(captured_pixels) == len(ref_pixels), label
        for idx, (got, expected) in enumerate(zip(captured_pixels, ref_pixels)):
            assert np.array_equal(got, expected), f"{label} sample {idx} pixels differ"
        assert streamed.pixel_digests == [""] * len(ref_timestamps), label


def test_cv2_laplacian_matches_reference_numpy_stencil():
    rng = np.random.default_rng(42)
    y_grad = np.linspace(0, 255, 180, dtype=np.float32)[:, None]
    x_grad = np.linspace(0, 255, 240, dtype=np.float32)[None, :]
    gray_u8 = np.clip(
        0.4 * y_grad + 0.3 * x_grad + rng.integers(0, 60, size=(180, 240)),
        0,
        255,
    ).astype(np.uint8)
    gray_u8[40:120, 60:180] = 240
    gray_u8[60:100, 80:160] = 15

    gray_f32 = gray_u8.astype(np.float32)
    padded = np.pad(gray_f32, 1, mode="edge")
    ref_lap = (
        -4.0 * padded[1:-1, 1:-1]
        + padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
    )
    expected = float(ref_lap.var())

    assert laplacian_sharpness_gray(gray_u8) == pytest.approx(expected, rel=1e-3)
    rgb_img = Image.fromarray(np.stack([gray_u8, gray_u8, gray_u8], axis=-1), mode="RGB")
    assert laplacian_sharpness(rgb_img) == pytest.approx(expected, rel=1e-3)
    assert laplacian_sharpness_gray(np.full((32, 32), 128, dtype=np.uint8)) == 0.0


def test_candidate_cache_integrity_still_rejects_corrupted_ppm(tmp_path):
    video = _video(tmp_path / "recording.mp4", frames=5)
    streamed = stream_video_features(
        video,
        0.1,
        embed_images=lambda images: np.ones((len(images), 2), dtype=np.float32),
    )
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    try:
        provider = cache_candidate_frames(
            video,
            0.1,
            candidate_indices={1},
            frame_indices=streamed.frame_indices,
            frame_sizes=streamed.frame_sizes,
            pixel_digests=streamed.pixel_digests,
            cache=cache,
        )
        valid = provider[1]
        valid.close()

        ppm_path = cache.path / "00000001.ppm"
        data = bytearray(ppm_path.read_bytes())
        data[-1] ^= 0xFF
        ppm_path.write_bytes(bytes(data))

        with pytest.raises(FrameCacheError, match="integrity verification"):
            provider[1]
    finally:
        cache.cleanup()


def test_extract_keyframes_emits_stage_timings_in_manifest_and_stdout(
    tmp_path, monkeypatch, capsys
):
    import json
    import keyframe.frames as frames_mod
    from keyframe.pipeline.orchestrator import extract_keyframes

    video = _make_cfr_video(tmp_path / "timings.mp4", frames=12, fps=10.0)

    class _FakePreloader:
        ocr_device = "cpu"
        paddle_runtime = None

        def __init__(self, **_kwargs):
            pass

        def get_clip(self):
            return None

        def release_clip(self):
            pass

        def get_florence(self):
            return None

        def release_florence(self):
            pass

        def get_ocr_engine(self):
            return None

        def release_ocr_engine(self):
            pass

        def shutdown(self):
            pass

    class _FakeCLIP:
        def __init__(self, **_kwargs):
            pass

        def embed_images(self, batch, batch_size=1):
            n = len(batch)
            emb = np.zeros((n, 4), dtype=np.float32)
            for idx in range(n):
                emb[idx, idx % 4] = 1.0
            return emb

        def cleanup(self):
            pass

    monkeypatch.setattr(frames_mod, "ModelPreloader", _FakePreloader)
    monkeypatch.setattr(frames_mod, "CLIPEncoder", _FakeCLIP)
    monkeypatch.setattr(frames_mod, "detect_scenes", lambda _v, ts: [(0, len(ts) - 1)])
    monkeypatch.setattr(
        frames_mod,
        "caption_candidates",
        lambda cands, _frames, **_kw: (["screen"] * len(cands), cands),
    )
    monkeypatch.setattr(
        frames_mod,
        "ocr_candidates",
        lambda cands, _frames, **_kw: ([""] * len(cands), cands),
    )

    out_dir = tmp_path / "out"
    result = extract_keyframes(
        video,
        out_dir,
        KeyframeExtractionConfig(sample_interval=0.2, pass1_clusters=2, device="cpu"),
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    timings = manifest["metadata"]["stage_timings_seconds"]
    expected_phases = [
        "decode_and_metrics",
        "clip_embed",
        "scene_detect",
        "proposal",
        "candidate_cache",
        "rescue_ocr",
        "florence",
        "final_ocr",
        "survival",
        "output",
    ]
    assert list(timings.keys()) == expected_phases
    assert all(isinstance(val, float) and val >= 0.0 for val in timings.values())

    stdout = capsys.readouterr().out
    summary_lines = [
        line for line in stdout.splitlines() if line.startswith("Frame extraction done in ")
    ]
    assert len(summary_lines) == 1
    for phase in expected_phases:
        assert f"{phase}=" in summary_lines[0]

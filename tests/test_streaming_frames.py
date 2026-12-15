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


def _make_cuts_and_scroll_video(path: Path, *, fps: float = 30.0) -> Path:
    width, height = 320, 240
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    assert writer.isOpened()
    try:
        # Scene 0 (frames 0..59, 0.0s-2.0s): bright light slide with dark header bar.
        slide_a = np.full((height, width, 3), (240, 240, 240), dtype=np.uint8)
        cv2.rectangle(slide_a, (0, 0), (width, 40), (30, 30, 30), -1)
        for _ in range(60):
            writer.write(slide_a)

        # Scene 1 (frames 60..140, 2.0s-4.7s): abrupt hard cut to a dark screen
        # that then gradually scrolls without any hard cut.
        y_coords = np.arange(height, dtype=np.float32)[:, None]
        for step in range(81):
            offset = 0.0 if step < 30 else (step - 30) * 1.5
            wave = 35.0 + 18.0 * np.sin((y_coords + offset) / 18.0)
            frame = np.repeat(wave.astype(np.uint8), width, axis=1)
            bgr = np.stack(
                [frame, frame, np.clip(frame + 10, 0, 255).astype(np.uint8)],
                axis=-1,
            )
            writer.write(bgr)

        # Scene 2 (frames 141..179, 4.7s-6.0s): abrupt hard cut (on an odd frame)
        # to a bright saturated cyan/white slide.
        slide_c = np.full((height, width, 3), (235, 245, 20), dtype=np.uint8)
        cv2.rectangle(slide_c, (20, 20), (300, 220), (245, 245, 245), 6)
        for _ in range(39):
            writer.write(slide_c)
    finally:
        writer.release()
    return path


def test_inline_scene_detection_matches_standalone_cuts_on_hard_cuts_and_scrolls(
    tmp_path, monkeypatch
):
    import keyframe.frames as frames_mod
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.contracts import (
        FeatureOutput,
        FrameStore,
        SampleTable,
        SamplingOutput,
    )
    from keyframe.pipeline.orchestrator import TemporalStage
    from keyframe.pipeline.trace import NoOpTraceSink

    video = _make_cuts_and_scroll_video(tmp_path / "cuts_and_scroll.mp4", fps=30.0)
    streamed = stream_video_features(
        video,
        0.5,
        embed_images=lambda images: np.ones((len(images), 3), dtype=np.float32),
        scene_detect_max_fps=15.0,
        scene_threshold=27.0,
    )

    assert streamed.sampling_timing["scene_detect_mode"] == "inline_pass1"
    assert streamed.sampling_timing["scene_detect_stride"] == 2
    assert streamed.detected_scenes is not None

    standalone_strided = frames_mod.detect_scenes(
        str(video), streamed.timestamps, threshold=27.0, frame_skip=1
    )
    standalone_full = frames_mod.detect_scenes(
        str(video), streamed.timestamps, threshold=27.0, frame_skip=0
    )

    assert len(streamed.detected_scenes) == 3
    assert streamed.detected_scenes == standalone_strided
    assert streamed.detected_scenes == standalone_full

    monkeypatch.setattr(
        frames_mod,
        "detect_scenes",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("TemporalStage should reuse inline detected_scenes")
        ),
    )
    sampling = SamplingOutput(
        frame_store=FrameStore(frames=[]),
        samples=SampleTable(
            timestamps=streamed.timestamps,
            frame_indices=streamed.frame_indices,
        ),
    )
    features = FeatureOutput(
        dhashes=streamed.dhashes,
        clip_embeddings=streamed.clip_embeddings,
        frame_metrics=streamed.frame_metrics,
        source_sharpness=streamed.source_sharpness,
        pixel_digests=streamed.pixel_digests,
        frame_sizes=streamed.frame_sizes,
        sampling_timing=streamed.sampling_timing,
        detected_scenes=streamed.detected_scenes,
    )
    ctx = make_context(
        KeyframeExtractionConfig(sample_interval=0.5, pass1_clusters=4),
        NoOpTraceSink(),
    )
    temporal = TemporalStage().run(video, sampling, features, ctx)
    assert temporal.scenes


@pytest.mark.skipif(
    shutil.which("ffmpeg") is None,
    reason="ffmpeg is required to synthesize VFR test video",
)
def test_inline_scene_detection_aligns_vfr_cuts_and_covers_all_samples(tmp_path):
    import keyframe.frames as frames_mod

    height, width = 240, 320
    slide_a = np.full((height, width, 3), (240, 240, 240), dtype=np.uint8)
    cv2.rectangle(slide_a, (0, 0), (width, 40), (30, 30, 30), -1)
    slide_b = np.full((height, width, 3), (30, 30, 50), dtype=np.uint8)
    cv2.rectangle(slide_b, (40, 40), (280, 200), (200, 60, 60), -1)
    slide_c = np.full((height, width, 3), (235, 245, 20), dtype=np.uint8)
    cv2.rectangle(slide_c, (20, 20), (300, 220), (245, 245, 245), 6)

    path_a = tmp_path / "vfr_slide_a.png"
    path_b = tmp_path / "vfr_slide_b.png"
    path_c = tmp_path / "vfr_slide_c.png"
    assert cv2.imwrite(str(path_a), slide_a)
    assert cv2.imwrite(str(path_b), slide_b)
    assert cv2.imwrite(str(path_c), slide_c)

    # 30fps (3s) -> cut -> 1fps (3s) -> cut -> 30fps (3s).
    lines: list[str] = []
    for _ in range(90):
        lines.append(f"file '{path_a.name}'")
        lines.append("duration 0.033333")
    for _ in range(3):
        lines.append(f"file '{path_b.name}'")
        lines.append("duration 1.0")
    for _ in range(90):
        lines.append(f"file '{path_c.name}'")
        lines.append("duration 0.033333")
    lines.append(f"file '{path_c.name}'")

    concat_file = tmp_path / "vfr_cuts_concat.txt"
    concat_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    video = tmp_path / "vfr_cuts.mp4"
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
            str(video),
        ],
        check=True,
        capture_output=True,
    )

    streamed = stream_video_features(
        video,
        0.5,
        embed_images=lambda images: np.ones((len(images), 3), dtype=np.float32),
        scene_detect_max_fps=15.0,
        scene_threshold=27.0,
    )
    standalone = frames_mod.detect_scenes(str(video), streamed.timestamps, threshold=27.0)

    assert streamed.detected_scenes is not None
    assert len(streamed.detected_scenes) == 3
    assert streamed.detected_scenes[0][0] == 0
    assert streamed.detected_scenes[-1][1] == len(streamed.timestamps) - 1
    assert streamed.detected_scenes == standalone


def test_exact_static_ocr_reuse_never_skips_small_text_badge_change(monkeypatch):
    import keyframe.frames as frames_mod
    from keyframe.dedupe import compute_dhash, hamming
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.contracts import (
        CandidateRecord,
        FeatureOutput,
        FrameStore,
        ProposalOutput,
        SampleTable,
        SamplingOutput,
    )
    from keyframe.pipeline.orchestrator import RescueEvidenceStage
    from keyframe.pipeline.trace import NoOpTraceSink
    from keyframe.scoring import assign_dwell_ids
    from keyframe.visual import build_frame_metric_table

    # Build a 1080p UI-like frame with a gentle horizontal luminance slope so
    # dHash bin comparisons have margin and a tiny 20x10px badge leaves dHash=0.
    x_grad = np.linspace(180, 245, 1920, dtype=np.uint8)[None, :, None]
    base_arr = np.repeat(np.repeat(x_grad, 1080, axis=0), 3, axis=2)
    base_arr[:80, :, :] = (32, 42, 64)
    base_arr[80:, :260, :] = (232, 236, 242)
    for row in range(160, 960, 90):
        base_arr[row : row + 2, 300:1820, :] = (170, 175, 185)

    # Sample 0 sits exactly hamming=6 away from base_arr so threshold-5 dwell
    # numbering (primary_selection) assigns sample 1 dwell_id=1 while default
    # threshold-6 assign_dwell_ids() keeps samples 0..3 in dwell_id=0.
    intro_arr = base_arr.copy()
    intro_arr[270:570, 1380:1500, :] = 140

    badge_arr = base_arr.copy()
    # Plant a small 20x10px red validation badge inside the content area.
    badge_arr[300:310, 600:620, :] = (220, 30, 30)

    identical_arr = base_arr.copy()

    frames = [
        Image.fromarray(intro_arr, mode="RGB"),
        Image.fromarray(base_arr, mode="RGB"),
        Image.fromarray(badge_arr, mode="RGB"),
        Image.fromarray(identical_arr, mode="RGB"),
    ]
    dhashes = [compute_dhash(img) for img in frames]
    metrics = build_frame_metric_table(
        frames, [0.0, 0.5, 1.0, 1.5], [0, 15, 30, 45]
    )

    assert hamming(dhashes[0], dhashes[1]) == 6
    assert assign_dwell_ids(dhashes, hamming_threshold=5) == [0, 1, 1, 1]
    assert assign_dwell_ids(dhashes) == [0, 0, 0, 0]

    # Confirm the 20x10px badge fools both dHash and low-res content_delta,
    # proving the full-frame pixel diff check is what prevents a recall miss.
    assert hamming(dhashes[2], dhashes[1]) == 0
    assert metrics.content_delta_between(2, 1) < 0.25
    assert hamming(dhashes[3], dhashes[1]) == 0
    assert metrics.content_delta_between(3, 1) < 0.25

    ocr_calls: list[int] = []

    def fake_ocr(img):
        arr = np.asarray(img)
        if np.array_equal(arr[300:310, 600:620, :], badge_arr[300:310, 600:620, :]):
            ocr_calls.append(2)
            return ["Account form", "Invalid email"]
        ocr_calls.append(1)
        return ["Account form"]

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: True)
    monkeypatch.setattr(frames_mod, "_ocr_apple_vision", fake_ocr)

    # Primary carries threshold-5 dwell_id=1 from primary selection; shortlist
    # candidates have dwell_id=None. RescueEvidenceStage must use one dwell_ids
    # numbering for both so reuse still triggers on sample 3.
    primary = (
        CandidateRecord(sample_idx=1, frame_idx=15, timestamp=0.5)
        .with_visual(clip_cluster=0, dhash=dhashes[1])
        .with_temporal(scene_id=0, dwell_id=1)
    )
    rescue_badge = (
        CandidateRecord(sample_idx=2, frame_idx=30, timestamp=1.0, origin="rescue")
        .with_visual(clip_cluster=0, dhash=dhashes[2])
        .with_temporal(scene_id=0)
    )
    rescue_identical = (
        CandidateRecord(sample_idx=3, frame_idx=45, timestamp=1.5, origin="rescue")
        .with_visual(clip_cluster=0, dhash=dhashes[3])
        .with_temporal(scene_id=0)
    )

    proposal = ProposalOutput(
        candidates=(primary,),
        rescue_shortlist=(rescue_badge, rescue_identical),
        proxy_rows=metrics.to_proxy_rows(),
        frame_metrics=metrics,
        rescue_budget=2,
        rescue_ocr_cap=4,
        temporal_window_count=1,
        scene_count=1,
    )
    sampling = SamplingOutput(
        frame_store=FrameStore(frames=frames),
        samples=SampleTable(
            timestamps=[0.0, 0.5, 1.0, 1.5], frame_indices=[0, 15, 30, 45]
        ),
    )
    features = FeatureOutput(
        dhashes=dhashes,
        clip_embeddings=np.ones((4, 4), dtype=np.float32),
        frame_metrics=metrics,
    )

    class _StubPreloader:
        def get_ocr_engine(self):
            return None

    ctx = make_context(KeyframeExtractionConfig(), NoOpTraceSink())
    RescueEvidenceStage(_StubPreloader()).run(proposal, sampling, ctx, features=features)

    # OCR must run on both the primary (1) and the 20x10px badge frame (2),
    # and must NOT run on the truly identical static frame (3).
    assert ocr_calls == [1, 2]
    by_idx = {cand.sample_idx: cand for cand in proposal.rescue_shortlist}
    assert by_idx[2].evidence.ocr_text == "Account form Invalid email"
    assert by_idx[2].evidence.ocr_cache_source == "rescue"
    assert by_idx[3].evidence.ocr_text == "Account form"
    assert by_idx[3].evidence.ocr_cache_source == "exact_static_reuse"


def test_decode_and_clip_embed_phases_parity_and_spill_to_disk(tmp_path, monkeypatch):
    import keyframe.frames as frames_mod
    import keyframe.pipeline.streaming as streaming_mod
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.orchestrator import ClipEmbedPhase, DecodeAndMetricsPhase
    from keyframe.pipeline.streaming import (
        CLIP_CROP_SIZE,
        FrameDecodeCancelled,
        _prepare_clip_crop,
        decode_video_metrics,
    )
    from keyframe.pipeline.trace import NoOpTraceSink

    def _reference_pil_clip_crop(rgb: np.ndarray, size: int = CLIP_CROP_SIZE) -> np.ndarray:
        h, w = rgb.shape[:2]
        if w <= h:
            new_w, new_h = size, int(size * h / w)
        else:
            new_h, new_w = size, int(size * w / h)
        img = Image.fromarray(rgb, mode="RGB")
        try:
            resized = img.resize((new_w, new_h), Image.BICUBIC)
            try:
                top = int(round((new_h - size) / 2.0))
                left = int(round((new_w - size) / 2.0))
                cropped = resized.crop((left, top, left + size, top + size))
                try:
                    return np.ascontiguousarray(np.asarray(cropped, dtype=np.uint8))
                finally:
                    cropped.close()
            finally:
                resized.close()
        finally:
            img.close()

    # Verify bit-for-bit PIL BICUBIC resize + center crop parity across aspect ratios.
    rng = np.random.default_rng(7)
    for h, w in ((32, 48), (48, 32), (101, 33), (33, 101), (1080, 1920), (224, 224)):
        sample_rgb = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        assert np.array_equal(
            _prepare_clip_crop(sample_rgb),
            _reference_pil_clip_crop(sample_rgb),
        ), f"PIL BICUBIC parity mismatch for {(h, w)}"

    video = _make_cfr_video(tmp_path / "parity.mp4", frames=20, fps=10.0)
    _ref_ts, _ref_idx, ref_pixels = _reference_full_read_samples(video, 0.2)
    expected_crops = [_reference_pil_clip_crop(rgb) for rgb in ref_pixels]

    cfg = KeyframeExtractionConfig(sample_interval=0.2, pass1_clusters=2, device="cpu")
    seen_batch_sizes = []
    seen_crop_sizes = set()
    captured_crops: list[np.ndarray] = []

    class _FakePreloader:
        def get_clip(self):
            return None

        def release_clip(self):
            pass

    class _DeterministicCLIP:
        def __init__(self, **_kwargs):
            pass

        def embed_images(self, batch, batch_size=32):
            seen_batch_sizes.append(len(batch))
            rows = []
            for img in batch:
                seen_crop_sizes.add(img.size)
                arr_u8 = np.asarray(img, dtype=np.uint8).copy()
                captured_crops.append(arr_u8)
                arr = arr_u8.astype(np.float32)
                rows.append(
                    np.array(
                        [arr[:, :, 0].mean(), arr[:, :, 1].mean(), arr[:, :, 2].mean()],
                        dtype=np.float32,
                    )
                )
            return np.vstack(rows)

        def cleanup(self):
            pass

    monkeypatch.setattr(frames_mod, "CLIPEncoder", _DeterministicCLIP)

    # 1. In-memory path (default 512 MiB buffer).
    ctx_mem = make_context(cfg, NoOpTraceSink())
    decoded_mem = DecodeAndMetricsPhase().run(video, ctx_mem)
    assert not decoded_mem.crop_buffer.spilled
    assert decoded_mem.crop_buffer.memory_bytes > 0
    sampling_mem, features_mem = ClipEmbedPhase(
        _FakePreloader(), "cpu", batch_size=4
    ).run(decoded_mem, ctx_mem)
    mem_crops = list(captured_crops)
    captured_crops.clear()

    # 2. Spill-to-disk path (small limit forces spill file inside staging dir).
    spill_dir = tmp_path / "staging-spill"
    ctx_spill = make_context(cfg, NoOpTraceSink())
    decoded_spill = DecodeAndMetricsPhase(
        max_clip_crop_buffer_mb=0.3,
        spill_dir=spill_dir,
    ).run(video, ctx_spill)
    assert decoded_spill.crop_buffer.spilled is True
    spill_path = decoded_spill.crop_buffer.spill_path
    assert spill_path is not None
    assert spill_path.parent == spill_dir
    assert spill_path.exists()
    assert decoded_spill.crop_buffer.memory_bytes == 0

    sampling_spill, features_spill = ClipEmbedPhase(
        _FakePreloader(), "cpu", batch_size=4
    ).run(decoded_spill, ctx_spill)
    spill_crops = list(captured_crops)

    # Spill file must be cleaned up after ClipEmbedPhase finishes.
    assert not spill_path.exists()

    # Verify exact bit-for-bit parity against direct PIL BICUBIC resize + center crop.
    assert len(mem_crops) == len(expected_crops)
    assert len(spill_crops) == len(expected_crops)
    for idx, expected in enumerate(expected_crops):
        assert np.array_equal(mem_crops[idx], expected), f"mem crop {idx} mismatch"
        assert np.array_equal(spill_crops[idx], expected), f"spill crop {idx} mismatch"

    assert seen_crop_sizes == {(CLIP_CROP_SIZE, CLIP_CROP_SIZE)}
    assert max(seen_batch_sizes) <= 4
    assert sampling_spill.samples.timestamps == sampling_mem.samples.timestamps
    assert sampling_spill.samples.frame_indices == sampling_mem.samples.frame_indices
    assert features_spill.dhashes == features_mem.dhashes
    assert features_spill.source_sharpness == pytest.approx(features_mem.source_sharpness)
    assert features_spill.detected_scenes == features_mem.detected_scenes
    assert np.array_equal(features_spill.clip_embeddings, features_mem.clip_embeddings)

    # 3. Mid-decode cancellation cleans up any spill file immediately.
    cancel_spill_dir = tmp_path / "cancel-spill"
    checks = 0

    def cancel_after_few_frames():
        nonlocal checks
        checks += 1
        return checks > 6

    with pytest.raises(FrameDecodeCancelled):
        decode_video_metrics(
            video,
            0.2,
            max_clip_crop_buffer_mb=0.1,
            spill_dir=cancel_spill_dir,
            cancel_check=cancel_after_few_frames,
        )
    if cancel_spill_dir.exists():
        assert list(cancel_spill_dir.iterdir()) == []

    # 4. Post-loop error cleans up spill file without leaking.
    post_err_spill_dir = tmp_path / "post-err-spill"
    monkeypatch.setattr(
        streaming_mod,
        "build_compact_frame_metric_table",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("post-loop boom")),
    )
    with pytest.raises(RuntimeError, match="post-loop boom"):
        decode_video_metrics(
            video,
            0.2,
            max_clip_crop_buffer_mb=0.1,
            spill_dir=post_err_spill_dir,
        )
    if post_err_spill_dir.exists():
        assert list(post_err_spill_dir.iterdir()) == []


def test_model_preloader_verify_ocr_ready_memoizes_releases_gpu_and_skips_macos(
    monkeypatch,
):
    import keyframe.frames as frames_mod
    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    loads = []
    verifies = []
    closes = []

    class _FakeClient:
        def __init__(self, device, worker_python, *, fail=False):
            self.device = device
            self.worker_python = worker_python
            self.propagate_cuda_oom = False
            self.fail = fail
            self.is_alive = True

        def verify(self):
            verifies.append(self.device)
            if self.fail:
                raise frames_mod.PaddleOCRRuntimeError("simulated oneDNN failure")
            return []

        def close(self):
            self.is_alive = False
            closes.append(self.device)

    fail_flag = [False]

    def fake_create_client(_self, selection, *, device, propagate_cuda_oom=False):
        loads.append((device, propagate_cuda_oom))
        client = _FakeClient(device, selection.worker_python, fail=fail_flag[0])
        client.propagate_cuda_oom = propagate_cuda_oom
        return client

    monkeypatch.setattr(frames_mod.ModelPreloader, "_create_ocr_client", fake_create_client)

    cpu_sel = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="cpu",
        worker_python="/fake/cpu/python",
        venv_dir="/fake/cpu",
    )
    gpu_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python="/fake/gpu/python",
        venv_dir="/fake/gpu",
    )

    # 1. macOS and need_ocr=False are no-ops.
    monkeypatch.setattr(frames_mod, "_is_macos", lambda: True)
    assert frames_mod.ModelPreloader(device="mps", need_ocr=True, ocr_device="cpu", paddle_runtime=cpu_sel).verify_ocr_ready() is False
    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    assert frames_mod.ModelPreloader(device="cpu", need_ocr=False, ocr_device="cpu", paddle_runtime=cpu_sel).verify_ocr_ready() is False
    assert loads == []

    # 2. CPU preloader verifies once, keeps client warm, and memoizes repeats.
    cpu_preloader = frames_mod.ModelPreloader(device="cpu", need_ocr=True, ocr_device="cpu", paddle_runtime=cpu_sel)
    assert cpu_preloader.verify_ocr_ready() is True
    assert cpu_preloader.verify_ocr_ready() is False
    cpu_preloader.get_ocr_engine()
    assert loads == [("cpu", False)]
    assert verifies == ["cpu"]
    assert closes == []

    # 3. GPU preloader with keep_warm=False closes GPU worker after verification,
    #    and skips repeating smoke check on respawn on the same device.
    loads.clear()
    verifies.clear()
    closes.clear()
    gpu_preloader = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_sel,
        keep_warm=False,
    )
    assert gpu_preloader.verify_ocr_ready(propagate_cuda_oom=True) is True
    assert closes == ["gpu:0"]
    assert gpu_preloader.verify_ocr_ready() is False
    gpu_preloader.get_ocr_engine()
    assert loads == [("gpu:0", True), ("gpu:0", False)]
    assert verifies == ["gpu:0"]

    # 4. OCR verification failure force-closes broken client so a subsequent attempt reloads.
    fail_flag[0] = True
    for ocr_device, sel, keep_warm in (("cpu", cpu_sel, False), ("gpu:0", gpu_sel, True)):
        loads.clear()
        closes.clear()
        failing = frames_mod.ModelPreloader(
            device="cuda:0" if ocr_device.startswith("gpu:") else "cpu",
            need_ocr=True,
            ocr_device=ocr_device,
            paddle_runtime=sel,
            keep_warm=keep_warm,
            vram_probe=lambda: (),
        )
        with pytest.raises(frames_mod.PaddleOCRRuntimeError, match="simulated oneDNN failure"):
            failing.verify_ocr_ready()
        assert closes == [ocr_device]
        assert failing.needs_ocr_verification is True
        failing.get_ocr_engine()
        assert len(loads) == 2


def test_model_preloader_lazy_resolution_dangling_symlink_reprovision_and_adhoc_close(
    tmp_path,
    monkeypatch,
):
    import json
    import keyframe.frames as frames_mod
    import keyframe.paddle_ocr_client as client_mod
    from keyframe.paddle_runtime import (
        PADDLE_VERSION,
        PADDLEOCR_VERSION,
        PaddleVenvManager,
        PaddleWorkerSelection,
    )
    from keyframe.pipeline.contracts import CandidateRecord
    from tests.test_paddle_ocr_client import make_fake_venv_python, write_fake_paddle_worker

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    fake_worker = write_fake_paddle_worker(tmp_path)
    monkeypatch.setattr(client_mod, "_DEFAULT_WORKER_SCRIPT", fake_worker)
    monkeypatch.setenv("FAKE_OCR_CONFIG", json.dumps({"compiled_with_cuda": True}))

    dangling_py = tmp_path / "dangling-python"
    dangling_py.symlink_to(tmp_path / "missing-python")
    repaired_py = make_fake_venv_python(tmp_path, "repaired-python", "repaired")

    ensure_calls = []
    repaired_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(repaired_py),
        venv_dir=str(tmp_path / "repaired"),
    )
    initial_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(dangling_py),
        venv_dir=str(tmp_path / "broken"),
    )

    def fake_ensure(_self, *, force=False, report_legacy=False):
        del report_legacy
        ensure_calls.append(("ensure", force))
        return repaired_sel if force else initial_sel

    monkeypatch.setattr(PaddleVenvManager, "ensure", fake_ensure)

    # 1. Lazy PaddleVenvManager resolution when paddle_runtime=None + single dangling-symlink reprovision.
    preloader = frames_mod.ModelPreloader(device="cuda:0", need_ocr=True)
    try:
        assert preloader.verify_ocr_ready() is True
        assert ensure_calls == [("ensure", False), ("ensure", True)]
        assert preloader.ocr_device == "gpu:0"
        assert preloader.paddle_runtime == repaired_sel
        assert preloader.needs_ocr_verification is False
    finally:
        preloader.shutdown()

    # 2. Direct ocr_candidates(preloaded_engine=None) closes ad-hoc client in finally:
    #    on both normal return and exception.
    closed = []

    class _TrackingClient:
        def __init__(self, worker_python, device, *, fail=False):
            self.worker_python = worker_python
            self.device = device
            self.propagate_cuda_oom = False
            self.is_alive = True
            self._fail = fail

        def predict(self, _image):
            if self._fail:
                raise frames_mod.PaddleOCRRuntimeError("worker died mid-frame")
            return [{"text": "Hello", "score": 0.95}, {"text": "noise", "score": 0.4}]

        def close(self):
            self.is_alive = False
            closed.append(self.worker_python)

    monkeypatch.setattr(
        frames_mod.ModelPreloader,
        "_create_ocr_client",
        lambda _self, sel, *, device, propagate_cuda_oom=False: _TrackingClient(
            sel.worker_python, device
        ),
    )
    cand = CandidateRecord(sample_idx=0, frame_idx=0, timestamp=0.0)
    img = Image.new("RGB", (16, 16), (255, 255, 255))
    texts, _updated = frames_mod.ocr_candidates(
        (cand,),
        [img],
        preloaded_engine=None,
        paddle_runtime=repaired_sel,
    )
    assert texts == ["Hello"]
    assert closed == [str(repaired_py)]

    closed.clear()
    monkeypatch.setattr(
        frames_mod.ModelPreloader,
        "_create_ocr_client",
        lambda _self, sel, *, device, propagate_cuda_oom=False: _TrackingClient(
            sel.worker_python, device, fail=True
        ),
    )
    with pytest.raises(frames_mod.PaddleOCRRuntimeError, match="worker died mid-frame"):
        frames_mod.ocr_candidates(
            (cand,),
            [img],
            preloaded_engine=None,
            paddle_runtime=repaired_sel,
        )
    assert closed == [str(repaired_py)]


def test_model_preloader_real_client_fallback_oom_reprovision_and_explicit_cpu(
    tmp_path,
    monkeypatch,
):
    import json
    import keyframe.frames as frames_mod
    import keyframe.gpu_probe as gpu_probe_mod
    import keyframe.paddle_ocr_client as client_mod
    from keyframe.paddle_runtime import (
        PADDLE_VERSION,
        PADDLEOCR_VERSION,
        PaddleVenvManager,
        PaddleWorkerSelection,
        clear_gpu_failure_marker,
        gpu_failure_marker_path,
        load_gpu_failure_marker,
    )
    from keyframe.pipeline.contracts import CandidateRecord
    from tests.test_paddle_ocr_client import make_fake_venv_python, write_fake_paddle_worker

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    fake_worker = write_fake_paddle_worker(tmp_path)
    monkeypatch.setattr(client_mod, "_DEFAULT_WORKER_SCRIPT", fake_worker)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setattr(
        gpu_probe_mod,
        "probe_nvidia",
        lambda **_kw: gpu_probe_mod.NvidiaProbe(
            devices=(
                gpu_probe_mod.NvidiaDevice(
                    logical_index=0,
                    physical_id="0",
                    name="Fake RTX",
                    capability=(8, 9),
                    uuid="GPU-test-0000",
                    driver_version="550.54.15",
                ),
            ),
            cuda_version=(12, 6),
            reason="ok",
        ),
    )

    gpu_py = make_fake_venv_python(tmp_path, "gpu-python", "gpu")
    cpu_py = make_fake_venv_python(tmp_path, "cpu-python", "cpu")
    repaired_gpu_py = make_fake_venv_python(tmp_path, "repaired-gpu-python", "repaired_gpu")

    gpu_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(gpu_py),
        venv_dir=str(tmp_path / "venv-gpu"),
    )
    cpu_sel = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version="3.3.1-cpu",
        paddleocr_version="3.8.0-cpu",
        ocr_device="cpu",
        cuda_flavor=None,
        worker_python=str(cpu_py),
        venv_dir=str(tmp_path / "venv-cpu"),
    )
    repaired_gpu_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(repaired_gpu_py),
        venv_dir=str(tmp_path / "venv-gpu-repaired"),
    )

    ensure_calls: list[tuple[str, bool]] = []
    ensure_cpu_calls: list[bool] = []

    def fake_ensure(_self, *, force=False, report_legacy=False):
        del report_legacy
        ensure_calls.append(("ensure", force))
        return repaired_gpu_sel

    def fake_ensure_cpu(_self, *, force=False):
        ensure_cpu_calls.append(force)
        return cpu_sel

    monkeypatch.setattr(PaddleVenvManager, "ensure", fake_ensure)
    monkeypatch.setattr(PaddleVenvManager, "ensure_cpu", fake_ensure_cpu)

    cand = CandidateRecord(sample_idx=0, frame_idx=0, timestamp=0.0)
    img = Image.new("RGB", (16, 16), (255, 255, 255))

    # (a) Non-OOM GPU fallback -> records paddle-gpu-failure.json and syncs preloader.paddle_runtime.
    monkeypatch.setenv(
        "FAKE_OCR_CONFIG",
        json.dumps(
            {
                "profiles": {
                    "gpu:gpu:0": {
                        "compiled_with_cuda": True,
                        "predict_actions": [
                            {
                                "mode": "error",
                                "code": "worker_error",
                                "message": "CUDA kernel launch error",
                            }
                        ],
                    },
                    "gpu:cpu": {
                        "compiled_with_cuda": True,
                        "predict_actions": [
                            {
                                "mode": "error",
                                "code": "worker_error",
                                "message": "same-venv CPU failed",
                            }
                        ],
                    },
                    "cpu:cpu": {"compiled_with_cuda": False},
                }
            }
        ),
    )
    preloader_a = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_sel,
    )
    try:
        assert preloader_a.verify_ocr_ready() is True
        marker = load_gpu_failure_marker()
        assert marker is not None
        assert "CUDA kernel launch error" in marker["reason"]
        assert marker["driver_version"] == "550.54.15"
        assert marker["gpu_uuid"] == "GPU-test-0000"
        assert preloader_a.ocr_device == "cpu"
        assert preloader_a.needs_ocr_verification is False
        assert preloader_a.paddle_runtime.status == "cpu"
        assert preloader_a.paddle_runtime.ocr_device == "cpu"
        assert preloader_a.paddle_runtime.distribution == "paddlepaddle"
        assert preloader_a.paddle_runtime.cuda_flavor is None
        assert preloader_a.paddle_runtime.venv_dir == str(tmp_path / "venv-cpu")
        assert preloader_a.paddle_runtime.version == cpu_sel.version
        assert preloader_a.paddle_runtime.paddleocr_version == cpu_sel.paddleocr_version
        assert preloader_a.paddle_runtime.worker_python == str(cpu_py)
    finally:
        preloader_a.shutdown()

    clear_gpu_failure_marker()
    assert not gpu_failure_marker_path().exists()

    # (b) OOM fallback to Step 3 CPU venv (propagate_cuda_oom=False) -> syncs CPU metadata
    #     WITHOUT writing paddle-gpu-failure.json, and flips needs_ocr_verification on device change.
    monkeypatch.setenv(
        "FAKE_OCR_CONFIG",
        json.dumps(
            {
                "profiles": {
                    "gpu:gpu:0": {
                        "compiled_with_cuda": True,
                        "predict_actions": [
                            {
                                "mode": "error",
                                "code": "cuda_oom",
                                "message": "CUDA out of memory during predict",
                                "skip_smoke": True,
                            }
                        ],
                    },
                    "gpu:cpu": {
                        "compiled_with_cuda": True,
                        "predict_actions": [
                            {
                                "mode": "error",
                                "code": "worker_error",
                                "message": "same-venv CPU failed",
                            }
                        ],
                    },
                    "cpu:cpu": {"compiled_with_cuda": False},
                }
            }
        ),
    )
    preloader_b = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_sel,
    )
    try:
        assert preloader_b.verify_ocr_ready() is True
        assert preloader_b.ocr_device == "gpu:0"
        assert preloader_b.needs_ocr_verification is False

        engine_b = preloader_b.get_ocr_engine(propagate_cuda_oom=False)
        texts_b, _ = frames_mod.ocr_candidates((cand,), [img], preloaded_engine=engine_b)
        assert texts_b == ["cpu:cpu:16x16"]
        assert not gpu_failure_marker_path().exists()
        assert preloader_b.ocr_device == "cpu"
        assert preloader_b.needs_ocr_verification is True
        preloader_b.release_ocr_engine()
        assert preloader_b.needs_ocr_verification is True
        assert preloader_b.paddle_runtime.status == "cpu"
        assert preloader_b.paddle_runtime.ocr_device == "cpu"
        assert preloader_b.paddle_runtime.distribution == "paddlepaddle"
        assert preloader_b.paddle_runtime.cuda_flavor is None
        assert preloader_b.paddle_runtime.venv_dir == str(tmp_path / "venv-cpu")
        assert preloader_b.paddle_runtime.version == cpu_sel.version
        assert preloader_b.paddle_runtime.paddleocr_version == cpu_sel.paddleocr_version
        assert preloader_b.paddle_runtime.worker_python == str(cpu_py)
    finally:
        preloader_b.shutdown()

    # (c) Post-release dangling-symlink FileNotFoundError -> triggers single reprovision_worker
    #     retry automatically during ocr_candidates (even when needs_ocr_verification is False).
    ensure_calls.clear()
    monkeypatch.setenv(
        "FAKE_OCR_CONFIG",
        json.dumps(
            {
                "profiles": {
                    "gpu:gpu:0": {"compiled_with_cuda": True},
                    "repaired_gpu:gpu:0": {"compiled_with_cuda": True},
                }
            }
        ),
    )
    gpu_link = tmp_path / "gpu-link-python"
    gpu_link.symlink_to(gpu_py)
    gpu_link_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(gpu_link),
        venv_dir=str(tmp_path / "venv-gpu"),
    )
    preloader_c = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_link_sel,
    )
    try:
        assert preloader_c.verify_ocr_ready() is True
        assert preloader_c.needs_ocr_verification is False
        gpu_link.unlink()
        gpu_link.symlink_to(tmp_path / "missing-after-release")

        engine_c = preloader_c.get_ocr_engine()
        texts_c, _ = frames_mod.ocr_candidates((cand,), [img], preloaded_engine=engine_c)
        assert texts_c == ["repaired_gpu:gpu:0:16x16"]
        assert ensure_calls == [("ensure", True)]
        assert preloader_c.paddle_runtime == repaired_gpu_sel
        assert not gpu_failure_marker_path().exists()
    finally:
        preloader_c.shutdown()

    # (d) Explicit ocr_device="cpu" with paddle_runtime=None calls ensure_cpu() rather than ensure().
    ensure_calls.clear()
    ensure_cpu_calls.clear()
    preloader_d = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="cpu",
        paddle_runtime=None,
    )
    try:
        engine_d = preloader_d.get_ocr_engine()
        assert ensure_calls == []
        assert ensure_cpu_calls == [False]
        assert preloader_d.ocr_device == "cpu"
        assert preloader_d.paddle_runtime == cpu_sel
        assert engine_d.device == "cpu"
        assert engine_d.worker_python == str(cpu_py)
    finally:
        preloader_d.shutdown()


def test_dangling_gpu_symlink_reprovision_to_cpu_preserves_marker_and_supports_warm_respawn(
    tmp_path,
    monkeypatch,
):
    import json
    import keyframe.frames as frames_mod
    import keyframe.paddle_ocr_client as client_mod
    from keyframe.paddle_runtime import (
        PADDLE_VERSION,
        PADDLEOCR_VERSION,
        PaddleVenvManager,
        PaddleWorkerSelection,
        clear_gpu_failure_marker,
        load_gpu_failure_marker,
        record_gpu_worker_failure,
    )
    from keyframe.pipeline.contracts import CandidateRecord
    from tests.test_paddle_ocr_client import make_fake_venv_python, write_fake_paddle_worker

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    fake_worker = write_fake_paddle_worker(tmp_path)
    monkeypatch.setattr(client_mod, "_DEFAULT_WORKER_SCRIPT", fake_worker)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv(
        "FAKE_OCR_CONFIG",
        json.dumps(
            {
                "profiles": {
                    "gpu:gpu:0": {"compiled_with_cuda": True},
                    "cpu:cpu": {"compiled_with_cuda": False},
                }
            }
        ),
    )

    gpu_py = make_fake_venv_python(tmp_path, "gpu-python", "gpu")
    cpu_py = make_fake_venv_python(tmp_path, "cpu-python", "cpu")
    gpu_failure_msg = "GPU setup failed: driver rejected CUDA"
    cpu_repaired_sel = PaddleWorkerSelection(
        status="cpu",
        distribution="paddlepaddle",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="cpu",
        cuda_flavor=None,
        worker_python=str(cpu_py),
        venv_dir=str(tmp_path / "venv-cpu"),
        reason="GPU setup failed; using verified CPU PaddleOCR worker",
        gpu_failure=gpu_failure_msg,
    )

    def fake_ensure(_self, *, force=False, report_legacy=False):
        del report_legacy
        assert force is True
        record_gpu_worker_failure(
            gpu_failure_msg,
            driver_version="550.54.15",
            gpu_uuid="GPU-test-0000",
        )
        return cpu_repaired_sel

    monkeypatch.setattr(PaddleVenvManager, "ensure", fake_ensure)

    # 1. Initial verify_ocr_ready() on a dangling GPU symlink reprovisions to CPU,
    #    spawns with --device cpu (compiled_with_cuda=False), and preserves the
    #    ensure(force=True) failure marker and paddle_runtime.gpu_failure untouched.
    dangling_py = tmp_path / "dangling-gpu-python"
    dangling_py.symlink_to(tmp_path / "missing-gpu-python")
    dangling_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(dangling_py),
        venv_dir=str(tmp_path / "venv-gpu"),
    )
    preloader_init = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=dangling_sel,
    )
    try:
        assert preloader_init.verify_ocr_ready() is True
        assert preloader_init.ocr_device == "cpu"
        assert preloader_init.needs_ocr_verification is False
        assert preloader_init.paddle_runtime == cpu_repaired_sel
        assert preloader_init.paddle_runtime.gpu_failure == gpu_failure_msg
        marker = load_gpu_failure_marker()
        assert marker is not None
        assert marker["reason"] == gpu_failure_msg
        engine = preloader_init.get_ocr_engine()
        assert engine.device == "cpu"
        assert engine.worker_python == str(cpu_py)
        assert engine.gpu_fallback_reason is None
    finally:
        preloader_init.shutdown()

    clear_gpu_failure_marker()

    # 2. Warm respawn after prior GPU predictions (_prediction_count > 0) when the
    #    GPU symlink becomes dangling succeeds on CPU without crashing or overwriting state.
    gpu_link = tmp_path / "warm-gpu-link"
    gpu_link.symlink_to(gpu_py)
    warm_gpu_sel = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=str(gpu_link),
        venv_dir=str(tmp_path / "venv-gpu"),
    )
    preloader_warm = frames_mod.ModelPreloader(
        device="cuda:0",
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=warm_gpu_sel,
        keep_warm=True,
    )
    cand = CandidateRecord(sample_idx=0, frame_idx=0, timestamp=0.0)
    img = Image.new("RGB", (16, 16), (255, 255, 255))
    try:
        engine_warm = preloader_warm.get_ocr_engine()
        first_texts, _ = frames_mod.ocr_candidates((cand,), [img], preloaded_engine=engine_warm)
        assert first_texts == ["gpu:gpu:0:16x16"]
        assert engine_warm._prediction_count == 1

        engine_warm.close()
        gpu_link.unlink()
        gpu_link.symlink_to(tmp_path / "deleted-gpu-python")

        second_texts, _ = frames_mod.ocr_candidates((cand,), [img], preloaded_engine=engine_warm)
        assert second_texts == ["cpu:cpu:16x16"]
        assert engine_warm.device == "cpu"
        assert engine_warm.worker_python == str(cpu_py)
        assert engine_warm.gpu_fallback_reason is None
        assert preloader_warm.ocr_device == "cpu"
        assert preloader_warm.paddle_runtime == cpu_repaired_sel
        marker = load_gpu_failure_marker()
        assert marker is not None
        assert marker["reason"] == gpu_failure_msg
    finally:
        preloader_warm.shutdown()


def test_rescue_evidence_stage_releases_ocr_engine_in_finally(monkeypatch):
    from keyframe.pipeline import orchestrator
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.contracts import FrameStore, ProposalOutput, SampleTable, SamplingOutput
    from keyframe.pipeline.trace import NoOpTraceSink

    class _TrackingPreloader:
        ocr_device = "gpu:0"

        def __init__(self):
            self.releases = 0

        def release_ocr_engine(self):
            self.releases += 1

        def shutdown(self):
            pass

    ctx = make_context(KeyframeExtractionConfig(device="cpu"), NoOpTraceSink())
    proposal = ProposalOutput(
        candidates=(),
        rescue_shortlist=(),
        proxy_rows=[],
        rescue_budget=0,
        rescue_ocr_cap=0,
        temporal_window_count=0,
        scene_count=0,
        legacy_proxy_dropped_count=0,
        frame_metrics=None,
    )
    sampling = SamplingOutput(
        frame_store=FrameStore(frames=[]),
        samples=SampleTable(timestamps=[], frame_indices=[]),
    )

    # 1. Normal return releases OCR engine.
    preloader = _TrackingPreloader()
    stage = orchestrator.RescueEvidenceStage(preloader)
    stage.run(proposal, sampling, ctx)
    assert preloader.releases == 1

    # 2. Exception still releases OCR engine via finally: (both unscheduled and scheduled).
    monkeypatch.setattr(
        orchestrator.RescueEvidenceStage,
        "_run_once",
        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("rescue boom")),
    )
    preloader_err = _TrackingPreloader()
    with pytest.raises(RuntimeError, match="rescue boom"):
        orchestrator.RescueEvidenceStage(preloader_err).run(proposal, sampling, ctx)
    assert preloader_err.releases == 1

    class _FakeScheduler:
        def run_phase(self, _demand, fn, *, cleanup_on_oom=None):
            del cleanup_on_oom
            return fn(type("Lease", (), {"coscheduled_at_launch": False})())

    preloader_sched = _TrackingPreloader()
    with pytest.raises(RuntimeError, match="rescue boom"):
        orchestrator.RescueEvidenceStage(
            preloader_sched, gpu_scheduler=_FakeScheduler()
        ).run(proposal, sampling, ctx)
    assert preloader_sched.releases == 1


def test_extract_keyframes_verifies_ocr_before_sampling_and_aborts_on_failure(
    tmp_path,
    monkeypatch,
):
    import keyframe.frames as frames_mod
    from keyframe.pipeline import orchestrator

    video = tmp_path / "preflight_order.mp4"

    # 1. OCR failure aborts immediately before StreamingAnalysisStage starts.
    sampling_started = False

    def fail_if_sampling_runs(*_args, **_kwargs):
        nonlocal sampling_started
        sampling_started = True
        raise AssertionError("StreamingAnalysisStage must not run when OCR preflight fails")

    class _FailingPreloader:
        ocr_device = "cpu"
        paddle_runtime = None
        needs_ocr_verification = True

        def verify_ocr_ready(self, *, propagate_cuda_oom=False):
            del propagate_cuda_oom
            raise frames_mod.PaddleOCRRuntimeError("broken CPU oneDNN")

        def release_ocr_engine(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(orchestrator.StreamingAnalysisStage, "run", fail_if_sampling_runs)
    with pytest.raises(frames_mod.PaddleOCRRuntimeError, match="broken CPU oneDNN"):
        orchestrator.extract_keyframes(
            video,
            tmp_path / "aborted",
            KeyframeExtractionConfig(sample_interval=0.2, pass1_clusters=2, device="cpu"),
            preloader=_FailingPreloader(),
        )
    assert sampling_started is False

    # 2. Successful OCR preflight runs before sampling and coordinates with gpu_scheduler.
    events = []

    class _StopAtSampling(RuntimeError):
        pass

    class _FakeScheduler:
        def run_phase(self, demand, fn, *, cleanup_on_oom=None):
            del cleanup_on_oom
            events.append(("scheduler", demand.stage, demand.device))
            return fn(type("Lease", (), {"coscheduled_at_launch": False})())

    class _RecordingPreloader:
        ocr_device = "gpu:0"
        paddle_runtime = None
        needs_ocr_verification = True

        def verify_ocr_ready(self, *, propagate_cuda_oom=False):
            events.append(("verify_ocr_ready", propagate_cuda_oom))
            self.needs_ocr_verification = False
            return True

        def release_ocr_engine(self):
            pass

        def shutdown(self):
            pass

    def stop_at_sampling(_self, _video_path, _ctx):
        events.append(("streaming_analysis",))
        raise _StopAtSampling()

    monkeypatch.setattr(orchestrator.StreamingAnalysisStage, "run", stop_at_sampling)

    with pytest.raises(_StopAtSampling):
        orchestrator.extract_keyframes(
            video,
            tmp_path / "ok",
            KeyframeExtractionConfig(
                sample_interval=0.2,
                pass1_clusters=2,
                device="cpu",
                ocr_device="gpu:0",
            ),
            gpu_scheduler=_FakeScheduler(),
            preloader=_RecordingPreloader(),
        )

    assert events == [
        ("scheduler", "frames.rescue_ocr", "gpu:0"),
        ("verify_ocr_ready", False),
        ("streaming_analysis",),
    ]

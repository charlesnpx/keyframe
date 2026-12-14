from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile

import cv2
import numpy as np
import pytest

from keyframe.artifacts import sampling_checkpoint_path
from keyframe.frame_generation import FrameGenerationSession, StagedFrameGeneration
from keyframe.media_preflight import VideoTimingMetadata
from keyframe.pipeline.config import KeyframeExtractionConfig
from keyframe.pipeline.contracts import (
    FeatureOutput,
    FrameStore,
    SampleTable,
    SamplingOutput,
)
from keyframe.pipeline.orchestrator import StreamingAnalysisStage, extract_keyframes
from keyframe.pipeline.sampling_checkpoint import (
    SAMPLING_CHECKPOINT_SCHEMA_VERSION,
    SamplingCheckpointError,
    SamplingCheckpointMismatch,
    has_matching_sampling_checkpoint,
    load_sampling_checkpoint,
    resolve_sampling_checkpoint_dir,
    try_load_sampling_checkpoint,
    write_sampling_checkpoint,
)
from keyframe.pipeline.streaming import decode_video_metrics, embed_clip_crops
from keyframe.visual import FrameMetricTable


def _make_video(path: Path, *, frames: int = 16, fps: float = 8.0) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    assert writer.isOpened()
    try:
        for index in range(frames):
            img = np.full((48, 64, 3), (index * 15) % 256, dtype=np.uint8)
            cv2.rectangle(
                img,
                (4 + (index % 4) * 10, 8),
                (20 + (index % 4) * 10, 38),
                (240, (index * 37) % 256, 40),
                -1,
            )
            cv2.line(img, (0, 24), (63, (index * 3) % 48), (255, 255, 255), 2)
            writer.write(img)
    finally:
        writer.release()
    return path


def _sample_video_timing(duration_seconds: float = 2.0) -> VideoTimingMetadata:
    return VideoTimingMetadata(
        classification="cfr",
        reason="equal reduced rates and consistent duration/frame count",
        avg_frame_rate="8/1",
        r_frame_rate="8/1",
        time_base="1/1000",
        stream_start_seconds=0.0,
        duration_seconds=duration_seconds,
        duration_source="stream_duration",
        duration_ts=int(duration_seconds * 1000),
        nb_frames=16,
        nominal_frame_rate=8.0,
        expected_duration_seconds=duration_seconds,
        duration_delta_seconds=0.0,
        duration_tolerance_seconds=0.125,
    )


def _deterministic_clip_embed(images) -> np.ndarray:
    rows = []
    for image in images:
        arr = np.asarray(image, dtype=np.float32) / 255.0
        vec = np.array(
            [
                float(arr[:, :, 0].mean()),
                float(arr[:, :, 1].mean()),
                float(arr[:, :, 2].mean()),
                float(arr.std()),
            ],
            dtype=np.float32,
        )
        norm = float(np.linalg.norm(vec))
        rows.append(vec / norm if norm > 0 else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
    return np.vstack(rows).astype(np.float32)


def _make_pass1_outputs(
    video: Path,
    cfg: KeyframeExtractionConfig,
) -> tuple[SamplingOutput, FeatureOutput]:
    decoded = decode_video_metrics(
        video,
        cfg.sample_interval,
        video_timing=cfg.video_timing,
        scene_detect_max_fps=cfg.scene_detect_max_fps,
        scene_threshold=cfg.scene_threshold,
    )
    streamed = embed_clip_crops(decoded, embed_images=_deterministic_clip_embed)
    sampling = SamplingOutput(
        frame_store=FrameStore(frames=[]),
        samples=SampleTable(
            timestamps=list(streamed.timestamps),
            frame_indices=list(streamed.frame_indices),
        ),
    )
    features = FeatureOutput(
        dhashes=list(streamed.dhashes),
        clip_embeddings=streamed.clip_embeddings,
        frame_metrics=streamed.frame_metrics,
        source_sharpness=list(streamed.source_sharpness),
        pixel_digests=list(streamed.pixel_digests),
        frame_sizes=list(streamed.frame_sizes),
        sampling_timing=dict(streamed.sampling_timing),
        detected_scenes=(
            list(streamed.detected_scenes)
            if streamed.detected_scenes is not None
            else None
        ),
    )
    return sampling, features


def _assert_frame_metrics_equal(left: FrameMetricTable | None, right: FrameMetricTable | None) -> None:
    if left is None or right is None:
        assert left is right
        return
    for field_name in FrameMetricTable.__dataclass_fields__:
        a = getattr(left, field_name)
        b = getattr(right, field_name)
        assert isinstance(a, np.ndarray) and isinstance(b, np.ndarray), field_name
        assert a.dtype == b.dtype, f"{field_name} dtype mismatch: {a.dtype} != {b.dtype}"
        assert a.shape == b.shape, f"{field_name} shape mismatch: {a.shape} != {b.shape}"
        assert np.array_equal(a, b), f"{field_name} values mismatch"


def test_resolve_sampling_checkpoint_dir_handles_staged_and_direct_paths(tmp_path):
    durable = tmp_path / "video_extracted"
    staged_frames = durable / "keyframe-run-abc123" / "frames"

    assert (
        resolve_sampling_checkpoint_dir(staged_frames, report_output_dir=durable / "frames")
        == durable
    )
    assert (
        resolve_sampling_checkpoint_dir(staged_frames, report_output_dir=durable)
        == durable
    )
    assert resolve_sampling_checkpoint_dir(durable) == durable


def test_sampling_checkpoint_atomic_write_and_exact_roundtrip(tmp_path, monkeypatch):
    import keyframe.artifacts as artifacts_mod

    video = _make_video(tmp_path / "recording.mp4")
    cfg = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=3,
        video_timing=_sample_video_timing(),
        scene_detect_max_fps=12.0,
        scene_threshold=25.0,
    )
    sampling, features = _make_pass1_outputs(video, cfg)
    # Force an unsigned 64-bit dhash with the top bit set to ensure no int64 overflow.
    features.dhashes[0] = (1 << 63) | 0x123456789ABCDEF

    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    written = write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )
    assert written == checkpoint
    assert checkpoint.is_file()
    assert list(checkpoint.parent.glob(f"{checkpoint.name}.tmp-*")) == []
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)

    loaded_sampling, loaded_features = load_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
    )
    assert loaded_sampling.frame_store.frames == []
    assert loaded_sampling.samples.timestamps == sampling.samples.timestamps
    assert loaded_sampling.samples.frame_indices == sampling.samples.frame_indices
    assert loaded_features.dhashes == features.dhashes
    assert all(type(value) is int for value in loaded_features.dhashes)
    assert loaded_features.clip_embeddings.dtype == features.clip_embeddings.dtype
    assert loaded_features.clip_embeddings.shape == features.clip_embeddings.shape
    assert np.array_equal(loaded_features.clip_embeddings, features.clip_embeddings)
    _assert_frame_metrics_equal(loaded_features.frame_metrics, features.frame_metrics)
    assert loaded_features.source_sharpness == features.source_sharpness
    assert loaded_features.pixel_digests == features.pixel_digests
    assert loaded_features.frame_sizes == features.frame_sizes
    assert all(isinstance(item, tuple) for item in loaded_features.frame_sizes)
    assert loaded_features.sampling_timing == features.sampling_timing
    assert loaded_features.detected_scenes == features.detected_scenes
    if loaded_features.detected_scenes is not None:
        assert all(isinstance(scene, tuple) for scene in loaded_features.detected_scenes)

    # Atomic replace failure preserves the existing checkpoint and cleans up temp sibling.
    original_bytes = checkpoint.read_bytes()
    monkeypatch.setattr(
        artifacts_mod.os,
        "replace",
        lambda _src, _dst: (_ for _ in ()).throw(OSError("injected replace error")),
    )
    with pytest.raises(OSError, match="injected replace error"):
        write_sampling_checkpoint(
            checkpoint,
            video_path=video,
            config=cfg,
            sampling=sampling,
            features=features,
        )
    assert checkpoint.read_bytes() == original_bytes
    assert list(checkpoint.parent.glob(f"{checkpoint.name}.tmp-*")) == []


def test_sampling_checkpoint_roundtrips_none_optional_fields(tmp_path):
    video = _make_video(tmp_path / "minimal.mp4")
    cfg = KeyframeExtractionConfig(sample_interval=0.25)
    sampling = SamplingOutput(
        frame_store=FrameStore(frames=[]),
        samples=SampleTable(timestamps=[0.0, 0.5, 1.0, 1.5], frame_indices=[0, 4, 8, 12]),
    )
    features = FeatureOutput(
        dhashes=[1, 2, 3, 4],
        clip_embeddings=np.eye(4, dtype=np.float32),
        frame_metrics=None,
        source_sharpness=[],
        pixel_digests=[],
        frame_sizes=[],
        sampling_timing={"source": "decoder_presentation_time"},
        detected_scenes=None,
    )
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )
    loaded_sampling, loaded_features = load_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
    )
    assert loaded_sampling.samples.timestamps == [0.0, 0.5, 1.0, 1.5]
    assert loaded_features.frame_metrics is None
    assert loaded_features.detected_scenes is None
    assert loaded_features.frame_sizes == []
    assert np.array_equal(loaded_features.clip_embeddings, features.clip_embeddings)


def test_sampling_checkpoint_invalidates_on_video_changes(tmp_path):
    video = _make_video(tmp_path / "recording.mp4")
    cfg = KeyframeExtractionConfig(sample_interval=0.25)
    sampling, features = _make_pass1_outputs(video, cfg)
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )

    # 1. Different path pointing to a copy with identical bytes invalidates.
    copied = tmp_path / "recording_copy.mp4"
    copied.write_bytes(video.read_bytes())
    assert not has_matching_sampling_checkpoint(checkpoint, video_path=copied, config=cfg)
    with pytest.raises(SamplingCheckpointMismatch, match="video path"):
        load_sampling_checkpoint(checkpoint, video_path=copied, config=cfg)

    # 2. Same path, changed mtime_ns invalidates.
    orig_stat = video.stat()
    os.utime(video, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns + 5_000_000))
    assert not has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
    with pytest.raises(SamplingCheckpointMismatch, match="modification time"):
        load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)

    # Restore mtime_ns and verify content change with identical size and mtime_ns invalidates.
    raw = bytearray(video.read_bytes())
    raw[0] ^= 0xFF
    video.write_bytes(bytes(raw))
    os.utime(video, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    assert not has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
    with pytest.raises(SamplingCheckpointMismatch, match="content fingerprint"):
        load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)

    # 3. Changed size invalidates.
    video.write_bytes(bytes(raw) + b"extra-bytes")
    os.utime(video, ns=(orig_stat.st_atime_ns, orig_stat.st_mtime_ns))
    with pytest.raises(SamplingCheckpointMismatch, match="file size"):
        load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)


def test_sampling_checkpoint_invalidates_on_pass1_settings_only(tmp_path):
    video = _make_video(tmp_path / "recording.mp4")
    base_cfg = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=4,
        ocr_device="cpu",
        video_timing=_sample_video_timing(2.0),
        scene_detect_max_fps=15.0,
        scene_threshold=27.0,
    )
    sampling, features = _make_pass1_outputs(video, base_cfg)
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=base_cfg,
        sampling=sampling,
        features=features,
    )

    # Changing Pass 2 settings (ocr_device, pass1_clusters, max_output_frames) still matches.
    pass2_changed = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=10,
        ocr_device="gpu:0",
        max_output_frames=8,
        verbose_trace=True,
        video_timing=_sample_video_timing(2.0),
        scene_detect_max_fps=15.0,
        scene_threshold=27.0,
    )
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=pass2_changed)
    loaded_sampling, _loaded_features = load_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=pass2_changed,
    )
    assert loaded_sampling.samples.sample_count == sampling.samples.sample_count

    # Changing any Pass 1 setting invalidates.
    variants = [
        (
            "sample_interval",
            KeyframeExtractionConfig(
                sample_interval=0.5,
                video_timing=_sample_video_timing(2.0),
                scene_detect_max_fps=15.0,
                scene_threshold=27.0,
            ),
        ),
        (
            "scene_threshold",
            KeyframeExtractionConfig(
                sample_interval=0.25,
                video_timing=_sample_video_timing(2.0),
                scene_detect_max_fps=15.0,
                scene_threshold=32.0,
            ),
        ),
        (
            "scene_detect_max_fps",
            KeyframeExtractionConfig(
                sample_interval=0.25,
                video_timing=_sample_video_timing(2.0),
                scene_detect_max_fps=10.0,
                scene_threshold=27.0,
            ),
        ),
        (
            "video_timing",
            KeyframeExtractionConfig(
                sample_interval=0.25,
                video_timing=_sample_video_timing(3.0),
                scene_detect_max_fps=15.0,
                scene_threshold=27.0,
            ),
        ),
        (
            "video_timing",
            KeyframeExtractionConfig(
                sample_interval=0.25,
                video_timing=None,
                scene_detect_max_fps=15.0,
                scene_threshold=27.0,
            ),
        ),
    ]
    for expected_reason, cfg in variants:
        assert not has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
        with pytest.raises(SamplingCheckpointMismatch, match=expected_reason):
            load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)


def test_corrupt_and_schema_invalid_checkpoints_are_safely_ignored(tmp_path, capsys):
    video = _make_video(tmp_path / "recording.mp4")
    cfg = KeyframeExtractionConfig(sample_interval=0.25)
    sampling, features = _make_pass1_outputs(video, cfg)
    checkpoint = sampling_checkpoint_path(tmp_path / "out")

    # 1. Truncated archive.
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )
    raw = checkpoint.read_bytes()
    checkpoint.write_bytes(raw[: len(raw) // 2])
    assert not has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
    assert try_load_sampling_checkpoint(checkpoint, video_path=video, config=cfg) is None
    assert "Warning: ignoring corrupt or unreadable sampling checkpoint" in capsys.readouterr().err

    # 2. Unsupported schema version.
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )
    bad_schema_path = tmp_path / "out" / "bad_schema.npz"
    with zipfile.ZipFile(checkpoint, "r") as src, zipfile.ZipFile(bad_schema_path, "w") as dst:
        for info in src.infolist():
            data = src.read(info.filename)
            if info.filename == "metadata.json":
                payload = json.loads(data.decode("utf-8"))
                payload["schema_version"] = SAMPLING_CHECKPOINT_SCHEMA_VERSION + 99
                data = json.dumps(payload).encode("utf-8")
            dst.writestr(info.filename, data)
    with pytest.raises(SamplingCheckpointError, match="schema_version"):
        load_sampling_checkpoint(bad_schema_path, video_path=video, config=cfg)

    # 3. Corrupted numpy member inside a structurally valid zip.
    bad_npy_path = tmp_path / "out" / "bad_npy.npz"
    with zipfile.ZipFile(checkpoint, "r") as src, zipfile.ZipFile(bad_npy_path, "w") as dst:
        for info in src.infolist():
            data = b"not a valid npy payload" if info.filename == "clip_embeddings.npy" else src.read(info.filename)
            dst.writestr(info.filename, data)
    with pytest.raises(SamplingCheckpointError, match="clip_embeddings.npy"):
        load_sampling_checkpoint(bad_npy_path, video_path=video, config=cfg)


def _install_deterministic_frame_stubs(
    monkeypatch,
    *,
    fail_ocr_on_first_call: bool = False,
):
    import keyframe.frames as frames_mod

    state = {"ocr_calls": 0, "clip_calls": 0}

    class _StubPreloader:
        ocr_device = "cpu"
        paddle_runtime = None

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

    class _StubCLIPEncoder:
        def __init__(self, **_kwargs):
            pass

        def embed_images(self, batch, batch_size=32):
            del batch_size
            state["clip_calls"] += 1
            return _deterministic_clip_embed(batch)

        def cleanup(self):
            pass

    def fake_ocr_candidates(candidates, frames, preloaded_engine=None):
        del frames, preloaded_engine
        state["ocr_calls"] += 1
        if fail_ocr_on_first_call and state["ocr_calls"] == 1:
            raise RuntimeError("simulated PaddleOCR failure after Pass 1")
        texts = [f"Slide {cand.sample_idx} title content" for cand in candidates]
        updated = tuple(
            cand.with_evidence(ocr_text=text)
            for cand, text in zip(candidates, texts)
        )
        return texts, updated

    def fake_caption_candidates(candidates, frames, device="cpu", preloaded=None):
        del frames, device, preloaded
        captions = [f"A presentation slide {cand.sample_idx}" for cand in candidates]
        updated = tuple(
            cand.with_evidence(caption=caption)
            for cand, caption in zip(candidates, captions)
        )
        return captions, updated

    monkeypatch.setattr(frames_mod, "CLIPEncoder", _StubCLIPEncoder)
    monkeypatch.setattr(frames_mod, "ocr_candidates", fake_ocr_candidates)
    monkeypatch.setattr(frames_mod, "caption_candidates", fake_caption_candidates)
    return _StubPreloader, state


def test_extract_keyframes_staged_failure_preserves_checkpoint_and_skips_pass1_on_retry(
    tmp_path,
    monkeypatch,
    capsys,
):
    video = _make_video(tmp_path / "lecture.mp4", frames=24, fps=8.0)
    durable_out = tmp_path / "lecture_extracted"
    cfg = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=3,
        device="cpu",
        ocr_device="cpu",
        video_timing=_sample_video_timing(3.0),
    )

    preloader_cls, state = _install_deterministic_frame_stubs(
        monkeypatch,
        fail_ocr_on_first_call=True,
    )
    pass1_runs = 0
    real_streaming_run = StreamingAnalysisStage.run

    def counted_streaming_run(self, video_path, ctx):
        nonlocal pass1_runs
        pass1_runs += 1
        return real_streaming_run(self, video_path, ctx)

    monkeypatch.setattr(StreamingAnalysisStage, "run", counted_streaming_run)

    # First staged run fails during OCR after Pass 1 completes.
    with pytest.raises(RuntimeError, match="simulated PaddleOCR failure"):
        with FrameGenerationSession(durable_out, run_id="attempt1") as session:
            assert session.staging is not None
            extract_keyframes(
                video,
                session.staging.frames,
                cfg,
                report_output_dir=durable_out / "frames",
                preloader=preloader_cls(),
            )

    checkpoint = sampling_checkpoint_path(durable_out)
    assert pass1_runs == 1
    assert state["clip_calls"] >= 1
    assert checkpoint.is_file()
    assert not (durable_out / "keyframe-run-attempt1").exists()
    assert not (durable_out / "frames").exists()

    # Second staged run (retry) loads from durable checkpoint and skips Pass 1.
    capsys.readouterr()
    with FrameGenerationSession(durable_out, run_id="attempt2") as session:
        assert session.staging is not None
        staged_result = extract_keyframes(
            video,
            session.staging.frames,
            cfg,
            report_output_dir=durable_out / "frames",
            preloader=preloader_cls(),
        )
        promoted = StagedFrameGeneration.from_extraction(session, staged_result).promote()

    retry_stdout = capsys.readouterr().out
    assert "Resuming Pass 1 from sampling checkpoint" in retry_stdout
    assert pass1_runs == 1
    assert promoted.final_frame_count >= 1
    assert (durable_out / "frames" / "manifest.json").is_file()
    assert (durable_out / "frames" / "captions.json").is_file()
    assert checkpoint.is_file()

    # Compare resumed output against a completely fresh extraction without a checkpoint.
    fresh_out = tmp_path / "fresh_extracted"
    fresh_preloader_cls, _fresh_state = _install_deterministic_frame_stubs(
        monkeypatch,
        fail_ocr_on_first_call=False,
    )
    with FrameGenerationSession(fresh_out, run_id="fresh") as session:
        assert session.staging is not None
        fresh_staged = extract_keyframes(
            video,
            session.staging.frames,
            cfg,
            report_output_dir=fresh_out / "frames",
            preloader=fresh_preloader_cls(),
        )
        fresh_promoted = StagedFrameGeneration.from_extraction(session, fresh_staged).promote()

    resumed_manifest = json.loads((durable_out / "frames" / "manifest.json").read_text(encoding="utf-8"))
    fresh_manifest = json.loads((fresh_out / "frames" / "manifest.json").read_text(encoding="utf-8"))
    assert [row["filename"] for row in resumed_manifest["frames"]] == [
        row["filename"] for row in fresh_manifest["frames"]
    ]
    assert [row["timestamp"] for row in resumed_manifest["frames"]] == [
        row["timestamp"] for row in fresh_manifest["frames"]
    ]
    assert resumed_manifest["metadata"]["sampling_timing"] == fresh_manifest["metadata"]["sampling_timing"]
    assert promoted.sampled_frame_count == fresh_promoted.sampled_frame_count


def test_extract_keyframes_corrupt_checkpoint_is_recomputed_and_separate_durable_dir(
    tmp_path,
    monkeypatch,
    capsys,
):
    video = _make_video(tmp_path / "demo.mp4", frames=16, fps=8.0)
    durable_dir = tmp_path / "durable_out"
    stage_dir = tmp_path / "ephemeral_stage"
    cfg = KeyframeExtractionConfig(sample_interval=0.25, pass1_clusters=2, device="cpu")

    # Seed a corrupt checkpoint in the durable directory.
    checkpoint = sampling_checkpoint_path(durable_dir)
    durable_dir.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"corrupt truncated data")

    preloader_cls, _state = _install_deterministic_frame_stubs(monkeypatch)
    pass1_runs = 0
    real_streaming_run = StreamingAnalysisStage.run

    def counted_streaming_run(self, video_path, ctx):
        nonlocal pass1_runs
        pass1_runs += 1
        return real_streaming_run(self, video_path, ctx)

    monkeypatch.setattr(StreamingAnalysisStage, "run", counted_streaming_run)

    result = extract_keyframes(
        video,
        stage_dir,
        cfg,
        report_output_dir=durable_dir,
        preloader=preloader_cls(),
    )
    captured = capsys.readouterr()
    assert "Warning: ignoring corrupt or unreadable sampling checkpoint" in captured.err
    assert pass1_runs == 1
    assert result.final_frame_count >= 1
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)

    # Second run against a brand-new stage_dir reuses the repaired checkpoint in durable_dir.
    stage_dir_2 = tmp_path / "ephemeral_stage_2"
    result_2 = extract_keyframes(
        video,
        stage_dir_2,
        cfg,
        report_output_dir=durable_dir,
        preloader=preloader_cls(),
    )
    assert pass1_runs == 1
    assert result_2.sampled_frame_count == result.sampled_frame_count


def test_cli_full_pipeline_skips_redundant_cpu_decode_when_checkpoint_exists(
    tmp_path,
    monkeypatch,
):
    from keyframe import cli
    import keyframe.full_pipeline as full_pipeline_mod

    video = _make_video(tmp_path / "meeting.mp4", frames=16, fps=8.0)
    out_dir = tmp_path / "out"
    args = SimpleNamespace(
        sample_interval=0.25,
        pass1_clusters=4,
        similarity_threshold=0.85,
        stage_concurrency="auto",
        _ocr_device="cpu",
    )
    cfg = cli._frame_config(args, device="cpu")
    sampling, features = _make_pass1_outputs(video, cfg)
    write_sampling_checkpoint(
        sampling_checkpoint_path(out_dir),
        video_path=video,
        config=cfg,
        sampling=sampling,
        features=features,
    )

    seen_kwargs = {}

    def fake_run_supervised(video_path, output_dir, preflight, **kwargs):
        del video_path, output_dir, preflight
        seen_kwargs.update(kwargs)
        return SimpleNamespace(frames=SimpleNamespace(final_frame_count=1))

    monkeypatch.setattr(full_pipeline_mod, "resolve_frame_device", lambda _pf: "cpu")
    monkeypatch.setattr(full_pipeline_mod, "run_supervised_full_pipeline", fake_run_supervised)

    cli._run_full_pipeline(
        video,
        out_dir,
        args,
        SimpleNamespace(config=SimpleNamespace(stage_concurrency="auto")),
        SimpleNamespace(staging=None),
    )
    assert seen_kwargs["frame_decode_runner"] is None

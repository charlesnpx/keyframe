from __future__ import annotations

from dataclasses import replace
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
from keyframe.pipeline.contracts import FeatureOutput, SampleTable
from keyframe.pipeline.orchestrator import DecodePhase, extract_keyframes
from keyframe.pipeline.sampling_checkpoint import (
    SAMPLING_CHECKPOINT_SCHEMA_VERSION,
    SamplingCheckpointError,
    SamplingCheckpointMismatch,
    has_matching_sampling_checkpoint,
    load_sampling_checkpoint,
    write_sampling_checkpoint,
)
from keyframe.pipeline.screens import Crop, Screen
from keyframe.pipeline.streaming import decode_video, embed_clip_crops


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


def _make_synthetic_pass1_outputs() -> tuple[SampleTable, FeatureOutput]:
    samples = SampleTable([0.0, 0.5, 1.0, 1.5], [0, 4, 8, 12], [(64, 48)] * 4, [11, 12, 13, 14], 0.0)
    crops = (
        Crop((10, 8, 20, 16), b"before", b"after!!", (2, 4)),
        Crop((30, 8, 40, 16), b"old", b"new", (22, 4)),
    )
    screens = [Screen(0, 1, 0.0, 1.0, 1), Screen(2, 3, 1.0, 2.0, 3, 0, crops)]
    features = FeatureOutput(
        screens, [(1, 1)], np.eye(4, dtype=np.float32), {"source": "decoder_presentation_time"},
    )
    return samples, features


def _make_pass1_outputs(
    video: Path, cfg: KeyframeExtractionConfig,
) -> tuple[SampleTable, FeatureOutput]:
    decoded = decode_video(video, cfg.sample_interval, video_timing=cfg.video_timing)
    embeddings = embed_clip_crops(decoded, embed_images=_deterministic_clip_embed)
    return (
        decoded.samples,
        FeatureOutput(decoded.screens, decoded.brief, embeddings, decoded.sampling_timing),
    )


def _rewrite_zip_member(src_path: Path, dst_path: Path, member: str, replacement: bytes) -> Path:
    with zipfile.ZipFile(src_path, "r") as src, zipfile.ZipFile(dst_path, "w") as dst:
        for info in src.infolist():
            data = replacement if info.filename == member else src.read(info.filename)
            dst.writestr(info.filename, data)
    return dst_path


def test_sampling_checkpoint_atomic_write_and_exact_roundtrip(tmp_path):
    video = _make_video(tmp_path / "recording.mp4")
    cfg = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=3,
        video_timing=_sample_video_timing(),
    )
    samples, features = _make_pass1_outputs(video, cfg)
    features.screens += _make_synthetic_pass1_outputs()[1].screens

    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    written = write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        samples=samples,
        features=features,
    )
    assert written == checkpoint
    assert checkpoint.is_file()
    assert list(checkpoint.parent.glob(f"{checkpoint.name}.tmp-*")) == []
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)

    loaded_samples, loaded_features = load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
    assert loaded_samples == samples
    assert loaded_features.screens == features.screens
    assert loaded_features.brief == features.brief
    assert loaded_features.sampling_timing == features.sampling_timing
    assert loaded_features.clip_embeddings.dtype == features.clip_embeddings.dtype
    assert np.array_equal(loaded_features.clip_embeddings, features.clip_embeddings)


def test_sampling_checkpoint_invalidates_on_video_changes(tmp_path):
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"0123456789abcdef" * 16)
    cfg = KeyframeExtractionConfig(sample_interval=0.25)
    samples, features = _make_synthetic_pass1_outputs()
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        samples=samples,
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
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"fake-video-bytes-settings")
    base_cfg = KeyframeExtractionConfig(
        sample_interval=0.25,
        pass1_clusters=4,
        ocr_device="cpu",
        video_timing=_sample_video_timing(2.0),
    )
    samples, features = _make_synthetic_pass1_outputs()
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=base_cfg,
        samples=samples,
        features=features,
    )

    # Changing Pass 2 settings (ocr_device, pass1_clusters, max_images) still matches.
    pass2_changed = replace(
        base_cfg,
        pass1_clusters=10,
        ocr_device="gpu:0",
        max_images=8,
        verbose_trace=True,
    )
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=pass2_changed)
    loaded_samples, loaded_features = load_sampling_checkpoint(
        checkpoint, video_path=video, config=pass2_changed,
    )
    assert loaded_samples == samples
    assert loaded_features.screens == features.screens

    # Changing any Pass 1 setting invalidates.
    variants = [
        ("sample_interval", replace(base_cfg, sample_interval=0.5)),
        ("video_timing", replace(base_cfg, video_timing=_sample_video_timing(3.0))),
        ("video_timing", replace(base_cfg, video_timing=None)),
    ]
    for expected_reason, cfg in variants:
        assert not has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
        with pytest.raises(SamplingCheckpointMismatch, match=expected_reason):
            load_sampling_checkpoint(checkpoint, video_path=video, config=cfg)


def test_corrupt_and_schema_invalid_checkpoints_are_safely_ignored(tmp_path):
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"fake-video-bytes-corrupt")
    cfg = KeyframeExtractionConfig(sample_interval=0.25)
    samples, features = _make_synthetic_pass1_outputs()
    checkpoint = sampling_checkpoint_path(tmp_path / "out")
    write_sampling_checkpoint(
        checkpoint,
        video_path=video,
        config=cfg,
        samples=samples,
        features=features,
    )

    # 1. Unsupported schema version.
    with zipfile.ZipFile(checkpoint, "r") as src:
        payload = json.loads(src.read("metadata.json").decode("utf-8"))
    payload["schema_version"] = SAMPLING_CHECKPOINT_SCHEMA_VERSION + 99
    bad_schema_path = _rewrite_zip_member(
        checkpoint,
        tmp_path / "out" / "bad_schema.npz",
        "metadata.json",
        json.dumps(payload).encode("utf-8"),
    )
    with pytest.raises(SamplingCheckpointError, match="schema_version"):
        load_sampling_checkpoint(bad_schema_path, video_path=video, config=cfg)

    # 2. Corrupted numpy member inside a structurally valid zip.
    bad_npy_path = _rewrite_zip_member(
        checkpoint,
        tmp_path / "out" / "bad_npy.npz",
        "clip_embeddings.npy",
        b"not a valid npy payload",
    )
    with pytest.raises(SamplingCheckpointError, match="clip_embeddings.npy"):
        load_sampling_checkpoint(bad_npy_path, video_path=video, config=cfg)

    # 3. Crop images that are shorter than their index says.
    bad_crops_path = _rewrite_zip_member(checkpoint, tmp_path / "out" / "bad_crops.npz", "crops.bin", b"short")
    with pytest.raises(SamplingCheckpointError, match="crop data"):
        load_sampling_checkpoint(bad_crops_path, video_path=video, config=cfg)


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

    def fake_ocr_candidates(candidates, frames, engine):
        del frames, engine
        state["ocr_calls"] += 1
        if fail_ocr_on_first_call and state["ocr_calls"] == 1:
            raise RuntimeError("simulated PaddleOCR failure after Pass 1")
        return (
            tuple(replace(item, ocr_lines=(f"Slide {item.sample_idx} title content",)) for item in candidates),
            {item.sample_idx: (0.99,) for item in candidates},
        )

    monkeypatch.setattr(frames_mod, "read_text", lambda _image, _engine: [])
    monkeypatch.setattr(frames_mod, "CLIPEncoder", _StubCLIPEncoder)
    monkeypatch.setattr(frames_mod, "ocr_candidates", fake_ocr_candidates)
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

    # Seed a corrupt checkpoint to verify it is safely ignored and overwritten on Pass 1.
    checkpoint = sampling_checkpoint_path(durable_out)
    durable_out.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"corrupt truncated data")

    preloader_cls, state = _install_deterministic_frame_stubs(
        monkeypatch,
        fail_ocr_on_first_call=True,
    )
    pass1_runs = 0
    real_decode_run = DecodePhase.run

    def counted_decode_run(self, video_path, ctx):
        nonlocal pass1_runs
        pass1_runs += 1
        return real_decode_run(self, video_path, ctx)

    monkeypatch.setattr(DecodePhase, "run", counted_decode_run)

    # First staged run ignores corrupt checkpoint, runs Pass 1, writes durable checkpoint, then fails in OCR.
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

    assert "Warning: ignoring corrupt or unreadable sampling checkpoint" in capsys.readouterr().err
    assert pass1_runs == 1
    assert state["clip_calls"] >= 1
    assert checkpoint.is_file()
    assert has_matching_sampling_checkpoint(checkpoint, video_path=video, config=cfg)
    assert not (durable_out / "keyframe-run-attempt1").exists()
    assert not (durable_out / "frames").exists()

    # Second staged run (retry) loads from durable checkpoint and skips Pass 1.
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
    assert (durable_out / "frames" / "diagnostics/manifest.json").is_file()
    assert (durable_out / "timeline.txt").is_file()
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

    resumed_manifest = json.loads((durable_out / "frames" / "diagnostics/manifest.json").read_text(encoding="utf-8"))
    fresh_manifest = json.loads((fresh_out / "frames" / "diagnostics/manifest.json").read_text(encoding="utf-8"))
    assert [row["filename"] for row in resumed_manifest["frames"]] == [
        row["filename"] for row in fresh_manifest["frames"]
    ]
    assert [row["timestamp"] for row in resumed_manifest["frames"]] == [
        row["timestamp"] for row in fresh_manifest["frames"]
    ]
    assert resumed_manifest["metadata"]["sampling_timing"] == fresh_manifest["metadata"]["sampling_timing"]
    assert promoted.sampled_frame_count == fresh_promoted.sampled_frame_count


def test_cli_full_pipeline_skips_redundant_cpu_decode_when_checkpoint_exists(
    tmp_path,
    monkeypatch,
):
    from keyframe import cli
    import keyframe.full_pipeline as full_pipeline_mod

    video = tmp_path / "meeting.mp4"
    video.write_bytes(b"fake-video-bytes-cli")
    out_dir = tmp_path / "out"
    args = SimpleNamespace(
        sample_interval=0.25,
        pass1_clusters=4,
        stage_concurrency="auto",
    )
    cfg = cli._frame_config(args, device="cpu")
    samples, features = _make_synthetic_pass1_outputs()
    write_sampling_checkpoint(
        sampling_checkpoint_path(out_dir),
        video_path=video,
        config=cfg,
        samples=samples,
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

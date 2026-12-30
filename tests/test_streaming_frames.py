from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np
from PIL import Image
import pytest

from keyframe.media_preflight import probe_media
from keyframe.pipeline.config import KeyframeExtractionConfig
from keyframe.pipeline.sampling import DecoderTimestampNormalizer, TargetTimeSampler
from keyframe.pipeline.streaming import (
    CandidateFrameCache,
    ClusteringWorkerError,
    FrameCacheError,
    _prepare_clip_crop,
    _receive_worker_result,
    average_linkage_labels,
    cache_candidate_frames,
    decode_video,
    frame_checksum,
)


def _video(path: Path, *, frames: int = 5) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (24, 16))
    assert writer.isOpened()
    try:
        for index in range(frames):
            writer.write(np.full((16, 24, 3), index * 30, dtype=np.uint8))
    finally:
        writer.release()
    return path


def test_candidate_cache_keeps_only_candidates_at_their_source_frames(tmp_path):
    video = _video(tmp_path / "recording.mp4")
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    provider = cache_candidate_frames(video, {1: 3, 7: 4}, cache=cache)
    with provider[1] as image:
        assert image.size == (24, 16)
        assert np.asarray(image).mean() == pytest.approx(90, abs=4)
    with pytest.raises(KeyError):
        provider[0]
    cache_path = cache.path
    cache.cleanup()
    assert not cache_path.exists()


def test_candidate_cache_rejects_images_above_the_byte_limit_and_cleans_up(tmp_path):
    video = _video(tmp_path / "recording.mp4")
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1)
    with pytest.raises(FrameCacheError, match="max_frame_cache_mb"):
        cache_candidate_frames(video, {0: 0}, cache=cache)
    assert not cache.path.exists()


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
        decoded = decode_video(video_path, interval)
        try:
            assert decoded.sampling_timing["decode_mode"] == "cv2_grab", label
            assert decoded.timestamps == pytest.approx(ref_timestamps), label
            assert decoded.frame_indices == ref_indices, label
            crops = [np.asarray(image) for batch in decoded.crop_buffer.iter_batches() for image in batch]
            assert len(crops) == len(ref_pixels), label
            for index, (crop, pixels) in enumerate(zip(crops, ref_pixels)):
                expected = _prepare_clip_crop(cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
                assert np.array_equal(crop, expected), f"{label} sample {index} pixels differ"
        finally:
            decoded.cleanup()


def test_candidate_cache_integrity_rejects_changed_pixels(tmp_path):
    video = _video(tmp_path / "recording.mp4")
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024 * 1024)
    try:
        provider = cache_candidate_frames(video, {1: 1}, cache=cache)
        path = cache.path / "00000001.png"
        pixels = cv2.imread(str(path))
        pixels[3, 5, 0] ^= 1
        assert cv2.imwrite(str(path), pixels)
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
    monkeypatch.setattr(frames_mod, "read_text", lambda _image, _engine: [])

    out_dir = tmp_path / "out"
    result = extract_keyframes(
        video,
        out_dir,
        KeyframeExtractionConfig(sample_interval=0.2, pass1_clusters=2, device="cpu"),
    )

    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    timings = manifest["metadata"]["stage_timings_seconds"]
    expected_phases = [
        "decode",
        "clip_embed",
        "change_ocr",
        "proposal",
        "candidate_cache",
        "ocr",
        "selection",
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


def test_clip_crops_spill_to_disk_with_the_same_embeddings_and_clean_up(tmp_path, monkeypatch):
    import keyframe.frames as frames_mod
    import keyframe.pipeline.streaming as streaming_mod
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.orchestrator import ClipEmbedPhase, DecodePhase
    from keyframe.pipeline.trace import NoOpTraceSink

    video = _make_cfr_video(tmp_path / "parity.mp4", frames=20, fps=10.0)
    batch_sizes = []

    class _FakePreloader:
        def get_clip(self):
            return None

        def release_clip(self):
            pass

    class _MeanCLIP:
        def __init__(self, **_kwargs):
            pass

        def embed_images(self, batch, batch_size=32):
            batch_sizes.append(len(batch))
            return np.array([np.asarray(image).mean((0, 1)) for image in batch], dtype=np.float32)

        def cleanup(self):
            pass

    monkeypatch.setattr(frames_mod, "CLIPEncoder", _MeanCLIP)
    spill_dir = tmp_path / "spill"
    results = []
    for limit in (512.0, 0.3):
        ctx = make_context(KeyframeExtractionConfig(sample_interval=0.2, device="cpu"), NoOpTraceSink())
        ctx.metadata["stage_timings_seconds"] = {}
        decoded = DecodePhase(max_clip_crop_buffer_mb=limit, spill_dir=spill_dir).run(video, ctx)
        spill_path = decoded.crop_buffer.spill_path
        assert decoded.crop_buffer.spilled is (limit < 1)
        results.append(ClipEmbedPhase(_FakePreloader(), "cpu", batch_size=4).run(decoded, ctx))
    assert spill_path.parent == spill_dir
    assert not spill_path.exists()
    assert max(batch_sizes) <= 4
    (samples, features), (spilled_samples, spilled_features) = results
    assert spilled_samples == samples
    assert spilled_features.screens == features.screens
    assert np.array_equal(spilled_features.clip_embeddings, features.clip_embeddings)

    checks = iter(range(100))
    with pytest.raises(streaming_mod.FrameDecodeCancelled):
        decode_video(
            video, 0.2, max_clip_crop_buffer_mb=0.1, spill_dir=spill_dir,
            cancel_check=lambda: next(checks) > 6,
        )
    monkeypatch.setattr(
        streaming_mod.ScreenTracker, "finish",
        lambda *_args: (_ for _ in ()).throw(RuntimeError("tracker failed")),
    )
    with pytest.raises(RuntimeError, match="tracker failed"):
        decode_video(video, 0.2, max_clip_crop_buffer_mb=0.1, spill_dir=spill_dir)
    assert list(spill_dir.iterdir()) == []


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


def test_model_preloader_lazy_resolution_dangling_symlink_reprovision(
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

    # Lazy PaddleVenvManager resolution when paddle_runtime=None + single dangling-symlink reprovision.
    preloader = frames_mod.ModelPreloader(device="cuda:0", need_ocr=True)
    try:
        assert preloader.verify_ocr_ready() is True
        assert ensure_calls == [("ensure", False), ("ensure", True)]
        assert preloader.ocr_device == "gpu:0"
        assert preloader.paddle_runtime == repaired_sel
        assert preloader.needs_ocr_verification is False
    finally:
        preloader.shutdown()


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
    from keyframe.pipeline.contracts import Candidate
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

    cand = Candidate(0, 0, 0.0, "screen", ())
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
        (texts_b,), _ = frames_mod.ocr_candidates((cand,), {0: img}, engine_b)
        assert texts_b.ocr_lines == ("cpu:cpu:16x16",)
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
        (texts_c,), _ = frames_mod.ocr_candidates((cand,), {0: img}, engine_c)
        assert texts_c.ocr_lines == ("repaired_gpu:gpu:0:16x16",)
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
    from keyframe.pipeline.contracts import Candidate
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
    cand = Candidate(0, 0, 0.0, "screen", ())
    img = Image.new("RGB", (16, 16), (255, 255, 255))
    try:
        engine_warm = preloader_warm.get_ocr_engine()
        (first_texts,), _ = frames_mod.ocr_candidates((cand,), {0: img}, engine_warm)
        assert first_texts.ocr_lines == ("gpu:gpu:0:16x16",)
        assert engine_warm._prediction_count == 1

        engine_warm.close()
        gpu_link.unlink()
        gpu_link.symlink_to(tmp_path / "deleted-gpu-python")

        (second_texts,), _ = frames_mod.ocr_candidates((cand,), {0: img}, engine_warm)
        assert second_texts.ocr_lines == ("cpu:cpu:16x16",)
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


@pytest.mark.parametrize("scheduled", [False, True])
def test_ocr_work_always_releases_the_engine(scheduled):
    from keyframe.pipeline.orchestrator import _run_ocr

    events = []

    class _Preloader:
        ocr_device = "gpu:0"

        def get_ocr_engine(self):
            events.append("get")
            return "engine"

        def release_ocr_engine(self):
            events.append("release")

    class _Scheduler:
        def run_phase(self, demand, work, *, cleanup_on_oom=None):
            del cleanup_on_oom
            events.append(demand.stage)
            return work(type("Lease", (), {"coscheduled_at_launch": False})())

    def fail(engine):
        assert engine == "engine"
        raise RuntimeError("ocr failed")

    with pytest.raises(RuntimeError, match="ocr failed"):
        _run_ocr(fail, _Preloader(), "cpu", _Scheduler() if scheduled else None)
    assert events == (["frames.ocr"] if scheduled else []) + ["get", "release"]


def test_extract_keyframes_verifies_ocr_before_sampling_and_aborts_on_failure(
    tmp_path,
    monkeypatch,
):
    import keyframe.frames as frames_mod
    from keyframe.pipeline import orchestrator

    video = tmp_path / "preflight_order.mp4"

    # 1. OCR failure aborts immediately before DecodePhase starts.
    sampling_started = False

    def fail_if_sampling_runs(*_args, **_kwargs):
        nonlocal sampling_started
        sampling_started = True
        raise AssertionError("DecodePhase must not run when OCR preflight fails")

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

    monkeypatch.setattr(orchestrator.DecodePhase, "run", fail_if_sampling_runs)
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
        events.append(("decode",))
        raise _StopAtSampling()

    monkeypatch.setattr(orchestrator.DecodePhase, "run", stop_at_sampling)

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
        ("scheduler", "frames.ocr", "gpu:0"),
        ("verify_ocr_ready", False),
        ("decode",),
    ]


def test_ram_cache_guard_uses_deepest_mount(monkeypatch):
    from keyframe.pipeline.streaming import _linux_tmpfs_memory_available

    files = {
        "/proc/mounts": "tmpfs / tmpfs rw 0 0\n"
                        "tmpfs /disk/ram tmpfs rw 0 0\n"
                        "/dev/test /disk ext4 rw 0 0\n",
        "/proc/meminfo": "MemAvailable:    500 kB\n",
    }
    monkeypatch.setattr(Path, "exists", lambda self: str(self) in files)
    monkeypatch.setattr(Path, "resolve", lambda self: self)
    monkeypatch.setattr(Path, "read_text", lambda self, **kw: files[str(self)])
    assert _linux_tmpfs_memory_available(Path("/disk/cache")) is None
    assert _linux_tmpfs_memory_available(Path("/disk/ram/cache")) == 500 * 1024
    assert _linux_tmpfs_memory_available(Path("/disk2/cache")) == 500 * 1024


def _generated_clip(path: Path, *filters: str) -> Path:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe required")
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=320x180:r=30:duration=20",
        "-vf", ",".join(filters) or "null", "-fps_mode", "passthrough",
        "-vcodec", "libx264", "-g", "30", "-y", str(path),
    ], text=True, capture_output=True)
    if "Unknown encoder" in result.stderr:
        pytest.skip("libx264 required")
    assert result.returncode == 0, result.stderr
    return path


@pytest.mark.parametrize("filters", [
    (), ("select='gt(t,10)+not(mod(n,6))'",), ("select='gt(t,10)+not(mod(n,6))'", "setpts=PTS+3/TB"),
], ids=["constant_rate", "variable_rate", "late_stream_start"])
def test_cached_pixels_and_look_agree_with_a_decode_in_sequence(tmp_path, filters):
    from keyframe.look import look

    video = _generated_clip(tmp_path / "generated.mp4", *filters)
    decoded = decode_video(video, 0.5, video_timing=probe_media(video).selected_video_timing)
    samples = decoded.samples
    decoded.cleanup()
    assert samples.sample_count == 40
    in_sequence = {}
    cap = cv2.VideoCapture(str(video))
    for index in range(max(samples.frame_indices) + 1):
        ok, frame = cap.read()
        assert ok
        if index in samples.frame_indices:
            in_sequence[samples.frame_indices.index(index)] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024**3)
    try:
        provider = cache_candidate_frames(video, dict(enumerate(samples.frame_indices)), cache=cache, samples=samples)
        for sample, expected in in_sequence.items():
            with provider[sample] as stored:
                assert np.array_equal(np.asarray(stored), expected), samples.timestamps[sample]
    finally:
        cache.cleanup()
    for sample in (0, 7, 25, 33):
        [found] = look(video, start=samples.timestamps[sample], end=None, limit=1, output=tmp_path)["frames"]
        assert found["seconds"] == pytest.approx(samples.timestamps[sample], abs=1e-3)
        with Image.open(found["path"]) as image:
            difference = np.abs(np.asarray(image).astype(int) - in_sequence[sample])
        assert difference.mean() < 3, samples.timestamps[sample]


def test_frame_cache_reports_pixels_that_differ_from_the_first_decode(tmp_path):
    video = _generated_clip(tmp_path / "generated.mp4")
    decoded = decode_video(video, 0.5, video_timing=probe_media(video).selected_video_timing)
    decoded.cleanup()
    decoded.checksums[3] ^= 1
    cache = CandidateFrameCache(cache_root=tmp_path, max_bytes=1024**3)
    with pytest.raises(FrameCacheError, match="first decode"):
        cache_candidate_frames(video, {3: decoded.frame_indices[3]}, cache=cache, samples=decoded.samples)


def test_checksum_covers_a_thin_mark_at_any_row():
    plain = np.full((360, 640, 3), 255, np.uint8)
    marked = plain.copy()
    marked[99:103, 105:118] = 0
    assert frame_checksum(plain) != frame_checksum(marked)

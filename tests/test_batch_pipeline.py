from __future__ import annotations

import io
import json
import os
from pathlib import Path
import signal
import threading
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from keyframe import batch, cli, frame_preflight, frames as frames_mod, media_preflight
from keyframe.output_session import OutputDirectoryLock, RUN_DIRECTORY_PREFIX
from keyframe.pipeline.config import KeyframeExtractionResult
from keyframe.pipeline.contracts import CandidateRecord
from keyframe.stage_scheduler import GIB, GpuDeviceResources


def _make_media_file(directory: Path, name: str) -> Path:
    path = directory / name
    path.write_bytes(b"synthetic-video-payload")
    return path


def _video_only_probe() -> media_preflight.MediaProbeResult:
    return media_preflight.MediaProbeResult(
        streams=(
            media_preflight.MediaStream(
                codec_type="video",
                codec_name="h264",
                width=640,
                height=360,
            ),
        )
    )


def _write_staged_frame_result(output_dir: Path, label: str) -> KeyframeExtractionResult:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = CandidateRecord(
        sample_idx=0,
        frame_idx=0,
        timestamp=0.0,
    ).with_evidence(caption=label, ocr_tokens=(label,))
    filename = "frame_000000_0.00s.png"
    Image.new("RGB", (8, 8), (20, 40, 60)).save(output_dir / filename)
    (output_dir / "captions.json").write_text(
        json.dumps([{"file": filename, "timestamp": 0.0, "caption": label}]),
        encoding="utf-8",
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "frames": [
                    {
                        "filename": filename,
                        "timestamp": 0.0,
                        "caption": label,
                        "transcript_window": "",
                    }
                ],
                "metadata": {"generation": label},
            }
        ),
        encoding="utf-8",
    )
    return KeyframeExtractionResult(
        final=(candidate,),
        output_dir=output_dir,
        caption_log_path=output_dir / "captions.json",
        manifest_path=output_dir / "manifest.json",
        manifest_metadata={"generation": label},
        sampled_frame_count=4,
        pre_rescue_candidate_count=1,
        post_rescue_candidate_count=1,
        final_frame_count=1,
    )


class _TrackingDecoded:
    def __init__(self, video: Path, spill_dir: Path) -> None:
        self.video = video
        self.spill_dir = spill_dir
        self.spill_file = spill_dir / "crops.bin"
        self.spill_file.write_bytes(b"crops")
        self.cleaned = False

    def cleanup(self) -> None:
        self.cleaned = True
        self.spill_file.unlink(missing_ok=True)


class _StubWarmPreloader:
    def __init__(self) -> None:
        self.keep_warm = True
        self.release_all_calls = 0
        self.close_calls = 0

    def release_all(self) -> None:
        self.release_all_calls += 1

    def close(self) -> None:
        self.close_calls += 1


def _assert_clean_output_dir(out_dir: Path) -> None:
    stale_runs = list(out_dir.glob(f"{RUN_DIRECTORY_PREFIX}*"))
    assert stale_runs == []
    with OutputDirectoryLock(out_dir):
        pass


def test_batch_cli_rejects_missing_inputs_and_shares_extract_flags(capsys):
    with pytest.raises(SystemExit) as missing:
        cli._parse_batch_args([])
    assert missing.value.code == 2
    assert "provide at least one VIDEO path or pass --from-stdin" in capsys.readouterr().err

    with pytest.raises(SystemExit) as conflict:
        cli._parse_batch_args(["--from-stdin", "a.mp4"])
    assert conflict.value.code == 2
    assert "cannot combine" in capsys.readouterr().err

    args = cli._parse_batch_args(
        [
            "a.mp4",
            "b.mp4",
            "-o",
            "/tmp/out",
            "--frames-only",
            "--sample-interval",
            "1.25",
            "--max-output-frames",
            "12",
            "--whisper-model",
            "small",
            "--transcription-backend",
            "whisper",
            "--stage-concurrency",
            "serial",
            "--no-speaker-detection",
        ]
    )
    assert args.videos == ["a.mp4", "b.mp4"]
    assert args.from_stdin is False
    assert args.output == "/tmp/out"
    assert args.frames_only is True
    assert args.sample_interval == 1.25
    assert args.max_output_frames == 12
    assert args.whisper_model == "small"
    assert args.transcription_backend == "whisper"
    assert args.stage_concurrency == "serial"
    assert args.no_speaker_detection is True


def test_multi_video_batch_reuses_warm_preloader_and_runs_preflight_once(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "clip_one.mp4")
    v2 = _make_media_file(tmp_path, "clip_two.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    preflight_calls = 0
    preloader_creations = 0
    stub_preloader = _StubWarmPreloader()
    seen_preloaders = []
    created_decoded: list[_TrackingDecoded] = []

    def fake_preflight():
        nonlocal preflight_calls
        preflight_calls += 1
        return frame_preflight.FrameRuntimePlatform("Darwin", "arm64")

    def fake_create_preloader(**_kwargs):
        nonlocal preloader_creations
        preloader_creations += 1
        return stub_preloader

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        decoded = _TrackingDecoded(video, spill_dir)
        created_decoded.append(decoded)
        return decoded

    def fake_extract_keyframes(video, output_dir, _cfg, **kwargs):
        seen_preloaders.append(kwargs.get("preloader"))
        assert isinstance(kwargs.get("predecoded"), _TrackingDecoded)
        assert kwargs["predecoded"].video == Path(video)
        return _write_staged_frame_result(Path(output_dir), Path(video).stem)

    monkeypatch.setattr(frame_preflight, "preflight_frame_runtime", fake_preflight)
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr(batch, "_create_warm_preloader", fake_create_preloader)
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    args = cli._parse_batch_args(
        [
            str(v1),
            str(v2),
            "-o",
            str(out_parent),
            "--frames-only",
            "--frame-cache-dir",
            str(spill_root),
        ]
    )
    run_result = batch.run_batch(
        args,
        videos=args.videos,
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 0
    assert run_result.succeeded_count == 2
    assert run_result.failed_count == 0
    assert preflight_calls == 1
    assert preloader_creations == 1
    assert seen_preloaders == [stub_preloader, stub_preloader]
    assert stub_preloader.close_calls == 1
    assert all(item.cleaned for item in created_decoded)
    assert list(spill_root.glob("keyframe-prefetch-*")) == []

    for stem in ("clip_one", "clip_two"):
        out_dir = out_parent / f"{stem}_extracted"
        assert (out_dir / "frames" / "manifest.json").is_file()
        _assert_clean_output_dir(out_dir)


def test_single_video_failure_is_isolated_and_resets_tainted_gpu_state(
    tmp_path,
    monkeypatch,
):
    bad = _make_media_file(tmp_path, "bad.mp4")
    good = _make_media_file(tmp_path, "good.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    stub_preloader = _StubWarmPreloader()
    created_decoded: list[_TrackingDecoded] = []

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        decoded = _TrackingDecoded(video, spill_dir)
        created_decoded.append(decoded)
        return decoded

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        if Path(video).name == "bad.mp4":
            raise RuntimeError("CUDA out of memory while running CLIP")
        return _write_staged_frame_result(Path(output_dir), "good")

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    args = cli._parse_batch_args(
        [
            str(bad),
            str(good),
            "-o",
            str(out_parent),
            "--frames-only",
            "--frame-cache-dir",
            str(spill_root),
        ]
    )
    run_result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=stub_preloader,
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 1
    assert [r.status for r in run_result.results] == ["error", "ok"]
    assert "CUDA out of memory" in (run_result.results[0].error or "")
    assert stub_preloader.release_all_calls == 1
    assert stub_preloader.close_calls == 1
    assert all(item.cleaned for item in created_decoded)
    assert list(spill_root.glob("keyframe-prefetch-*")) == []

    bad_out = out_parent / "bad_extracted"
    good_out = out_parent / "good_extracted"
    assert not (bad_out / "frames").exists()
    assert (good_out / "frames" / "manifest.json").is_file()
    _assert_clean_output_dir(bad_out)
    _assert_clean_output_dir(good_out)


def test_prefetch_queue_bounds_in_flight_crop_buffers_to_at_most_one(
    tmp_path,
    monkeypatch,
):
    videos = [_make_media_file(tmp_path, f"v{i}.mp4") for i in range(1, 5)]
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    state_lock = threading.Lock()
    prefetched_order: list[str] = []
    unconsumed_prefetched = 0
    max_unconsumed_prefetched = 0
    v2_prefetched = threading.Event()
    v3_started_while_v1_active = False
    v1_active = False

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        nonlocal unconsumed_prefetched, max_unconsumed_prefetched, v3_started_while_v1_active
        del frame_device, stop_event
        name = Path(video).name
        with state_lock:
            prefetched_order.append(name)
            if name == "v3.mp4" and v1_active:
                v3_started_while_v1_active = True
            unconsumed_prefetched += 1
            max_unconsumed_prefetched = max(
                max_unconsumed_prefetched, unconsumed_prefetched
            )
        decoded = _TrackingDecoded(video, spill_dir)
        if name == "v2.mp4":
            v2_prefetched.set()
        return decoded

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        nonlocal unconsumed_prefetched, v1_active
        name = Path(video).name
        with state_lock:
            unconsumed_prefetched -= 1
            if name == "v1.mp4":
                v1_active = True
        if name == "v1.mp4":
            assert v2_prefetched.wait(timeout=2.0), "v2 should overlap v1 execution"
            time.sleep(0.08)
            with state_lock:
                v1_active = False
        return _write_staged_frame_result(Path(output_dir), Path(video).stem)

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    args = cli._parse_batch_args(
        [
            *[str(v) for v in videos],
            "-o",
            str(out_parent),
            "--frames-only",
            "--frame-cache-dir",
            str(spill_root),
        ]
    )
    run_result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 0
    assert prefetched_order == ["v1.mp4", "v2.mp4", "v3.mp4", "v4.mp4"]
    assert v3_started_while_v1_active is False
    assert max_unconsumed_prefetched == 1
    assert list(spill_root.glob("keyframe-prefetch-*")) == []


def test_sigint_clean_shutdown_leaves_no_orphan_threads_or_stale_locks(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "v1.mp4")
    v2 = _make_media_file(tmp_path, "v2.mp4")
    v3 = _make_media_file(tmp_path, "v3.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    stub_preloader = _StubWarmPreloader()
    v2_decoding = threading.Event()
    v3_touched = False

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        nonlocal v3_touched
        del frame_device
        name = Path(video).name
        if name == "v3.mp4":
            v3_touched = True
        decoded = _TrackingDecoded(video, spill_dir)
        if name == "v2.mp4":
            v2_decoding.set()
            while not stop_event.is_set():
                time.sleep(0.01)
            decoded.cleanup()
            from keyframe.pipeline.streaming import FrameDecodeCancelled

            raise FrameDecodeCancelled("cancelled by SIGINT")
        return decoded

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        del output_dir
        assert Path(video).name == "v1.mp4"
        assert v2_decoding.wait(timeout=2.0)
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.2)
        raise AssertionError("SIGINT should have interrupted v1")

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    args = cli._parse_batch_args(
        [
            str(v1),
            str(v2),
            str(v3),
            "-o",
            str(out_parent),
            "--frames-only",
            "--frame-cache-dir",
            str(spill_root),
        ]
    )
    run_result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=stub_preloader,
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=True,
    )

    assert run_result.interrupted is True
    assert run_result.exit_code == 128 + int(signal.SIGINT)
    assert len(run_result.results) == 1
    assert run_result.results[0].status == "cancelled"
    assert v3_touched is False
    assert stub_preloader.close_calls == 1
    assert all(t.name != "keyframe-batch-prefetch" for t in threading.enumerate())
    assert list(spill_root.glob("keyframe-prefetch-*")) == []

    v1_out = out_parent / "v1_extracted"
    assert not (v1_out / "frames").exists()
    _assert_clean_output_dir(v1_out)
    assert not (out_parent / "v2_extracted").exists()


def test_from_stdin_streaming_protocol_emits_pure_json_lines(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "first.mp4")
    missing = tmp_path / "does_not_exist.mp4"
    v2 = _make_media_file(tmp_path, "second.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        return _TrackingDecoded(video, spill_dir)

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        print(f"noisy stdout progress for {Path(video).name}")
        return _write_staged_frame_result(Path(output_dir), Path(video).stem)

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    stdin_payload = f"\n  {v1}  \n\n{missing}\n{v2}\n   \n"
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    args = cli._parse_batch_args(
        [
            "--from-stdin",
            "-o",
            str(out_parent),
            "--frames-only",
            "--frame-cache-dir",
            str(spill_root),
        ]
    )
    run_result = batch.run_batch(
        args,
        from_stdin=True,
        stdin_stream=io.StringIO(stdin_payload),
        stdout_stream=stdout_buf,
        stderr_stream=stderr_buf,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 1
    lines = stdout_buf.getvalue().splitlines()
    assert len(lines) == 3
    records = [json.loads(line) for line in lines]

    assert records[0]["status"] == "ok"
    assert records[0]["video"] == str(v1.resolve())
    assert records[0]["output_dir"] == str((out_parent / "first_extracted").resolve())
    assert records[0]["mode"] == "frames_only"
    assert records[0]["final_frame_count"] == 1

    assert records[1]["status"] == "error"
    assert records[1]["video"] == str(missing)
    assert records[1]["output_dir"] is None
    assert records[1]["error_type"] == "MediaPreflightError"

    assert records[2]["status"] == "ok"
    assert records[2]["video"] == str(v2.resolve())
    assert records[2]["output_dir"] == str((out_parent / "second_extracted").resolve())
    assert records[2]["final_frame_count"] == 1

    assert "noisy stdout progress for first.mp4" in stderr_buf.getvalue()
    assert "noisy stdout progress" not in stdout_buf.getvalue()


def test_warm_model_preloader_cpu_offload_and_reactivation_across_videos(monkeypatch):
    class _FakeTorchModule:
        def __init__(self, device: str) -> None:
            self.device = str(device)
            self.moves: list[str] = []

        def to(self, target_device: str):
            self.device = str(target_device)
            self.moves.append(str(target_device))
            return self

    clip_loads = 0
    florence_loads = 0
    clip_model_holder: list[_FakeTorchModule] = []
    florence_model_holder: list[_FakeTorchModule] = []

    def fake_load_clip(device):
        nonlocal clip_loads
        clip_loads += 1
        model = _FakeTorchModule(device)
        clip_model_holder.append(model)
        return model, object(), object()

    def fake_load_florence(device):
        nonlocal florence_loads
        florence_loads += 1
        model = _FakeTorchModule(device)
        florence_model_holder.append(model)
        return model, object()

    monkeypatch.setattr(frames_mod, "_load_clip", fake_load_clip)
    monkeypatch.setattr(frames_mod, "_load_florence", fake_load_florence)
    monkeypatch.setattr(frames_mod, "_empty_device_cache", lambda _d: None)

    tight_11gb = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=11 * GIB,
            free_vram_bytes=5 * GIB,
            source="injected",
        ),
    )
    preloader = frames_mod.ModelPreloader(
        device="cuda:0",
        need_florence=True,
        need_ocr=False,
        keep_warm=True,
        vram_probe=lambda: tight_11gb,
    )

    # Video 1: load on GPU, offload to CPU on release under tight 11 GiB VRAM.
    clip_v1 = preloader.get_clip()
    assert clip_loads == 1
    assert preloader.clip_device == "cuda:0"
    preloader.release_clip()
    assert preloader.clip_device == "cpu"
    assert clip_model_holder[0].moves == ["cpu"]

    florence_v1 = preloader.get_florence()
    assert florence_loads == 1
    assert preloader.florence_device == "cuda:0"
    preloader.release_florence()
    assert preloader.florence_device == "cpu"
    assert florence_model_holder[0].moves == ["cpu"]

    # Video 2: reactivate from CPU to GPU without reloading weights from disk.
    clip_v2 = preloader.get_clip()
    assert clip_loads == 1
    assert clip_v2[0] is clip_v1[0]
    assert preloader.clip_device == "cuda:0"
    assert clip_model_holder[0].moves == ["cpu", "cuda:0"]

    # Loading Florence while CLIP is still GPU-resident under low free VRAM
    # evicts CLIP back to CPU before reactivating Florence.
    low_vram = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=11 * GIB,
            free_vram_bytes=2 * GIB,
            source="injected",
        ),
    )
    preloader._vram_probe = lambda: low_vram
    florence_v2 = preloader.get_florence()
    assert florence_loads == 1
    assert florence_v2[0] is florence_v1[0]
    assert preloader.clip_device == "cpu"
    assert preloader.florence_device == "cuda:0"

    # Ample VRAM keeps models GPU-resident across release; close() releases all.
    ample_24gb = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=24 * GIB,
            free_vram_bytes=20 * GIB,
            source="injected",
        ),
    )
    preloader._vram_probe = lambda: ample_24gb
    preloader.release_florence()
    assert preloader.florence_device == "cuda:0"

    preloader.close()
    assert preloader.clip_device is None
    assert preloader.florence_device is None

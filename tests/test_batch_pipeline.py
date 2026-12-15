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
    def __init__(
        self,
        video: Path,
        spill_dir: Path,
        *,
        on_cleanup=None,
    ) -> None:
        self.video = video
        self.spill_dir = spill_dir
        self.spill_file = spill_dir / "crops.bin"
        self.spill_file.write_bytes(b"crops")
        self.cleaned = False
        self._on_cleanup = on_cleanup

    def cleanup(self) -> None:
        if self.cleaned:
            return
        self.cleaned = True
        self.spill_file.unlink(missing_ok=True)
        if self._on_cleanup is not None:
            self._on_cleanup()


class _StubWarmPreloader:
    def __init__(self) -> None:
        self.shutdown_calls = 0

    def shutdown(self) -> None:
        self.shutdown_calls += 1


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
    assert stub_preloader.shutdown_calls == 1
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
    assert stub_preloader.shutdown_calls == 2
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
    live_buffers = 0
    max_live_buffers = 0
    v2_prefetched = threading.Event()
    v3_prefetched = threading.Event()
    v3_started_while_v1_active = False
    v4_started_while_v2_active = False
    active_video: str | None = None

    def _on_decoded_cleanup() -> None:
        nonlocal live_buffers
        with state_lock:
            live_buffers -= 1

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        nonlocal live_buffers, max_live_buffers
        nonlocal v3_started_while_v1_active, v4_started_while_v2_active
        del frame_device, stop_event
        name = Path(video).name
        with state_lock:
            prefetched_order.append(name)
            if name == "v3.mp4" and active_video == "v1.mp4":
                v3_started_while_v1_active = True
            if name == "v4.mp4" and active_video == "v2.mp4":
                v4_started_while_v2_active = True
            live_buffers += 1
            max_live_buffers = max(max_live_buffers, live_buffers)
        decoded = _TrackingDecoded(video, spill_dir, on_cleanup=_on_decoded_cleanup)
        if name == "v2.mp4":
            v2_prefetched.set()
        elif name == "v3.mp4":
            v3_prefetched.set()
        return decoded

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        nonlocal active_video
        name = Path(video).name
        with state_lock:
            active_video = name
        if name == "v1.mp4":
            assert v2_prefetched.wait(timeout=2.0), "v2 should overlap v1 execution"
            time.sleep(0.05)
        elif name == "v2.mp4":
            assert v3_prefetched.wait(timeout=2.0), "v3 should overlap v2 execution"
            time.sleep(0.05)
        with state_lock:
            active_video = None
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
    assert v4_started_while_v2_active is False
    # At most 1 active consumer buffer + 1 queued prefetch buffer in flight.
    assert max_live_buffers == 2
    assert live_buffers == 0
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
    assert stub_preloader.shutdown_calls == 1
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

    preloader.shutdown()
    assert preloader.clip_device is None
    assert preloader.florence_device is None


def test_batch_output_dir_deduplicates_colliding_stems_with_and_without_output(
    tmp_path,
    monkeypatch,
):
    mp4 = _make_media_file(tmp_path, "meeting.mp4")
    mkv = _make_media_file(tmp_path, "meeting.mkv")
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    nested_a = _make_media_file(dir_a, "meeting.mp4")
    nested_b = _make_media_file(dir_b, "meeting.mp4")
    out_parent = tmp_path / "explicit_out"

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr(
        "keyframe.pipeline.extract_keyframes",
        lambda video, output_dir, _cfg, **_kw: _write_staged_frame_result(
            Path(output_dir), Path(video).name
        ),
    )

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        return _TrackingDecoded(video, spill_dir)

    default_args = cli._parse_batch_args([str(mp4), str(mkv), "--frames-only"])
    default_result = batch.run_batch(
        default_args,
        videos=default_args.videos,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )
    assert default_result.exit_code == 0
    assert [r.output_dir for r in default_result.results] == [
        str((tmp_path / "meeting_extracted").resolve()),
        str((tmp_path / "meeting_2_extracted").resolve()),
    ]
    m1 = json.loads((tmp_path / "meeting_extracted" / "frames" / "manifest.json").read_text())
    m2 = json.loads((tmp_path / "meeting_2_extracted" / "frames" / "manifest.json").read_text())
    assert m1["metadata"]["generation"] == "meeting.mp4"
    assert m2["metadata"]["generation"] == "meeting.mkv"

    explicit_args = cli._parse_batch_args(
        [str(nested_a), str(nested_b), "-o", str(out_parent), "--frames-only"]
    )
    explicit_result = batch.run_batch(
        explicit_args,
        videos=explicit_args.videos,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )
    assert explicit_result.exit_code == 0
    assert [r.output_dir for r in explicit_result.results] == [
        str((out_parent / "meeting_extracted").resolve()),
        str((out_parent / "meeting_2_extracted").resolve()),
    ]


def test_warm_preloader_gpu_ocr_eviction_mid_pipeline_release_and_oom_shutdown(
    tmp_path,
    monkeypatch,
):
    from keyframe.pipeline import orchestrator
    from keyframe.pipeline.config import KeyframeExtractionConfig
    from keyframe.pipeline.context import make_context
    from keyframe.pipeline.trace import NoOpTraceSink
    from keyframe.stage_scheduler import GpuScheduler, RuntimeResources, transcription_phase_demand

    class _FakeTorchModule:
        def __init__(self, device: str) -> None:
            self.device = str(device)

        def to(self, target_device: str):
            self.device = str(target_device)
            return self

    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    class _FakeOcrClient:
        def __init__(self, device: str, worker_python: str) -> None:
            self.device = device
            self.worker_python = worker_python
            self.propagate_cuda_oom = False
            self.is_alive = True
            self.closed = False

        def verify(self):
            return []

        def predict(self, _image):
            return []

        def close(self) -> None:
            self.is_alive = False
            self.closed = True

    ocr_loads = 0
    created_clients: list[_FakeOcrClient] = []

    def fake_create_ocr_client(_self, selection, *, device, propagate_cuda_oom=False):
        nonlocal ocr_loads
        ocr_loads += 1
        client = _FakeOcrClient(device, selection.worker_python)
        client.propagate_cuda_oom = propagate_cuda_oom
        created_clients.append(client)
        return client

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    monkeypatch.setattr(
        frames_mod, "_load_clip", lambda dev: (_FakeTorchModule(dev), object(), object())
    )
    monkeypatch.setattr(
        frames_mod, "_load_florence", lambda dev: (_FakeTorchModule(dev), object())
    )
    monkeypatch.setattr(
        frames_mod.ModelPreloader, "_create_ocr_client", fake_create_ocr_client
    )
    monkeypatch.setattr(frames_mod, "_empty_device_cache", lambda _d: None)

    gpu_selection = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python="/fake/gpu/python",
        venv_dir="/fake/gpu",
    )

    ample_24gb = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=24 * GIB,
            free_vram_bytes=20 * GIB,
            source="injected",
        ),
    )
    # 24 GiB safety margin = 3.6 GiB; 5.5 GiB free => 1.9 GiB usable (< 2 GiB clip x2)
    clip_cross_tight = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=24 * GIB,
            free_vram_bytes=int(5.5 * GIB),
            source="injected",
        ),
    )
    # 7.0 GiB free => 3.4 GiB usable (< 4 GiB florence x2 / ocr x2)
    florence_cross_tight = (
        GpuDeviceResources(
            accelerator="cuda:0",
            total_vram_bytes=24 * GIB,
            free_vram_bytes=7 * GIB,
            source="injected",
        ),
    )

    preloader = frames_mod.ModelPreloader(
        device="cuda:0",
        need_florence=True,
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_selection,
        keep_warm=True,
        vram_probe=lambda: ample_24gb,
    )

    # 1. Cross-framework VRAM pressure evicts warm GPU PaddleOCR on get_clip().
    preloader.get_ocr_engine()
    assert ocr_loads == 1
    assert preloader._ocr is not None
    preloader._vram_probe = lambda: clip_cross_tight
    preloader.get_clip()
    assert preloader._ocr is None
    assert created_clients[-1].closed is True
    assert preloader.clip_device == "cuda:0"

    # 2. Cross-framework VRAM pressure evicts warm GPU PaddleOCR on get_florence().
    preloader._vram_probe = lambda: ample_24gb
    preloader.get_ocr_engine()
    assert ocr_loads == 2
    preloader._vram_probe = lambda: florence_cross_tight
    preloader.get_florence()
    assert preloader._ocr is None
    assert preloader.florence_device == "cuda:0"

    # 3. Already-loaded GPU PaddleOCR still runs tight-VRAM offload guard on get_ocr_engine().
    preloader._vram_probe = lambda: ample_24gb
    preloader.get_clip()
    preloader.get_florence()
    ocr_engine = preloader.get_ocr_engine()
    assert ocr_loads == 3
    assert preloader.clip_device == "cuda:0"
    assert preloader.florence_device == "cuda:0"
    preloader._vram_probe = lambda: florence_cross_tight
    assert preloader.get_ocr_engine() is ocr_engine
    assert ocr_loads == 3
    assert preloader.clip_device == "cpu"
    assert preloader.florence_device == "cpu"

    # 4. Co-scheduled OOM in ClipEmbedPhase force-evicts ALL warm models via shutdown().
    preloader._vram_probe = lambda: ample_24gb
    preloader.get_clip()
    preloader.get_florence()
    preloader.get_ocr_engine()
    assert preloader.clip_device == "cuda:0"
    assert preloader.florence_device == "cuda:0"
    assert preloader._ocr is not None

    resources = RuntimeResources(
        cpu_count=8,
        available_memory_bytes=32 * GIB,
        source="injected",
        gpu_devices=ample_24gb,
    )
    gpu_scheduler = GpuScheduler("auto", resource_probe=lambda: resources)
    other_lease = gpu_scheduler.acquire_lease(
        transcription_phase_demand("medium", backend="faster-whisper", device="cuda:0")
    )

    shutdown_before_retry = False
    attempts = 0

    class _FakeStreamed:
        timestamps = [0.0, 0.5, 1.0, 1.5]
        frame_indices = [0, 1, 2, 3]
        dhashes = [0, 1, 2, 3]
        clip_embeddings = SimpleNamespace(shape=(4, 4))
        frame_metrics = None
        source_sharpness = None
        pixel_digests = None
        frame_sizes = None
        sampling_timing = {}
        detected_scenes = None

    class _FakeDecoded:
        def cleanup(self) -> None:
            pass

    def fake_run_embed_once(_self, _decoded):
        nonlocal attempts, shutdown_before_retry
        attempts += 1
        if attempts == 1:
            gpu_scheduler.release_lease(other_lease)
            raise RuntimeError("CUDA out of memory")
        shutdown_before_retry = (
            preloader.clip_device is None
            and preloader.florence_device is None
            and preloader._ocr is None
        )
        return _FakeStreamed()

    monkeypatch.setattr(orchestrator.ClipEmbedPhase, "_run_embed_once", fake_run_embed_once)
    ctx = make_context(KeyframeExtractionConfig(device="cuda:0"), NoOpTraceSink())
    orchestrator.ClipEmbedPhase(
        preloader, "cuda:0", gpu_scheduler=gpu_scheduler
    ).run(_FakeDecoded(), ctx)
    assert attempts == 2
    assert shutdown_before_retry is True

    # 5. Mid-pipeline non-GPU error in extract_keyframes still releases GPU OCR when not owns_preloader.
    preloader._vram_probe = lambda: ample_24gb
    preloader.get_ocr_engine()
    assert preloader._ocr is not None
    preloader._vram_probe = lambda: florence_cross_tight

    def boom_stage(*_args, **_kwargs):
        raise RuntimeError("mid-pipeline non-GPU failure")

    monkeypatch.setattr(orchestrator.StreamingAnalysisStage, "run", boom_stage)
    with pytest.raises(RuntimeError, match="mid-pipeline non-GPU failure"):
        orchestrator.extract_keyframes(
            tmp_path / "video.mp4",
            tmp_path / "out",
            KeyframeExtractionConfig(device="cuda:0", ocr_device="gpu:0"),
            preloader=preloader,
        )
    assert preloader._ocr is None


def test_second_sigint_during_teardown_still_joins_shuts_down_and_restores_signals(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "v1.mp4")
    v2 = _make_media_file(tmp_path, "v2.mp4")
    v3 = _make_media_file(tmp_path, "v3.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    orig_sigint = signal.getsignal(signal.SIGINT)
    orig_sigterm = signal.getsignal(signal.SIGTERM)
    stub_preloader = _StubWarmPreloader()
    v2_decoding = threading.Event()
    second_sigint_sent = threading.Event()

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device
        decoded = _TrackingDecoded(video, spill_dir)
        if Path(video).name == "v2.mp4":
            v2_decoding.set()
            while not stop_event.is_set():
                time.sleep(0.01)
            # Fire a second SIGINT while run_batch's finally block is joining this thread.
            os.kill(os.getpid(), signal.SIGINT)
            second_sigint_sent.set()
            time.sleep(0.03)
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
        raise AssertionError("first SIGINT should have interrupted v1")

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
    assert second_sigint_sent.is_set()
    assert stub_preloader.shutdown_calls == 1
    assert all(t.name != "keyframe-batch-prefetch" for t in threading.enumerate())
    assert signal.getsignal(signal.SIGINT) == orig_sigint
    assert signal.getsignal(signal.SIGTERM) == orig_sigterm
    assert list(spill_root.glob("keyframe-prefetch-*")) == []


def test_full_mode_batch_with_real_pipe_stdin_streams_json_lines(
    tmp_path,
    monkeypatch,
):
    from keyframe import full_pipeline
    from keyframe.stage_supervisor import StageSupervisor

    v1 = _make_media_file(tmp_path, "full_one.mp4")
    v2 = _make_media_file(tmp_path, "full_two.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

    av_probe = media_preflight.MediaProbeResult(
        streams=(
            media_preflight.MediaStream(
                codec_type="video", codec_name="h264", width=640, height=360
            ),
            media_preflight.MediaStream(codec_type="audio", codec_name="aac", channels=2),
        )
    )
    transcript_preflight_calls = 0
    frame_preflight_calls = 0
    stub_preloader = _StubWarmPreloader()
    seen_full_calls: list[tuple[str, bool, object]] = []

    def fake_transcript_preflight(_args):
        nonlocal transcript_preflight_calls
        transcript_preflight_calls += 1
        return SimpleNamespace(config=SimpleNamespace(stage_concurrency="auto"))

    def fake_frame_preflight():
        nonlocal frame_preflight_calls
        frame_preflight_calls += 1
        return frame_preflight.FrameRuntimePlatform("Darwin", "arm64")

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        return _TrackingDecoded(video, spill_dir)

    def fake_run_full_pipeline(
        video,
        out_dir,
        _video_args,
        _transcript_preflight,
        session,
        *,
        paddle_runtime=None,
        ocr_device=None,
        predecoded=None,
        preloader=None,
    ):
        del paddle_runtime, ocr_device
        assert isinstance(session, StageSupervisor)
        assert isinstance(predecoded, _TrackingDecoded)
        seen_full_calls.append((Path(video).name, predecoded.video == Path(video), preloader))
        frames_result = _write_staged_frame_result(Path(out_dir) / "frames", Path(video).stem)
        return SimpleNamespace(frames=frames_result)

    monkeypatch.setattr(cli, "_preflight_transcript", fake_transcript_preflight)
    monkeypatch.setattr(frame_preflight, "preflight_frame_runtime", fake_frame_preflight)
    monkeypatch.setattr(full_pipeline, "resolve_frame_device", lambda _p: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: av_probe)
    monkeypatch.setattr(batch, "_create_warm_preloader", lambda **_kw: stub_preloader)
    monkeypatch.setattr(cli, "_run_full_pipeline", fake_run_full_pipeline)

    r_fd, w_fd = os.pipe()
    stdin_stream = os.fdopen(r_fd, "r", encoding="utf-8", buffering=1)
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    def _pipe_writer() -> None:
        try:
            first_line = f"{v1}\n".encode("utf-8")
            midpoint = len(first_line) // 2
            os.write(w_fd, first_line[:midpoint])
            time.sleep(0.02)
            os.write(w_fd, first_line[midpoint:])
            time.sleep(0.02)
            os.write(w_fd, f"{v2}\n".encode("utf-8"))
        finally:
            os.close(w_fd)

    writer_thread = threading.Thread(target=_pipe_writer, daemon=True)
    writer_thread.start()

    try:
        args = cli._parse_batch_args(
            [
                "--from-stdin",
                "-o",
                str(out_parent),
                "--frame-cache-dir",
                str(spill_root),
            ]
        )
        run_result = batch.run_batch(
            args,
            from_stdin=True,
            stdin_stream=stdin_stream,
            stdout_stream=stdout_buf,
            stderr_stream=stderr_buf,
            prefetch_decode=fake_prefetch_decode,
            install_signal_handlers=False,
        )
    finally:
        writer_thread.join(timeout=2.0)
        stdin_stream.close()

    assert run_result.exit_code == 0
    assert transcript_preflight_calls == 1
    assert frame_preflight_calls == 1
    assert stub_preloader.shutdown_calls == 1
    assert seen_full_calls == [
        ("full_one.mp4", True, stub_preloader),
        ("full_two.mp4", True, stub_preloader),
    ]
    records = [json.loads(line) for line in stdout_buf.getvalue().splitlines()]
    assert len(records) == 2
    assert [r["mode"] for r in records] == ["full", "full"]
    assert [r["status"] for r in records] == ["ok", "ok"]
    assert [r["final_frame_count"] for r in records] == [1, 1]
    assert list(spill_root.glob("keyframe-prefetch-*")) == []
    for stem in ("full_one", "full_two"):
        _assert_clean_output_dir(out_parent / f"{stem}_extracted")


def test_warm_preloader_offloads_before_cuda_batch_video_and_syncs_ocr_device(
    tmp_path,
    monkeypatch,
):
    from keyframe import full_pipeline

    class _FakeTorchModule:
        def __init__(self, device: str) -> None:
            self.device = str(device)

        def to(self, target_device: str):
            self.device = str(target_device)
            return self

    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    class _FakeOcrClient:
        def __init__(self, device: str, worker_python: str) -> None:
            self.device = device
            self.worker_python = worker_python
            self.propagate_cuda_oom = False
            self.is_alive = True

        def verify(self):
            return []

        def predict(self, _image):
            return []

        def close(self) -> None:
            self.is_alive = False

    empty_cache_calls = 0
    cuda_initialized = [False]

    monkeypatch.setattr(frames_mod, "_is_macos", lambda: False)
    monkeypatch.setattr(
        frames_mod, "_load_clip", lambda dev: (_FakeTorchModule(dev), object(), object())
    )
    monkeypatch.setattr(
        frames_mod, "_load_florence", lambda dev: (_FakeTorchModule(dev), object())
    )
    monkeypatch.setattr(
        frames_mod.ModelPreloader,
        "_create_ocr_client",
        lambda _self, selection, *, device, propagate_cuda_oom=False: _FakeOcrClient(
            device, selection.worker_python
        ),
    )
    gpu_selection = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python="/fake/gpu/python",
        venv_dir="/fake/gpu",
    )
    monkeypatch.setattr(
        frames_mod.torch.cuda,
        "is_initialized",
        lambda: cuda_initialized[0],
        raising=False,
    )
    def record_empty_cache():
        nonlocal empty_cache_calls
        empty_cache_calls += 1

    monkeypatch.setattr(
        frames_mod.torch.cuda,
        "empty_cache",
        record_empty_cache,
        raising=False,
    )

    ample_24gb = (
        GpuDeviceResources("cuda:0", 24 * GIB, 20 * GIB, "injected"),
    )
    preloader = frames_mod.ModelPreloader(
        device="cuda:0",
        need_florence=True,
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_selection,
        keep_warm=True,
        vram_probe=lambda: ample_24gb,
    )
    preloader.get_clip()
    preloader.get_florence()
    preloader.get_ocr_engine()
    assert preloader.clip_device == "cuda:0"
    assert preloader.florence_device == "cuda:0"
    assert preloader._ocr is not None

    # When torch.cuda.is_initialized() is False, empty_cache must not be invoked.
    preloader.prepare_for_external_gpu_work()
    assert preloader.clip_device == "cpu"
    assert preloader.florence_device == "cpu"
    assert preloader._ocr is None
    assert empty_cache_calls == 0

    # When torch.cuda.is_initialized() is True, empty_cache is invoked after offload.
    cuda_initialized[0] = True
    preloader.get_clip()
    preloader.get_florence()
    preloader.get_ocr_engine()
    preloader.prepare_for_external_gpu_work()
    assert preloader.clip_device == "cpu"
    assert preloader.florence_device == "cpu"
    assert preloader._ocr is None
    assert empty_cache_calls == 1

    # End-to-end batch check: Video 1 warms GPU models and falls back OCR to CPU;
    # before Video 2 runs CUDA transcription, preloader offloads GPU models and syncs ocr_device.
    v1 = _make_media_file(tmp_path, "v1.mp4")
    v2 = _make_media_file(tmp_path, "v2.mp4")
    out_parent = tmp_path / "batch_out"
    av_probe = media_preflight.MediaProbeResult(
        streams=(
            media_preflight.MediaStream(
                codec_type="video", codec_name="h264", width=640, height=360
            ),
            media_preflight.MediaStream(codec_type="audio", codec_name="aac", channels=2),
        )
    )
    observed: list[tuple[str, str, str | None, str | None]] = []

    def fake_run_full_pipeline(
        video,
        out_dir,
        video_args,
        _transcript_preflight,
        _session,
        *,
        paddle_runtime=None,
        ocr_device=None,
        predecoded=None,
        preloader=None,
    ):
        del video_args, paddle_runtime, predecoded
        observed.append(
            (
                Path(video).name,
                ocr_device,
                preloader.clip_device,
                preloader.florence_device,
            )
        )
        if Path(video).name == "v1.mp4":
            preloader.get_clip()
            preloader.get_florence()
            ocr = preloader.get_ocr_engine()
            ocr.device = "cpu"
        frames_result = _write_staged_frame_result(Path(out_dir) / "frames", Path(video).stem)
        return SimpleNamespace(frames=frames_result)

    monkeypatch.setattr(
        cli,
        "_preflight_transcript",
        lambda _args: SimpleNamespace(
            config=SimpleNamespace(stage_concurrency="auto"),
            transcription_device="cuda",
            effective_diarization_device="cuda",
        ),
    )
    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Linux", "x86_64"),
    )
    monkeypatch.setattr(full_pipeline, "resolve_frame_device", lambda _p: "cuda")
    monkeypatch.setattr(
        cli,
        "_preflight_runtime",
        lambda _args, **_kw: cli._RuntimePreflight(
            transcript_preflight=SimpleNamespace(
                config=SimpleNamespace(stage_concurrency="auto"),
                transcription_device="cuda",
                effective_diarization_device="cuda",
            ),
            paddle_runtime=gpu_selection,
            ocr_device="gpu:0",
            frame_device="cuda",
        ),
    )
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: av_probe)
    monkeypatch.setattr(cli, "_run_full_pipeline", fake_run_full_pipeline)

    batch_preloader = frames_mod.ModelPreloader(
        device="cuda:0",
        need_florence=True,
        need_ocr=True,
        ocr_device="gpu:0",
        paddle_runtime=gpu_selection,
        keep_warm=True,
        vram_probe=lambda: ample_24gb,
    )
    args = cli._parse_batch_args([str(v1), str(v2), "-o", str(out_parent)])
    result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=batch_preloader,
        prefetch_decode=lambda video, _a, *, frame_device, spill_dir, stop_event: _TrackingDecoded(
            video, spill_dir
        ),
        install_signal_handlers=False,
    )

    assert result.exit_code == 0
    assert observed == [
        ("v1.mp4", "gpu:0", None, None),
        ("v2.mp4", "cpu", "cpu", "cpu"),
    ]


def test_batch_stage_concurrency_serial_disables_prefetch_overlap(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "v1.mp4")
    v2 = _make_media_file(tmp_path, "v2.mp4")
    out_parent = tmp_path / "batch_out"
    events: list[str] = []

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, stop_event
        events.append(f"decode:{Path(video).name}")
        return _TrackingDecoded(video, spill_dir)

    def fake_extract_keyframes(video, output_dir, _cfg, **_kwargs):
        events.append(f"extract-start:{Path(video).name}")
        time.sleep(0.08)
        events.append(f"extract-end:{Path(video).name}")
        return _write_staged_frame_result(output_dir, Path(video).stem)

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
            "-o",
            str(out_parent),
            "--frames-only",
            "--stage-concurrency",
            "serial",
        ]
    )
    result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert result.exit_code == 0
    assert events == [
        "decode:v1.mp4",
        "extract-start:v1.mp4",
        "extract-end:v1.mp4",
        "decode:v2.mp4",
        "extract-start:v2.mp4",
        "extract-end:v2.mp4",
    ]


def test_batch_aborts_on_ocr_preflight_failure_before_prefetch_decodes_video_one(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "v1.mp4")
    out_parent = tmp_path / "batch_out"
    decode_started = False

    def fail_if_prefetch_runs(*_args, **_kwargs):
        nonlocal decode_started
        decode_started = True
        raise AssertionError("prefetch decode must not start when OCR verification fails")

    class _FailingPreloader:
        needs_ocr_verification = True

        def __init__(self) -> None:
            self.shutdown_calls = 0

        def verify_ocr_ready(self) -> bool:
            raise frames_mod.PaddleOCRRuntimeError("batch OCR preflight failed")

        def shutdown(self) -> None:
            self.shutdown_calls += 1

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Linux", "x86_64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())

    failing_preloader = _FailingPreloader()
    args = cli._parse_batch_args([str(v1), "-o", str(out_parent), "--frames-only"])
    with pytest.raises(frames_mod.PaddleOCRRuntimeError, match="batch OCR preflight failed"):
        batch.run_batch(
            args,
            videos=args.videos,
            preloader=failing_preloader,
            prefetch_decode=fail_if_prefetch_runs,
            install_signal_handlers=False,
        )
    assert decode_started is False
    assert failing_preloader.shutdown_calls == 1


def _write_minimal_sampling_checkpoint(out_dir: Path, video: Path, args) -> None:
    import numpy as np
    from keyframe.artifacts import sampling_checkpoint_path
    from keyframe.pipeline.contracts import FeatureOutput, FrameStore, SampleTable, SamplingOutput
    from keyframe.pipeline.sampling_checkpoint import write_sampling_checkpoint

    out_dir.mkdir(parents=True, exist_ok=True)
    write_sampling_checkpoint(
        sampling_checkpoint_path(out_dir),
        video_path=video,
        config=cli._frame_config(args, device="cpu"),
        sampling=SamplingOutput(
            frame_store=FrameStore(frames=[]),
            samples=SampleTable(timestamps=[0.0, 0.5], frame_indices=[0, 15]),
        ),
        features=FeatureOutput(
            dhashes=[1, 2],
            clip_embeddings=np.zeros((2, 4), dtype=np.float32),
            frame_metrics=None,
            source_sharpness=[],
            pixel_digests=[],
            frame_sizes=[],
            sampling_timing={"source": "decoder_presentation_time"},
            detected_scenes=None,
        ),
    )


def test_batch_prefetch_skips_decode_when_matching_sampling_checkpoint_exists(
    tmp_path,
    monkeypatch,
):
    v1 = _make_media_file(tmp_path, "resumed.mp4")
    v2 = _make_media_file(tmp_path, "fresh.mp4")
    out_parent = tmp_path / "batch_out"
    spill_root = tmp_path / "spills"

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
    _write_minimal_sampling_checkpoint(out_parent / "resumed_extracted", v1, args)

    decoded_videos: list[str] = []
    seen_predecoded: list[tuple[str, bool]] = []

    def fake_run_decode_phase(video, _video_args, *, frame_device=None, spill_dir=None, cancel_event=None):
        del frame_device, cancel_event
        decoded_videos.append(Path(video).name)
        assert spill_dir is not None
        return _TrackingDecoded(Path(video), spill_dir)

    def fake_extract_keyframes(video, output_dir, _cfg, **kwargs):
        seen_predecoded.append((Path(video).name, kwargs.get("predecoded") is not None))
        return _write_staged_frame_result(Path(output_dir), Path(video).stem)

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr(cli, "_run_decode_phase", fake_run_decode_phase)
    monkeypatch.setattr("keyframe.pipeline.extract_keyframes", fake_extract_keyframes)

    run_result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=_StubWarmPreloader(),
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 0
    assert decoded_videos == ["fresh.mp4"]
    assert seen_predecoded == [("resumed.mp4", False), ("fresh.mp4", True)]
    assert list(spill_root.glob("keyframe-prefetch-*")) == []


def test_batch_failed_prefetch_keeps_same_stem_checkpoint_dir_aligned(
    tmp_path,
    monkeypatch,
):
    dir_a, dir_b = tmp_path / "a", tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()
    v1 = _make_media_file(dir_a, "clip.mp4")
    v2 = _make_media_file(dir_b, "clip.mp4")
    out_parent = tmp_path / "batch_out"
    args = cli._parse_batch_args([str(v1), str(v2), "-o", str(out_parent), "--frames-only"])

    v2_out = out_parent / "clip_extracted"
    _write_minimal_sampling_checkpoint(v2_out, v2, args)
    decoded_paths: list[Path] = []

    def fake_prefetch_decode(video, _video_args, *, frame_device, spill_dir, stop_event):
        del frame_device, spill_dir, stop_event
        decoded_paths.append(Path(video))
        if Path(video) == v1.resolve():
            raise RuntimeError("corrupt first clip")
        raise AssertionError("v2 should have matched sampling checkpoint in clip_extracted")

    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(frame_preflight, "resolve_frame_execution_device", lambda _r: "cpu")
    monkeypatch.setattr(media_preflight, "probe_media", lambda _p: _video_only_probe())
    monkeypatch.setattr(
        "keyframe.pipeline.extract_keyframes",
        lambda video, output_dir, _cfg, **_kw: _write_staged_frame_result(
            Path(output_dir), Path(video).stem
        ),
    )

    run_result = batch.run_batch(
        args,
        videos=args.videos,
        preloader=_StubWarmPreloader(),
        prefetch_decode=fake_prefetch_decode,
        install_signal_handlers=False,
    )

    assert run_result.exit_code == 1
    assert [r.status for r in run_result.results] == ["error", "ok"]
    assert run_result.results[1].output_dir == str(v2_out.resolve())
    assert decoded_paths == [v1.resolve()]


def test_is_tainted_gpu_error_excludes_isolated_paddle_worker_errors():
    from keyframe.paddle_ocr_client import PaddleOCRCudaOOMError, PaddleOCRRuntimeError

    # Isolated PaddleOCR worker errors (including worker CUDA OOM and cuDNN messages)
    # cannot taint the parent process's PyTorch CUDA context.
    assert batch._is_tainted_gpu_error(PaddleOCRRuntimeError("worker crashed")) is False
    assert batch._is_tainted_gpu_error(PaddleOCRRuntimeError("cudnn error in worker")) is False
    assert batch._is_tainted_gpu_error(PaddleOCRCudaOOMError("Out of memory error on GPU")) is False

    wrapped = RuntimeError("stage failed")
    wrapped.__cause__ = PaddleOCRCudaOOMError("CUDA out of memory")
    assert batch._is_tainted_gpu_error(wrapped) is False

    # Parent PyTorch CUDA errors still trigger warm-preloader GPU taint teardown.
    assert batch._is_tainted_gpu_error(RuntimeError("CUDA out of memory while running CLIP")) is True
    assert batch._is_tainted_gpu_error(RuntimeError("CUDA error: device-side assert triggered")) is True

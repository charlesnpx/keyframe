"""Speech must be usable without waiting for visual output or reading old files."""
import json
import sys
import threading

import pytest

from keyframe import transcript as tr, transcript_cli
from keyframe.full_pipeline import FullPipelineFrameError, run_supervised_full_pipeline
from keyframe.stage_supervisor import StageSupervisor
from tests.test_full_pipeline import (
    _FakeFrameGeneration, _FakeSupervisor, _preflight, _scheduler, LINUX,
)
from tests.test_stage_supervisor import _start_test_stage


def _messages(out, name):
    prefix = f"[speech] {name} "
    return [json.loads(s[len(prefix):]) for s in out.splitlines() if s.startswith(prefix)]


def _invoke(owner, config, runner, **kwargs):
    return run_supervised_full_pipeline(
        owner.output_dir.parent / "sample.mp4", owner.output_dir, config,
        supervisor=owner, frame_runner=runner, scheduler=_scheduler(config.config.stage_concurrency),
        **kwargs,
    )


@pytest.mark.parametrize("fmt", ["txt", "vtt", "srt", "json"])
@pytest.mark.parametrize("device", ["cuda", "mps"])
def test_speech_precedes_frames_including_reused_output(device, fmt, tmp_path, capsys):
    out = tmp_path / "rerun"
    original = tr.TranscriptSegment(0, 4, "Tea please? Yes, tea.", words=(
        tr.TranscriptWord(" Tea", 0, 1), tr.TranscriptWord(" please?", 1, 1.9),
        tr.TranscriptWord(" Yes,", 2.1, 3), tr.TranscriptWord(" tea.", 3, 4),
    ))
    owner = _FakeSupervisor(out, [], segments=[original], diarization_rows=[
        tr.DiarizationRow(0, 2, "A"), tr.DiarizationRow(2, 4, "B"),
    ])
    owner.run_id = "current"
    (out / "timeline.txt").write_text("old timeline")
    (out / "transcript.json").write_text("old speech")
    (out / "transcript.txt").write_text("old text")
    config = (_preflight(fmt=fmt, diarization_device=device) if device == "mps" else
              _preflight(fmt=fmt, runtime=LINUX, backend="faster-whisper",
                         transcription_device=device, diarization_device=device))
    saved = {}
    expected = [f"transcript.{fmt}"] + ([] if fmt == "json" else ["transcript.json"])

    def frames():
        log = capsys.readouterr().out
        assert _messages(log, "words")[0]["speakers_pending"]
        assert _messages(log, "ready") == [dict(
            run_id="current", directory=str(out.resolve()), files=expected,
            segments=2, labeled=2, mixed=0, visuals_ready=False,
        )]
        assert (out / "timeline.txt").read_text() == "old timeline"
        if fmt != "txt":
            assert (out / "transcript.txt").read_text() == "old text"
        for name in expected:
            saved[name] = ((out / name).read_bytes(), (out / name).stat().st_ino)
        assert [r["speaker"] for r in json.loads(saved["transcript.json"][0])] == ["A", "B"]
        return _FakeFrameGeneration(out, owner.events)

    result = _invoke(owner, config, frames, frame_device=device)
    assert not _messages(capsys.readouterr().out, "ready")
    assert [s.speaker for s in result.transcript.segments] == ["A", "B"]
    assert (out / "transcript.json").is_file()
    assert len(saved) == len(expected)
    for name, item in saved.items():
        assert ((out / name).read_bytes(), (out / name).stat().st_ino) == item


def test_ready_while_cuda_decode_is_still_blocked(tmp_path, monkeypatch):
    from keyframe.stage_scheduler import GIB, GpuDeviceResources, GpuScheduler, RuntimeResources, StageScheduler
    out = tmp_path / "out"
    owner = _FakeSupervisor(out, [], effective_backend="faster-whisper")
    config = _preflight(runtime=LINUX, backend="faster-whisper", transcription_device="cuda",
                        diarization_device="cuda", fmt="txt")
    probe = lambda: RuntimeResources(16, 64 * GIB, gpu_devices=(
        GpuDeviceResources("cuda:0", 11 * GIB, 10 * GIB, "injected"),))
    flushed = threading.Event()
    original = sys.stdout

    class Watch:
        seen = False

        def write(self, data):
            if "[speech] ready " in data:
                assert json.loads((out / "transcript.json").read_bytes())[0]["speaker"] == "SPEAKER_00"
                assert (out / "transcript.txt").is_file()
                self.seen = True
            return original.write(data)

        def flush(self):
            if self.seen:
                flushed.set()
            original.flush()

    monkeypatch.setattr(sys, "stdout", Watch())

    def decode(cancel):
        assert flushed.wait(5), "merge was blocked by frame decode"
        assert not cancel.is_set()
        return 7

    def frames(decoded):
        assert decoded == 7 and flushed.is_set()
        return _FakeFrameGeneration(out, owner.events)

    result = run_supervised_full_pipeline(
        tmp_path / "fixture.mp4", out, config, supervisor=owner, frame_device="cuda",
        frame_decode_runner=decode, frame_runner=frames, scheduler=StageScheduler("auto", resource_probe=probe),
        gpu_scheduler=GpuScheduler("auto", resource_probe=probe),
    )
    assert result.timings["speech_publication"] > 0
    assert result.timings["merge"] == pytest.approx(0, abs=1e-6)


@pytest.mark.parametrize("retry", [False, True])
def test_parallel_speaker_completion_while_frames_running(tmp_path, capsys, retry, monkeypatch):
    out = tmp_path / "out"
    owner = _FakeSupervisor(out, [], fail_first_mps=retry)
    config = _preflight(diarization_device="mps" if retry else "cpu",
                        requested_diarization_device="auto")
    complete = threading.Event()
    original = transcript_cli._replace_final_output

    def replace(src, dest):
        original(src, dest)
        if dest == out / "transcript.json":
            complete.set()

    monkeypatch.setattr(transcript_cli, "_replace_final_output", replace)

    def frames():
        assert not complete.is_set()
        assert owner.diarization_attempts == (2 if retry else 1)
        owner.handles["diarization"].process.alive = False
        assert complete.wait(5), "did not publish during an admitted overlap"
        assert json.loads((out / "transcript.json").read_bytes())[0]["speaker"] == "SPEAKER_00"
        return _FakeFrameGeneration(out, owner.events)

    result = _invoke(owner, config, frames, frame_device="mps")
    assert result.diarization_fallback_used is retry
    assert len(_messages(capsys.readouterr().out, "ready")) == 1


@pytest.mark.parametrize("mode", ["empty", "disabled", "failed", "no_overlap", "missing_token"])
def test_speech_without_labels_is_explicit(tmp_path, capsys, mode):
    from dataclasses import replace
    out = tmp_path / "out"
    owner = _FakeSupervisor(
        out, [], segments=() if mode == "empty" else None,
        diarization_error=RuntimeError("failed") if mode == "failed" else None,
        diarization_rows=[tr.DiarizationRow(20, 21, "C")] if mode == "no_overlap" else None,
    )
    cfg = _preflight(diarization_device=None if mode in {"disabled", "missing_token"} else "mps",
                     speaker_detection=mode != "disabled")
    cfg = replace(cfg, missing_hf_token=(mode == "missing_token"))

    def frames():
        log = capsys.readouterr().out
        [message] = _messages(log, "ready")
        assert message["labeled"] == 0 and message["segments"] == int(mode != "empty")
        assert not (out / "diarization.json").exists()
        assert not any("speaker" in row for row in json.loads((out / "transcript.json").read_bytes()))
        return _FakeFrameGeneration(out, owner.events)

    _invoke(owner, cfg, frames, frame_device="mps")


def test_no_ready_on_publication_failure(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    owner = _FakeSupervisor(out, [])
    for suffix in ("txt", "json"):
        (out / f"transcript.{suffix}").write_text("prior")
    original = transcript_cli._replace_final_output

    def fail(src, dest):
        if dest == out / "transcript.json" and src.name.startswith("staged-"):
            raise OSError("injected")
        original(src, dest)

    monkeypatch.setattr(transcript_cli, "_replace_final_output", fail)
    with pytest.raises(transcript_cli.TranscriptOutputError, match="injected"):
        _invoke(owner, _preflight(fmt="txt", diarization_device="mps"),
                lambda: pytest.fail("should not run"), frame_device="mps")
    assert not _messages(capsys.readouterr().out, "ready")
    assert all((out / f"transcript.{k}").read_text() == "prior" for k in ("txt", "json"))


@pytest.mark.parametrize("exc", [OSError, KeyboardInterrupt])
def test_frame_failure_keeps_ready_speech_and_previous_visuals(tmp_path, capsys, exc):
    out = tmp_path / "out"
    owner = _FakeSupervisor(out, [])
    (out / "timeline.txt").write_text("previous")
    def fail():
        assert _messages(capsys.readouterr().out, "ready")
        raise exc("interrupted")

    with pytest.raises(FullPipelineFrameError if exc is OSError else exc):
        _invoke(owner, _preflight(diarization_device="mps"), fail, frame_device="mps")
    assert (out / "timeline.txt").read_text() == "previous"
    assert json.loads((out / "transcript.json").read_bytes())[0]["speaker"] == "SPEAKER_00"
    assert (out / "diarization.json").is_file()


def test_real_supervisor_parallel_promotion(tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    with StageSupervisor(out, run_id="fixture") as owner:
        arrived = owner.context.Event()
        release = owner.context.Event()
        monkeypatch.setattr(owner, "start_transcription", lambda *a, **k: _start_test_stage(owner))

        def start(*a, **k):
            return _start_test_stage(owner, stage="diarization", callback_observed=release)

        monkeypatch.setattr(owner, "start_diarization", start)
        real = transcript_cli._replace_final_output

        def replace(src, dest):
            real(src, dest)
            if dest == out / "transcript.json":
                arrived.set()

        monkeypatch.setattr(transcript_cli, "_replace_final_output", replace)

        def frames():
            assert not (out / "transcript.json").exists()
            release.set()
            assert arrived.wait(8)
            assert json.loads((out / "transcript.json").read_bytes())[0]["speaker"] == "SPEAKER_00"
            return _FakeFrameGeneration(out, [])

        _invoke(owner, _preflight(), frames, frame_device="mps")
    log = capsys.readouterr().out
    assert len(_messages(log, "ready")) == 1
    assert not list(out.glob("keyframe-run-*"))

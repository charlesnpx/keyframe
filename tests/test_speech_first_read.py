"""A second process verifies source pixels before the export is available."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


def test_early_read_and_direct_video_lookup(tmp_path, monkeypatch, capsys):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")):
        pytest.skip("needs FFmpeg")
    from PIL import Image
    from keyframe import cli, frames
    from keyframe.stage_supervisor import StageSupervisor
    from tests.test_export import _Clip, _Preloader
    from tests.test_full_pipeline import _preflight, LINUX
    from tests.test_stage_supervisor import _start_test_stage

    source = tmp_path / "source video.mkv"
    out = tmp_path / "new export"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "color=red:size=320x180:rate=10:duration=4",
        "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "4",
        "-c:v", "ffv1", "-c:a", "pcm_s16le", str(source),
    ], check=True)
    # Real spawned workers and validated checkpoints. Deterministic model stand-ins.
    config = _preflight(runtime=LINUX, backend="whisper", transcription_device="cpu",
                        diarization_device="cpu", policy="serial", fmt="txt")
    monkeypatch.setattr(cli, "_preflight_runtime",
                        lambda *a, **kw: cli._RuntimePreflight(config, frame_device="cpu"))
    monkeypatch.setattr(StageSupervisor, "start_transcription",
                        lambda owner, *a, **kw: _start_test_stage(owner))
    monkeypatch.setattr(StageSupervisor, "start_diarization",
                        lambda owner, *a, **kw: _start_test_stage(owner, stage="diarization"))
    monkeypatch.setattr(frames, "CLIPEncoder", _Clip)
    monkeypatch.setattr(frames, "ModelPreloader", lambda **kw: _Preloader())
    monkeypatch.setattr(frames, "read_text", lambda *a, **kw: [])
    run_decode = cli._run_decode_phase
    speech = {}

    def before_decode(*args, **kwargs):
        messages = [json.loads(line.removeprefix("[speech] ready "))
                    for line in capsys.readouterr().out.splitlines()
                    if line.startswith("[speech] ready ")]
        assert len(messages) == 1 and messages[0]["run_id"]
        assert not (out / "timeline.txt").exists() and not (out / "frames").exists()
        for name in messages[0]["files"]:
            speech[name] = (out / name).read_bytes()
        row, = json.loads(speech["transcript.json"])
        assert row["speaker"] == "SPEAKER_00" and row["text"] == "worker"
        result = subprocess.run([
            sys.executable, "-m", "keyframe.cli", "look", str(source),
            "--at", str(row["start"]), "--count", "6", "--json", "-o", str(tmp_path / "look"),
        ], cwd=Path(__file__).resolve().parents[1], check=True, capture_output=True)
        moments = json.loads(result.stdout)["frames"]
        assert [m["seconds"] for m in moments] == [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        for item in moments:
            with Image.open(item["path"]) as pixels:
                r, g, b = pixels.convert("RGB").getpixel((5, 5))
                assert r > 220 and g < 20 and b < 20
        return run_decode(*args, **kwargs)

    monkeypatch.setattr(cli, "_run_decode_phase", before_decode)
    monkeypatch.setattr(sys, "argv", ["keyframe", str(source), "-o", str(out), "--stage-concurrency", "serial"])
    cli.main()
    assert set(speech) == {"transcript.txt", "transcript.json"}
    assert all((out / name).read_bytes() == content for name, content in speech.items())
    timeline = (out / "timeline.txt").read_text(encoding="utf8")
    assert "SPEAKER_00" in timeline and "worker" in timeline and "F001" in timeline
    assert (out / "ocr.txt").exists() and (out / "frames/diagnostics/manifest.json").exists()

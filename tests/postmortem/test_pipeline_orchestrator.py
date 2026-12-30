from types import SimpleNamespace
from pathlib import Path


def _fake_result(output_dir):
    from keyframe.pipeline import KeyframeExtractionResult

    output_dir = Path(output_dir)
    return KeyframeExtractionResult(
        final=[{"path": str(output_dir / "F001_00-00-01.0.webp"), "caption": "frame"}],
        output_dir=output_dir,
        timeline_path=output_dir / "timeline.txt",
        manifest_path=output_dir / "diagnostics/manifest.json",
        manifest_metadata={},
        sampled_frame_count=4,
        candidate_count=1,
        final_frame_count=1,
    )


def _fake_record_result(output_dir):
    import json

    from PIL import Image
    from keyframe.pipeline import KeyframeExtractionResult
    from keyframe.pipeline.contracts import Candidate, Occurrence

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate = Candidate(
        0, 30, 1.0, "screen", (Occurrence(1.0, 1.0 + 1, 1.0, 0, "same_screen"),),
    )
    from keyframe.manifest import write_manifest
    from keyframe.timeline import write_indexes, frame_name
    filename = frame_name(1, candidate.timestamp)
    Image.new("RGB", (8, 8), (20, 40, 60)).save(output_dir / filename, lossless=True)
    info = {"generation": "fake", "source": "source.mp4", "duration": 4.0, "unsaved": []}
    manifest = write_manifest([candidate], output_dir, info)
    write_indexes(output_dir, Path("source.mp4"), 4.0, json.loads(manifest.read_text())["frames"])
    return KeyframeExtractionResult(
        final=(candidate,),
        output_dir=output_dir,
        timeline_path=output_dir / "timeline.txt",
        manifest_path=output_dir / "diagnostics/manifest.json",
        manifest_metadata={},
        sampled_frame_count=4,
        candidate_count=1,
        final_frame_count=1,
    )


def _stub_cli_preflight(monkeypatch, *, audio: bool = False, video: bool = True):
    from keyframe import frame_preflight, media_preflight
    import keyframe.full_pipeline as full_pipeline

    streams = []
    if video:
        streams.append(
            media_preflight.MediaStream(
                codec_type="video",
                codec_name="h264",
                width=16,
                height=16,
            )
        )
    if audio:
        streams.append(
            media_preflight.MediaStream(
                codec_type="audio",
                codec_name="aac",
                channels=1,
            )
        )
    monkeypatch.setattr(
        media_preflight,
        "probe_media",
        lambda _path: media_preflight.MediaProbeResult(tuple(streams)),
    )
    monkeypatch.setattr(
        frame_preflight,
        "preflight_frame_runtime",
        lambda: frame_preflight.FrameRuntimePlatform("Darwin", "arm64"),
    )
    monkeypatch.setattr(
        frame_preflight,
        "resolve_frame_execution_device",
        lambda _runtime: "cpu",
    )
    monkeypatch.setattr(full_pipeline, "resolve_frame_device", lambda _preflight: "cpu")


def test_cli_frames_only_delegates_to_shared_pipeline(tmp_path, monkeypatch):
    from keyframe import cli
    import keyframe.pipeline as pipeline

    video = tmp_path / "input.mp4"
    video.write_bytes(b"not a real video")
    out_dir = tmp_path / "out"
    calls = []

    def fake_extract(video_path, output_dir, config, **kwargs):
        calls.append((video_path, output_dir, config, kwargs))
        return _fake_record_result(output_dir)

    monkeypatch.setattr(pipeline, "extract_keyframes", fake_extract)
    _stub_cli_preflight(monkeypatch)

    cli.cmd_extract(SimpleNamespace(
        video=str(video),
        output=str(out_dir),
        transcript_only=False,
        frames_only=True,
        sample_interval=0.75,
        pass1_clusters=9,
        similarity_threshold=0.85,
        whisper_model="medium",
        transcript_format="txt",
    ))

    assert len(calls) == 1
    video_path, output_dir, config, kwargs = calls[0]
    assert video_path == video
    assert output_dir.name == "frames"
    assert output_dir.parent.name.startswith("keyframe-run-")
    assert kwargs["report_output_dir"] == out_dir / "frames"
    assert config.sample_interval == 0.75
    assert config.pass1_clusters == 9
    assert config.device == "cpu"
    assert (out_dir / "frames" / "F001_00-00-01.0.webp").exists()


def test_cli_transcript_manifest_rewrite_materializes_candidate_records(tmp_path, monkeypatch):
    from keyframe import cli
    import keyframe.pipeline as pipeline

    video = tmp_path / "input.mp4"
    video.write_bytes(b"not a real video")
    out_dir = tmp_path / "out"

    monkeypatch.setattr(
        pipeline,
        "extract_keyframes",
        lambda video_path, output_dir, config, **_kwargs: _fake_record_result(
            output_dir
        ),
    )
    monkeypatch.setattr(cli, "_preflight_transcript", lambda _args: object())
    _stub_cli_preflight(monkeypatch, audio=True)

    def fake_full_pipeline(video_path, output, args, _preflight, supervisor, **_kwargs):
        generation = cli._run_frame_generation(
            video_path,
            output,
            args,
            supervisor,
            frame_device="cpu",
        )
        generation.add_speech(
            [{"start": 0.0, "end": 2.0, "text": "hello"}]
        )
        return SimpleNamespace(frames=generation.promote())

    monkeypatch.setattr(cli, "_run_full_pipeline", fake_full_pipeline)

    cli.cmd_extract(SimpleNamespace(
        video=str(video),
        output=str(out_dir),
        transcript_only=False,
        frames_only=False,
        sample_interval=0.75,
        pass1_clusters=9,
        similarity_threshold=0.85,
        max_output_frames=None,
        verbose_trace=False,
        debug_qa_targets=None,
        whisper_model="medium",
        transcript_format="txt",
    ))

    import json

    manifest = json.loads((out_dir / "frames" / "diagnostics/manifest.json").read_text(encoding="utf-8"))
    assert manifest["frames"][0]["timestamp"] == 1.0
    assert manifest["frames"][0]["filename"] == "F001_00-00-01.0.webp"
    assert "hello" in (out_dir / "timeline.txt").read_text()


def test_cli_no_speaker_detection_passed_to_transcript(tmp_path, monkeypatch):
    from keyframe import cli

    video = tmp_path / "input.mp4"
    video.write_bytes(b"not a real video")
    out_dir = tmp_path / "out"
    calls = []

    def fake_run_transcript(_video, _output, preflight):
        calls.append(preflight)
        return SimpleNamespace(
            segments=[{"start": 0.0, "end": 2.0, "text": "hello"}],
            language="en",
        )

    monkeypatch.setattr(cli, "_run_transcript", fake_run_transcript)
    _stub_cli_preflight(monkeypatch, audio=True, video=False)

    cli.cmd_extract(SimpleNamespace(
        video=str(video),
        output=str(out_dir),
        transcript_only=True,
        frames_only=False,
        sample_interval=0.75,
        pass1_clusters=9,
        similarity_threshold=0.85,
        max_output_frames=None,
        verbose_trace=False,
        debug_qa_targets=None,
        whisper_model="medium",
        transcript_format="json",
        no_speaker_detection=True,
    ))

    assert calls[0].config.speaker_detection is False


def test_cli_frames_only_does_not_import_transcript(tmp_path, monkeypatch):
    import sys
    from keyframe import cli
    import keyframe.pipeline as pipeline

    video = tmp_path / "input.mp4"
    video.write_bytes(b"not a real video")
    out_dir = tmp_path / "out"

    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(
        pipeline,
        "extract_keyframes",
        lambda video_path, output_dir, config, **_kwargs: _fake_record_result(
            output_dir
        ),
    )
    monkeypatch.delitem(sys.modules, "keyframe.transcript", raising=False)
    _stub_cli_preflight(monkeypatch)

    cli.cmd_extract(SimpleNamespace(
        video=str(video),
        output=str(out_dir),
        transcript_only=False,
        frames_only=True,
        sample_interval=0.75,
        pass1_clusters=9,
        similarity_threshold=0.85,
        max_output_frames=None,
        verbose_trace=False,
        debug_qa_targets=None,
        whisper_model="medium",
        transcript_format="txt",
        no_speaker_detection=False,
    ))

    assert "keyframe.transcript" not in sys.modules

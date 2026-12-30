"""Frame acceleration depends on the Torch MPS probe, independently of MLX."""
import pytest

from keyframe import transcript
from keyframe.full_pipeline import resolve_frame_device
from keyframe.transcript_cli import preflight_transcript_run, TranscriptRunConfig


@pytest.mark.parametrize("major,backend", [(13, "whisper"), (14, "mlx")])
@pytest.mark.parametrize("mps,device", [(True, "mps"), (False, "cpu")])
@pytest.mark.parametrize("speech_enabled", [True, False])
def test_apple_clip_tracks_mps_independently_of_mlx(
    monkeypatch, major, backend, mps, device, speech_enabled
):
    probes = []

    def probe():
        probes.append("mps")
        return mps

    monkeypatch.setattr(transcript, "mps_is_available", probe)
    result = preflight_transcript_run(
        TranscriptRunConfig(speaker_detection=speech_enabled),
        runtime_platform=transcript.RuntimePlatform("Darwin", "arm64", major),
        environment={"HF_TOKEN": "fixture"},
        cuda_probe=lambda: pytest.fail("Mac should not probe CUDA"),
    )
    assert result.effective_backend == backend
    assert result.effective_diarization_device == (device if speech_enabled else None)
    assert bool(probes) == speech_enabled
    assert resolve_frame_device(result) == device
    assert probes == ["mps"]

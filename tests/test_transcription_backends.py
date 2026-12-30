import json
import subprocess
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import pytest
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

from keyframe import transcript


ROOT = Path(__file__).parents[1]
SUPPORTED_MAC = transcript.RuntimePlatform("Darwin", "arm64", 14, 23)
LINUX = transcript.RuntimePlatform("Linux", "x86_64", None, 6)


class FakeLocalEntryNotFoundError(Exception):
    pass


@pytest.mark.parametrize(
    ("runtime_platform", "supported"),
    [
        (transcript.RuntimePlatform("Darwin", "arm64", 14, 23), True),
        (transcript.RuntimePlatform("Darwin", "arm64", 26, 25), True),
        (transcript.RuntimePlatform("Darwin", "arm64", None, 23), True),
        (transcript.RuntimePlatform("Darwin", "arm64", 13, 22), False),
        (transcript.RuntimePlatform("Darwin", "x86_64", 15, 24), False),
        (transcript.RuntimePlatform("Linux", "aarch64", None, 6), False),
        (transcript.RuntimePlatform("Windows", "AMD64", None, 10), False),
    ],
)
def test_runtime_platform_limits_mlx_to_supported_apple_silicon(
    runtime_platform,
    supported,
):
    assert runtime_platform.supports_mlx_whisper is supported
    assert (
        transcript.resolve_transcription_backend(
            "auto",
            runtime_platform,
            cuda_probe=lambda: False,
        )
        == ("mlx" if supported else "whisper")
    )


def test_explicit_mlx_preflight_fails_before_import_or_download(monkeypatch, tmp_path):
    imported = []
    monkeypatch.setattr(
        transcript,
        "_load_mlx_runtime",
        lambda: imported.append(True) or pytest.fail("MLX must not be imported"),
    )

    with pytest.raises(transcript.UnsupportedTranscriptionBackendError):
        transcript._extract_with_mlx(
            tmp_path / "recording.mp4",
            "medium",
            transcript.RuntimePlatform("Linux", "x86_64", None, 6),
        )

    assert imported == []


def test_non_mlx_auto_backend_never_requests_mlx_weights(monkeypatch, tmp_path):
    calls = []
    video = tmp_path / "recording.mp4"
    monkeypatch.setattr(
        transcript,
        "_extract_with_mlx",
        lambda *_args, **_kwargs: pytest.fail("MLX must not run"),
    )
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda path, model: calls.append((path, model))
        or transcript.TranscriptionResult((), "en", {}),
    )

    result = transcript._extract_with_transcription_backend(
        video,
        "medium",
        "auto",
        transcript.RuntimePlatform("Windows", "AMD64", None, 10),
    )

    assert result.segments == ()
    assert result.language == "en"
    assert result.metadata == {}
    assert calls == [(video, "medium")]


def test_model_sizes_map_to_immutable_mlx_revisions():
    assert transcript.MLX_MODEL_SPECS == {
        "tiny": transcript.MLXModelSpec(
            "mlx-community/whisper-tiny-mlx",
            "6caf9c55601caafbe6508a8b0d216bdf4783c4e8",
        ),
        "base": transcript.MLXModelSpec(
            "mlx-community/whisper-base-mlx",
            "1e3e249fb8d01c655324bd6841b1deadffd6d04c",
        ),
        "small": transcript.MLXModelSpec(
            "mlx-community/whisper-small-mlx",
            "45f3915923c7a79a5a5b5a7d909d39aeb0e5630e",
        ),
        "medium": transcript.MLXModelSpec(
            "mlx-community/whisper-medium-mlx",
            "7fc08c4eac4c316526498f147dfdee6f6303f975",
        ),
        "large": transcript.MLXModelSpec(
            "mlx-community/whisper-large-mlx",
            "9310354911111f2406ead1478e0139d9c6ea3acc",
        ),
    }


def test_mlx_adapter_resolves_cached_pinned_snapshot_and_preserves_precision(
    monkeypatch,
    tmp_path,
    capsys,
):
    calls = []
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def snapshot_download(**kwargs):
        calls.append(("download", kwargs))
        return str(model_dir)

    def load_model(path, dtype):
        calls.append(("load", path, dtype))

    def transcribe_mlx(path, **kwargs):
        calls.append(("transcribe", path, kwargs))
        return {
            "language": "fr",
            "text": "ignored aggregate text",
            "segments": [
                {
                    "start": 0.123456789,
                    "end": 1.987654321,
                    "text": "  déjà vu  ",
                    "tokens": [1, 2, 3],
                    "words": [
                        {"word": " déjà", "start": 0.123456789, "end": 1.0},
                        {"word": " vu", "start": 1.0, "end": 1.987654321},
                    ],
                }
            ],
        }

    def reset_peak_memory():
        calls.append(("reset-peak-memory",))

    def get_peak_memory():
        calls.append(("get-peak-memory",))
        return 123456789

    runtime = transcript.MLXRuntime(
        snapshot_download=snapshot_download,
        load_model=load_model,
        transcribe=transcribe_mlx,
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=reset_peak_memory,
        get_peak_memory=get_peak_memory,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    result = transcript._extract_with_mlx(
        tmp_path / "recording.mp4",
        "medium",
        SUPPORTED_MAC,
    )

    spec = transcript.MLX_MODEL_SPECS["medium"]
    assert calls == [
        (
            "download",
            {
                "repo_id": spec.repository,
                "revision": spec.revision,
                "local_files_only": True,
            },
        ),
        ("reset-peak-memory",),
        ("load", str(model_dir), "float16"),
        (
            "transcribe",
            str(tmp_path / "recording.mp4"),
            {
                "path_or_hf_repo": str(model_dir),
                "verbose": False,
                "word_timestamps": True,
            },
        ),
        ("get-peak-memory",),
    ]
    assert result.language == "fr"
    assert result.segments == (
        transcript.TranscriptSegment(
            0.123456789, 1.987654321, "déjà vu", words=(
                transcript.TranscriptWord(" déjà", 0.123456789, 1.0),
                transcript.TranscriptWord(" vu", 1.0, 1.987654321),
            )
        ),
    )
    assert result.segments[0].to_dict() == {
        "start": 0.123456789,
        "end": 1.987654321,
        "text": "déjà vu",
    }
    assert result.metadata["model_repository"] == spec.repository
    assert result.metadata["model_revision"] == spec.revision
    assert result.metadata["model_resolution_source"] == "local-hit"
    assert 0 <= result.metadata["model_resolution_seconds"] < 1
    assert result.metadata["mlx_peak_memory_bytes"] == 123456789
    with pytest.raises(TypeError):
        result.metadata["model_resolution_source"] = "changed"
    output = capsys.readouterr().out
    assert "Importing MLX runtime" in output
    assert "Resolving cached MLX model" in output
    assert "downloading pinned snapshot" not in output
    assert output.index("Resolving cached MLX model") < output.index(
        "Loading MLX model"
    )
    assert output.index("Loading MLX model") < output.index("Transcribing with MLX")


def test_mlx_normalizer_clamps_overlapping_boundary_to_previous_end():
    time_precision = 2 * 160 / 16_000
    previous_end = 35 * time_precision
    next_start = 70 * 160 / 16_000
    assert previous_end > next_start

    segments, language = transcript._normalize_mlx_result(
        {
            "language": "en",
            "segments": [
                {"start": 0.0, "end": previous_end, "text": "first"},
                {"start": next_start, "end": 2.0, "text": "second"},
            ],
        }
    )

    assert language == "en"
    assert segments == (
        transcript.TranscriptSegment(0.0, previous_end, "first"),
        transcript.TranscriptSegment(previous_end, 2.0, "second"),
    )


def test_mlx_normalizer_clamps_material_overlap_when_timeline_advances():
    segments, _language = transcript._normalize_mlx_result(
        {
            "segments": [
                {"start": 0.0, "end": 2.0, "text": "first"},
                {"start": 1.5, "end": 3.0, "text": "second"},
            ],
        }
    )

    assert segments == (
        transcript.TranscriptSegment(0.0, 2.0, "first"),
        transcript.TranscriptSegment(2.0, 3.0, "second"),
    )


def test_mlx_normalizer_discards_exact_trailing_placeholder_and_checkpoints(
    tmp_path,
):
    raw_segments = [
        {
            "start": float(index * 4),
            "end": float((index + 1) * 4),
            "text": f"segment {index}",
        }
        for index in range(44)
    ]
    raw_segments.extend(
        [
            {"start": 176.0, "end": 184.3, "text": "final segment"},
            {"start": 184.3, "end": 184.3, "text": ""},
        ]
    )

    segments, language = transcript._normalize_mlx_result(
        {"language": "en", "segments": raw_segments}
    )

    assert language == "en"
    assert len(segments) == 45
    assert segments[-1] == transcript.TranscriptSegment(
        176.0,
        184.3,
        "final segment",
    )
    checkpoint = tmp_path / "transcript.raw.json"
    transcript.write_raw_transcript_checkpoint(segments, checkpoint)
    assert transcript.read_raw_transcript_checkpoint(checkpoint) == segments


@pytest.mark.parametrize("text", ["", "   "])
def test_inference_normalizer_discards_empty_positive_duration_rows(text):
    segments = transcript._normalize_inference_segments(
        [
            {"start": 0.0, "end": 1.0, "text": "first"},
            {"start": 1.0, "end": 2.0, "text": text},
            {"start": 2.0, "end": 3.0, "text": "second"},
        ],
        backend="test",
    )

    assert segments == (
        transcript.TranscriptSegment(0.0, 1.0, "first"),
        transcript.TranscriptSegment(2.0, 3.0, "second"),
    )


def test_inference_normalizer_rejects_nonempty_zero_duration_row():
    with pytest.raises(ValueError, match="invalid timestamps"):
        transcript._normalize_inference_segments(
            [{"start": 184.3, "end": 184.3, "text": "unexpected text"}],
            backend="test",
        )


@pytest.mark.parametrize(
    "row",
    [
        {"end": 1.0, "text": ""},
        {"start": 0.0, "text": ""},
        {"start": float("nan"), "end": 1.0, "text": ""},
        {"start": 0.0, "end": float("inf"), "text": ""},
        {"start": -1.0, "end": 1.0, "text": ""},
        {"start": 2.0, "end": 1.0, "text": ""},
    ],
)
def test_inference_normalizer_rejects_malformed_empty_rows(row):
    with pytest.raises(ValueError, match="invalid timestamps"):
        transcript._normalize_inference_segments([row], backend="test")


def test_mlx_normalizer_rejects_nonadvancing_overlap():
    with pytest.raises(ValueError, match="does not advance"):
        transcript._normalize_mlx_result(
            {
                "segments": [
                    {"start": 0.0, "end": 2.0, "text": "first"},
                    {"start": 1.0, "end": 1.5, "text": "second"},
                ],
            }
        )


def test_cpu_whisper_normalizer_clamps_overlap_before_checkpointing(
    monkeypatch,
    tmp_path,
):
    def transcribe(_video, *, verbose, word_timestamps):
        assert verbose is False
        assert word_timestamps is True
        return {
            "language": "en",
            "segments": [
                {
                    "start": 0.0, "end": 2.0, "text": "first",
                    "words": [{"word": "first", "start": 0.1, "end": 1.8}],
                },
                {"start": 1.5, "end": 3.0, "text": "second"},
            ],
        }

    model = SimpleNamespace(transcribe=transcribe)
    monkeypatch.setitem(
        sys.modules,
        "whisper",
        SimpleNamespace(load_model=lambda _name: model),
    )

    result = transcript._extract_with_whisper(tmp_path / "recording.mp4", "tiny")

    assert result.segments == (
        transcript.TranscriptSegment(
            0.0, 2.0, "first", words=(transcript.TranscriptWord("first", 0.1, 1.8),)
        ),
        transcript.TranscriptSegment(2.0, 3.0, "second"),
    )
    checkpoint = tmp_path / "transcript.raw.json"
    transcript.write_raw_transcript_checkpoint(result.segments, checkpoint)
    assert transcript.read_raw_transcript_checkpoint(checkpoint) == result.segments


def test_mlx_cache_miss_permits_one_online_resolution(monkeypatch, tmp_path, capsys):
    calls = []
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        if kwargs.get("local_files_only"):
            raise FakeLocalEntryNotFoundError("not cached")
        return str(model_dir)

    runtime = transcript.MLXRuntime(
        snapshot_download=snapshot_download,
        load_model=lambda *_args: None,
        transcribe=lambda *_args, **_kwargs: {"segments": [], "language": "en"},
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 0,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    result = transcript._extract_with_mlx(
        tmp_path / "recording.mp4",
        "medium",
        SUPPORTED_MAC,
    )

    spec = transcript.MLX_MODEL_SPECS["medium"]
    assert calls == [
        {
            "repo_id": spec.repository,
            "revision": spec.revision,
            "local_files_only": True,
        },
        {"repo_id": spec.repository, "revision": spec.revision},
    ]
    assert result.metadata["model_resolution_source"] == "downloaded"
    assert 0 <= result.metadata["model_resolution_seconds"] < 1
    output = capsys.readouterr().out
    assert output.index("Resolving cached MLX model") < output.index(
        "downloading pinned snapshot"
    )


@pytest.mark.parametrize("failure", [PermissionError("denied"), OSError("broken cache")])
def test_mlx_local_resolution_failures_do_not_retry_online(
    monkeypatch,
    tmp_path,
    failure,
):
    calls = []

    def snapshot_download(**kwargs):
        calls.append(kwargs)
        raise failure

    runtime = transcript.MLXRuntime(
        snapshot_download=snapshot_download,
        load_model=lambda *_args: pytest.fail("invalid snapshots must not load"),
        transcribe=lambda *_args, **_kwargs: pytest.fail("invalid snapshots must not run"),
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 0,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    with pytest.raises(transcript.MLXModelAcquisitionError) as raised:
        transcript._extract_with_mlx(
            tmp_path / "recording.mp4",
            "medium",
            SUPPORTED_MAC,
        )

    assert raised.value.__cause__ is failure
    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True


@pytest.mark.parametrize("resolved_kind", ["none", "missing", "file"])
def test_mlx_rejects_malformed_or_non_directory_snapshot_paths(
    monkeypatch,
    tmp_path,
    resolved_kind,
):
    if resolved_kind == "none":
        resolved = None
    elif resolved_kind == "missing":
        resolved = tmp_path / "missing"
    else:
        resolved = tmp_path / "model-file"
        resolved.write_text("not a model directory", encoding="utf-8")
    calls = []
    runtime = transcript.MLXRuntime(
        snapshot_download=lambda **kwargs: calls.append(kwargs) or resolved,
        load_model=lambda *_args: pytest.fail("invalid snapshots must not load"),
        transcribe=lambda *_args, **_kwargs: pytest.fail("invalid snapshots must not run"),
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 0,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    with pytest.raises(transcript.MLXModelAcquisitionError):
        transcript._extract_with_mlx(
            tmp_path / "recording.mp4",
            "medium",
            SUPPORTED_MAC,
        )

    assert len(calls) == 1
    assert calls[0]["local_files_only"] is True


@pytest.mark.parametrize(
    ("failing_stage", "expected_error"),
    [
        ("acquire", transcript.MLXModelAcquisitionError),
        ("reset", transcript.MLXModelLoadError),
        ("load", transcript.MLXModelLoadError),
        ("infer", transcript.MLXInferenceError),
        ("normalize", transcript.MLXInferenceError),
        ("peak", transcript.MLXInferenceError),
    ],
)
def test_mlx_failures_are_typed_and_auto_fallback_eligible(
    monkeypatch,
    tmp_path,
    failing_stage,
    expected_error,
):
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    def fail_if(stage, value):
        if failing_stage == stage:
            raise RuntimeError(stage)
        return value

    runtime = transcript.MLXRuntime(
        snapshot_download=lambda **_kwargs: fail_if("acquire", str(model_dir)),
        load_model=lambda *_args: fail_if("load", None),
        transcribe=lambda *_args, **_kwargs: fail_if(
            "infer",
            {"segments": "malformed"} if failing_stage == "normalize" else {"segments": []},
        ),
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: fail_if("reset", None),
        get_peak_memory=lambda: fail_if("peak", 0),
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    with pytest.raises(expected_error) as error:
        transcript._extract_with_mlx(tmp_path / "recording.mp4", "tiny", SUPPORTED_MAC)

    assert transcript.is_auto_fallback_eligible(error.value)


def test_import_failure_is_typed_and_auto_fallback_eligible(monkeypatch, tmp_path):
    error = transcript.MLXImportError("missing")
    monkeypatch.setattr(
        transcript,
        "_load_mlx_runtime",
        lambda: (_ for _ in ()).throw(error),
    )

    with pytest.raises(transcript.MLXImportError) as raised:
        transcript._extract_with_mlx(tmp_path / "recording.mp4", "tiny", SUPPORTED_MAC)

    assert raised.value is error
    assert transcript.is_auto_fallback_eligible(raised.value)


def test_mlx_catastrophic_repetition_is_typed_and_fallback_eligible(
    monkeypatch,
    tmp_path,
):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    runtime = transcript.MLXRuntime(
        snapshot_download=lambda **_kwargs: str(model_dir),
        load_model=lambda *_args: None,
        transcribe=lambda *_args, **_kwargs: {
            "segments": [
                {
                    "start": float(index),
                    "end": float(index + 1),
                    "text": "alpha beta gamma delta epsilon",
                }
                for index in range(30)
            ],
            "language": "en",
        },
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 0,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    with pytest.raises(transcript.MLXTranscriptValidationError) as raised:
        transcript._extract_with_mlx(tmp_path / "recording.mp4", "tiny", SUPPORTED_MAC)

    assert transcript.is_auto_fallback_eligible(raised.value)


def test_cancellation_and_output_failures_are_not_auto_fallback_eligible(
    monkeypatch,
    tmp_path,
):
    cancelled = transcript.TranscriptionCancelled("stop")
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    runtime = transcript.MLXRuntime(
        snapshot_download=lambda **_kwargs: str(model_dir),
        load_model=lambda *_args: None,
        transcribe=lambda *_args, **_kwargs: (_ for _ in ()).throw(cancelled),
        float16="float16",
        local_entry_not_found_error=FakeLocalEntryNotFoundError,
        reset_peak_memory=lambda: None,
        get_peak_memory=lambda: 0,
    )
    monkeypatch.setattr(transcript, "_load_mlx_runtime", lambda: runtime)

    with pytest.raises(transcript.TranscriptionCancelled) as raised:
        transcript._extract_with_mlx(tmp_path / "recording.mp4", "tiny", SUPPORTED_MAC)

    assert raised.value is cancelled
    assert not transcript.is_auto_fallback_eligible(raised.value)
    assert not transcript.is_auto_fallback_eligible(
        transcript.TranscriptOutputError("disk full")
    )
    assert not transcript.is_auto_fallback_eligible(KeyboardInterrupt())


def test_requested_and_effective_backend_are_logged(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(transcript, "probe_cuda_available", lambda: False)
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: transcript.TranscriptionResult((), "en", {}),
    )

    transcript._extract_with_transcription_backend(
        tmp_path / "recording.mp4",
        "small",
        "auto",
        transcript.RuntimePlatform("Linux", "x86_64", None, 6),
    )

    assert "requested=auto, effective=whisper" in capsys.readouterr().out


def _project_dependencies():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    return project["dependencies"]


def test_shared_dependency_contract_is_exact():
    dependencies = set(_project_dependencies())
    assert {
        "torch~=2.8.0",
        "torchaudio~=2.8.0",
        "torchvision~=0.23.0",
        "whisperx==3.8.6",
        "huggingface-hub>=0.34,<1",
        "transformers>=4.50,<5",
    } <= dependencies


@pytest.mark.parametrize(
    ("sys_platform", "platform_system", "platform_machine", "platform_release", "selected"),
    [
        ("darwin", "Darwin", "arm64", "23.0.0", True),
        ("darwin", "Darwin", "arm64", "22.6.0", False),
        ("darwin", "Darwin", "x86_64", "24.0.0", False),
        ("linux", "Linux", "x86_64", "6.12.0", False),
        ("win32", "Windows", "AMD64", "10", False),
    ],
)
def test_mlx_dependency_markers_select_only_supported_darwin_arm64(
    sys_platform,
    platform_system,
    platform_machine,
    platform_release,
    selected,
):
    requirements = {
        canonicalize_name(requirement.name): requirement
        for requirement in map(Requirement, _project_dependencies())
    }
    environment = default_environment()
    environment.update(
        {
            "sys_platform": sys_platform,
            "platform_system": platform_system,
            "platform_machine": platform_machine,
            "platform_release": platform_release,
        }
    )

    for dependency in ("mlx", "mlx-whisper"):
        requirement = requirements[dependency]
        assert requirement.marker is not None
        assert requirement.marker.evaluate(environment) is selected


def test_benchmark_baseline_tracks_revisions_timings_quality_and_thresholds():
    baseline = json.loads(
        (ROOT / "tests/fixtures/transcription-benchmark-baseline.json").read_text(
            encoding="utf-8"
        )
    )

    assert baseline["recording"]["duration_seconds"] == 988.75
    assert baseline["model"]["mlx_revision"] == transcript.MLX_MODEL_SPECS["medium"].revision
    assert baseline["runs"]["whisper_cpu_fp32"]["wall_time_seconds"] == 225.43
    assert baseline["runs"]["mlx_whisper"]["wall_time_seconds"] == 75.38
    assert baseline["runs"]["mlx_whisper"]["normalized_word_agreement_vs_cpu"] == 0.99443
    assert baseline["quality_thresholds"]["minimum_normalized_word_agreement_vs_cpu"] == 0.99
    assert baseline["quality_thresholds"]["require_no_long_form_collapse"] is True


@pytest.mark.parametrize(
    ("runtime_platform", "cuda_available", "faster_whisper_available", "expected"),
    [
        (SUPPORTED_MAC, True, True, "mlx"),
        (SUPPORTED_MAC, False, False, "mlx"),
        (LINUX, True, True, "faster-whisper"),
        (LINUX, False, True, "whisper"),
        (LINUX, True, False, "whisper"),
        (LINUX, False, False, "whisper"),
        (transcript.RuntimePlatform("Windows", "AMD64", None, 10), True, True, "whisper"),
        (transcript.RuntimePlatform("Darwin", "x86_64", 15, 24), True, True, "whisper"),
    ],
)
def test_auto_backend_resolution_selects_mlx_faster_whisper_or_whisper(
    runtime_platform,
    cuda_available,
    faster_whisper_available,
    expected,
):
    resolved = transcript.resolve_transcription_backend(
        "auto",
        runtime_platform,
        cuda_probe=lambda: cuda_available,
        faster_whisper_probe=lambda: faster_whisper_available,
    )
    assert resolved == expected


def test_probe_cuda_available_uses_nvidia_smi_without_importing_torch(monkeypatch):
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setitem(sys.modules, "torch", None)

    captured = []

    def fake_run(cmd, **kwargs):
        captured.append((cmd, kwargs))
        return subprocess.CompletedProcess(
            cmd,
            0,
            stdout="0, GPU-11111111-2222-3333-4444-555555555555, NVIDIA GeForce RTX 2080 Ti, 7.5\n",
            stderr="",
        )

    monkeypatch.setattr(subprocess, "run", fake_run)

    assert transcript.probe_cuda_available(environ={}) is True
    assert captured[0][0][0] == "nvidia-smi"
    assert transcript.probe_cuda_available(environ={"CUDA_VISIBLE_DEVICES": ""}) is False
    assert transcript.probe_cuda_available(environ={"CUDA_VISIBLE_DEVICES": "-1"}) is False
    assert transcript.probe_cuda_available(environ={"CUDA_VISIBLE_DEVICES": "1"}) is False
    assert transcript.probe_cuda_available(environ={"CUDA_VISIBLE_DEVICES": "0"}) is True


def test_explicit_faster_whisper_rejects_unsupported_platform_without_importing_av(
    monkeypatch,
    tmp_path,
):
    monkeypatch.delitem(sys.modules, "av", raising=False)
    monkeypatch.delitem(sys.modules, "faster_whisper", raising=False)
    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: pytest.fail("faster_whisper must not be imported on Darwin"),
    )

    with pytest.raises(
        transcript.UnsupportedTranscriptionBackendError,
        match="Linux with an available CUDA GPU",
    ):
        transcript._extract_with_faster_whisper(
            tmp_path / "recording.mp4",
            "medium",
            SUPPORTED_MAC,
        )

    assert "av" not in sys.modules
    assert "faster_whisper" not in sys.modules


def test_explicit_faster_whisper_rejects_missing_package_or_missing_cuda():
    with pytest.raises(
        transcript.UnsupportedTranscriptionBackendError,
        match="faster_whisper",
    ):
        transcript.resolve_transcription_backend(
            "faster-whisper",
            LINUX,
            cuda_probe=lambda: True,
            faster_whisper_probe=lambda: False,
        )

    with pytest.raises(
        transcript.UnsupportedTranscriptionBackendError,
        match="CUDA",
    ):
        transcript.resolve_transcription_backend(
            "faster-whisper",
            LINUX,
            cuda_probe=lambda: False,
            faster_whisper_probe=lambda: True,
        )


def test_faster_whisper_uses_fp16_accuracy_parameters_and_checkpoint_schema_parity(
    monkeypatch,
    tmp_path,
    capsys,
):
    import numpy as np

    init_calls = []
    decode_calls = []
    pipeline_models = []
    transcribe_calls = []
    decoded_audio = np.array([0.0, 0.25, -0.5], dtype=np.float32)

    class FakeWhisperModel:
        def __init__(self, model_name, **kwargs):
            init_calls.append((model_name, kwargs))

        def transcribe(self, _audio, **_kwargs):
            pytest.fail("unbatched transcribe should not run when batched succeeds")

    class FakeBatchedPipeline:
        def __init__(self, model):
            pipeline_models.append(model)

        def transcribe(self, audio, **kwargs):
            transcribe_calls.append((audio, kwargs))

            def _segments():
                yield SimpleNamespace(
                    start=0.0, end=2.0, text="  Hello world  ",
                    words=[
                        SimpleNamespace(word=" Hello", start=0.0, end=0.9, probability=.85),
                        SimpleNamespace(word=" world", start=0.9, end=2.0, probability=.95),
                    ],
                )
                yield SimpleNamespace(start=1.75, end=3.5, text="second line")
                yield SimpleNamespace(start=3.5, end=3.5, text="   ")

            return _segments(), SimpleNamespace(language="en")

    monkeypatch.setattr(transcript, "probe_cuda_available", lambda: True)
    monkeypatch.setattr(transcript, "faster_whisper_is_available", lambda: True)
    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel, FakeBatchedPipeline),
    )
    monkeypatch.setattr(
        transcript,
        "_load_audio_for_faster_whisper",
        lambda path: (decode_calls.append(path), decoded_audio)[1],
    )
    expected_clips = [{"start": 0.0, "end": 3.5}]
    monkeypatch.setattr(
        transcript,
        "_build_faster_whisper_clip_timestamps",
        lambda _audio: expected_clips,
    )

    video = tmp_path / "recording.mp4"
    result = transcript._extract_with_transcription_backend(
        video,
        "medium",
        "auto",
        LINUX,
    )

    assert init_calls == [
        ("medium", {"device": "cuda", "compute_type": "float16"}),
    ]
    assert len(pipeline_models) == 1
    assert isinstance(pipeline_models[0], FakeWhisperModel)
    assert decode_calls == [video]
    assert len(transcribe_calls) == 1
    received_audio, received_kwargs = transcribe_calls[0]
    assert isinstance(received_audio, np.ndarray)
    assert received_audio.dtype == np.float32
    assert np.array_equal(received_audio, decoded_audio)
    assert received_kwargs == {
        "batch_size": 16,
        "beam_size": 5,
        "vad_filter": False,
        "clip_timestamps": expected_clips,
        "chunk_length": 15,
        "without_timestamps": True,
        "word_timestamps": True,
    }
    assert result.language == "en"
    assert result.metadata["device"] == "cuda"
    assert result.metadata["compute_type"] == "float16"
    assert result.metadata["batch_size"] == 16
    assert result.segments == (
        transcript.TranscriptSegment(
            0.0, 2.0, "Hello world", words=(
                transcript.TranscriptWord(" Hello", 0.0, 0.9),
                transcript.TranscriptWord(" world", 0.9, 2.0),
            )
        ),
        transcript.TranscriptSegment(2.0, 3.5, "second line"),
    )
    assert "requested=auto, effective=faster-whisper" in capsys.readouterr().out

    checkpoint = tmp_path / "transcript.raw.json"
    transcript.write_raw_transcript_checkpoint(result.segments, checkpoint)
    raw_payload = json.loads(checkpoint.read_text(encoding="utf-8"))
    assert raw_payload == [
        {
            "start": 0.0, "end": 2.0, "text": "Hello world",
            "words": [
                {"word": " Hello", "start": 0.0, "end": 0.9},
                {"word": " world", "start": 0.9, "end": 2.0},
            ],
        },
        {"start": 2.0, "end": 3.5, "text": "second line", "words": []},
    ]
    assert transcript.read_raw_transcript_checkpoint(checkpoint) == result.segments


def test_load_audio_for_faster_whisper_decodes_16khz_mono_float32_and_surfaces_ffmpeg_errors(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    video = tmp_path / "clip.mp4"
    pcm = np.array([0, 16384, -32768], dtype=np.int16).tobytes()
    recorded_cmds = []

    def fake_run(cmd, *, capture_output, check):
        assert capture_output is True
        assert check is True
        recorded_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout=pcm, stderr=b"")

    monkeypatch.setattr(transcript.subprocess, "run", fake_run)
    audio = transcript._load_audio_for_faster_whisper(video)
    assert recorded_cmds == [
        [
            "ffmpeg",
            "-nostdin",
            "-threads",
            "0",
            "-i",
            str(video),
            "-f",
            "s16le",
            "-ac",
            "1",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "16000",
            "-",
        ]
    ]
    assert audio.dtype == np.float32
    assert np.allclose(audio, np.array([0.0, 0.5, -1.0], dtype=np.float32))

    def fake_run_fail(cmd, *, capture_output, check):
        raise subprocess.CalledProcessError(1, cmd, stderr=b"Invalid data found")

    monkeypatch.setattr(transcript.subprocess, "run", fake_run_fail)
    with pytest.raises(RuntimeError, match="Invalid data found"):
        transcript._load_audio_for_faster_whisper(video)


@pytest.mark.parametrize(
    ("failing_stage", "expected_message"),
    [
        ("import", "could not be imported"),
        ("acquire", "failed to load"),
        ("load", "failed to load"),
        ("decode", "inference failed"),
        ("infer", "inference failed"),
        ("stream", "inference failed"),
        ("malformed", "inference failed"),
        ("malformed-segments", "inference failed"),
        ("repetition", "failed validation"),
    ],
)
def test_faster_whisper_failures_are_typed_and_auto_fallback_eligible(
    monkeypatch,
    tmp_path,
    failing_stage,
    expected_message,
):
    import numpy as np

    batched_attempts = []
    unbatched_called = False
    if failing_stage == "import":
        monkeypatch.setattr(
            transcript,
            "_load_faster_whisper_classes",
            lambda: (_ for _ in ()).throw(
                transcript.FasterWhisperBackendError(
                    "the faster-whisper runtime could not be imported"
                )
            ),
        )
    else:
        class FakeWhisperModel:
            def __init__(self, _model_name, **_kwargs):
                if failing_stage == "acquire":
                    raise ConnectionError("failed to download model from huggingface")
                if failing_stage == "load":
                    raise RuntimeError("CUDA failed with error out of memory")

            def transcribe(self, _audio, **_kwargs):
                nonlocal unbatched_called
                unbatched_called = True
                raise RuntimeError("unexpected unbatched fallback")

        class FakeBatchedPipeline:
            def __init__(self, _model):
                pass

            def transcribe(self, _audio, **kwargs):
                batched_attempts.append(kwargs["batch_size"])
                if failing_stage == "infer":
                    raise RuntimeError("CTranslate2 CUDA compute failure")
                if failing_stage == "stream":
                    def _boom():
                        yield SimpleNamespace(start=0.0, end=1.0, text="ok")
                        raise RuntimeError("CUDA illegal memory access")
                    return _boom(), SimpleNamespace(language="en")
                if failing_stage == "malformed":
                    return "not-a-pair"
                if failing_stage == "malformed-segments":
                    return {"start": 0.0}, SimpleNamespace(language="en")
                if failing_stage == "repetition":
                    segs = [
                        SimpleNamespace(
                            start=float(i),
                            end=float(i + 1),
                            text="alpha beta gamma delta epsilon",
                        )
                        for i in range(30)
                    ]
                    return iter(segs), SimpleNamespace(language="en")
                return iter(()), SimpleNamespace(language="en")

        monkeypatch.setattr(
            transcript,
            "_load_faster_whisper_classes",
            lambda: (FakeWhisperModel, FakeBatchedPipeline),
        )
        if failing_stage == "decode":
            monkeypatch.setattr(
                transcript,
                "_load_audio_for_faster_whisper",
                lambda _path: (_ for _ in ()).throw(
                    RuntimeError("ffmpeg failed to decode audio")
                ),
            )
        else:
            monkeypatch.setattr(
                transcript,
                "_load_audio_for_faster_whisper",
                lambda _path: np.zeros(16, dtype=np.float32),
            )
            monkeypatch.setattr(
                transcript,
                "_build_faster_whisper_clip_timestamps",
                lambda _audio: [{"start": 0.0, "end": 5.0}],
            )

    with pytest.raises(
        transcript.FasterWhisperBackendError,
        match=expected_message,
    ) as raised:
        transcript._extract_with_faster_whisper(
            tmp_path / "recording.mp4",
            "tiny",
            LINUX,
        )

    assert transcript.is_auto_fallback_eligible(raised.value)
    assert not unbatched_called
    if failing_stage in {"infer", "stream", "malformed", "malformed-segments", "repetition"}:
        assert batched_attempts == [16]


def test_faster_whisper_cancellation_is_not_auto_fallback_eligible(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    cancelled = transcript.TranscriptionCancelled("stop")

    class FakeWhisperModel:
        def __init__(self, _model_name, **_kwargs):
            pass

    class FakeBatchedPipeline:
        def __init__(self, _model):
            pass

        def transcribe(self, _audio, **_kwargs):
            raise cancelled

    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel, FakeBatchedPipeline),
    )
    monkeypatch.setattr(
        transcript,
        "_load_audio_for_faster_whisper",
        lambda _path: np.zeros(16, dtype=np.float32),
    )
    monkeypatch.setattr(
        transcript,
        "_build_faster_whisper_clip_timestamps",
        lambda _audio: [{"start": 0.0, "end": 1.0}],
    )

    with pytest.raises(transcript.TranscriptionCancelled) as raised:
        transcript._extract_with_faster_whisper(
            tmp_path / "recording.mp4",
            "tiny",
            LINUX,
        )

    assert raised.value is cancelled
    assert not transcript.is_auto_fallback_eligible(raised.value)


def test_faster_whisper_batched_oom_backs_off_to_smaller_batch_and_unbatched(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    audio_samples = np.zeros(16, dtype=np.float32)
    monkeypatch.setattr(
        transcript,
        "_load_audio_for_faster_whisper",
        lambda _path: audio_samples,
    )
    vad_calls = []
    monkeypatch.setattr(
        transcript,
        "_build_faster_whisper_clip_timestamps",
        lambda _audio: (vad_calls.append(1), [{"start": 0.0, "end": 2.0}])[1],
    )

    # 1. Mid-stream CUDA OOM at batch_size=16 steps down to batch_size=8.
    attempted_batches = []

    class FakeWhisperModel1:
        def __init__(self, _model_name, **_kwargs):
            pass

        def transcribe(self, _audio, **_kwargs):
            pytest.fail("unbatched fallback should not run when batch_size=8 succeeds")

    class FakeBatchedOom16:
        def __init__(self, _model):
            pass

        def transcribe(self, _audio, **kwargs):
            assert kwargs["word_timestamps"] and not getattr(self, "used", False)
            self.used = True
            attempted_batches.append(kwargs["batch_size"])
            if kwargs["batch_size"] == 16:
                def _oom_midstream():
                    yield SimpleNamespace(start=0.0, end=1.0, text="partial")
                    raise RuntimeError("CUDA failed with error out of memory")
                return _oom_midstream(), SimpleNamespace(language="en")
            return (
                iter([SimpleNamespace(start=0.0, end=2.0, text="recovered at 8")]),
                SimpleNamespace(language="en"),
            )

    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel1, FakeBatchedOom16),
    )
    res_8 = transcript._extract_with_faster_whisper(tmp_path / "a.mp4", "medium", LINUX)
    assert attempted_batches == [16, 8]
    assert len(vad_calls) == 1
    assert res_8.metadata["batch_size"] == 8
    assert res_8.segments == (transcript.TranscriptSegment(0.0, 2.0, "recovered at 8"),)

    # 2. CUDA OOM across all batched sizes (16, 8, 4) falls back to unbatched transcribe.
    all_oom_batches = []
    unbatched_kwargs = []

    class FakeWhisperModel2:
        def __init__(self, _model_name, **_kwargs):
            pass

        def transcribe(self, _audio, **kwargs):
            unbatched_kwargs.append(kwargs)
            return (
                iter([SimpleNamespace(
                    start=0.0, end=2.0, text="recovered unbatched",
                    words=[
                        SimpleNamespace(word="recovered", start=0, end=1),
                        SimpleNamespace(word=" unbatched", start=1, end=2),
                    ],
                )]),
                SimpleNamespace(language="en"),
            )

    class FakeBatchedAlwaysOom:
        def __init__(self, _model):
            pass

        def transcribe(self, _audio, **kwargs):
            all_oom_batches.append(kwargs["batch_size"])
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel2, FakeBatchedAlwaysOom),
    )
    res_1 = transcript._extract_with_faster_whisper(tmp_path / "b.mp4", "medium", LINUX)
    assert all_oom_batches == [16, 8, 4]
    assert unbatched_kwargs == [
        {
            "beam_size": 5,
            "vad_filter": False,
            "word_timestamps": True,
            "condition_on_previous_text": True,
        }
    ]
    assert res_1.metadata["batch_size"] == 1
    assert res_1.segments == (
        transcript.TranscriptSegment(
            0.0, 2.0, "recovered unbatched", words=(
                transcript.TranscriptWord("recovered", 0.0, 1.0),
                transcript.TranscriptWord(" unbatched", 1.0, 2.0),
            )
        ),
    )

    # 3. Missing BatchedInferencePipeline runs unbatched directly.
    unbatched_kwargs.clear()
    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel2, None),
    )
    res_none = transcript._extract_with_faster_whisper(tmp_path / "c.mp4", "medium", LINUX)
    assert len(unbatched_kwargs) == 1
    assert res_none.metadata["batch_size"] == 1

    # 4. OOM across all batched sizes AND unbatched fallback raises FasterWhisperBackendError.
    class FakeWhisperModelOom:
        def __init__(self, _model_name, **_kwargs):
            pass

        def transcribe(self, _audio, **_kwargs):
            raise RuntimeError("CUDA out of memory")

    all_oom_batches.clear()
    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModelOom, FakeBatchedAlwaysOom),
    )
    with pytest.raises(transcript.FasterWhisperBackendError, match="inference failed") as oom_exc:
        transcript._extract_with_faster_whisper(tmp_path / "d.mp4", "medium", LINUX)
    assert all_oom_batches == [16, 8, 4]
    assert transcript.is_auto_fallback_eligible(oom_exc.value)


def test_faster_whisper_batched_materialization_sanitizes_zero_duration_and_overshoot(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    class FakeWhisperModel:
        def __init__(self, _model_name, **_kwargs):
            pass

    class FakeBatchedEdgeSegments:
        def __init__(self, _model):
            pass

        def transcribe(self, _audio, **_kwargs):
            return (
                iter([
                    SimpleNamespace(start=20.0, end=32.0, text="chunk zero"),
                    SimpleNamespace(start=30.0, end=30.0, text="zero duration artifact"),
                    SimpleNamespace(start=30.0, end=31.5, text="chunk one"),
                ]),
                SimpleNamespace(language="en"),
            )

    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel, FakeBatchedEdgeSegments),
    )
    monkeypatch.setattr(
        transcript,
        "_load_audio_for_faster_whisper",
        lambda _path: np.zeros(16, dtype=np.float32),
    )
    monkeypatch.setattr(
        transcript,
        "_build_faster_whisper_clip_timestamps",
        lambda _audio: [{"start": 20.0, "end": 32.0}],
    )

    result = transcript._extract_with_faster_whisper(tmp_path / "e.mp4", "medium", LINUX)
    assert result.segments == (
        transcript.TranscriptSegment(20.0, 30.0, "chunk zero"),
        transcript.TranscriptSegment(30.0, 31.5, "chunk one"),
    )

    # Malformed empty or negative zero-duration rows must still fail validation.
    for bad_row in (
        SimpleNamespace(start=float("nan"), end=1.0, text=""),
        SimpleNamespace(start=2.0, end=1.0, text="   "),
        SimpleNamespace(start=-1.0, end=-1.0, text="bad"),
    ):
        class FakeBadRowPipeline:
            def __init__(self, _model):
                pass

            def transcribe(self, _audio, **_kwargs):
                return iter([bad_row]), SimpleNamespace(language="en")

        monkeypatch.setattr(
            transcript,
            "_load_faster_whisper_classes",
            lambda: (FakeWhisperModel, FakeBadRowPipeline),
        )
        with pytest.raises(transcript.FasterWhisperBackendError) as bad_exc:
            transcript._extract_with_faster_whisper(tmp_path / "bad.mp4", "medium", LINUX)
        assert isinstance(bad_exc.value.__cause__, ValueError)
        assert "invalid timestamps" in str(bad_exc.value.__cause__)

    # Empty VAD clips return empty transcript without calling pipeline.transcribe.
    monkeypatch.setattr(
        transcript,
        "_build_faster_whisper_clip_timestamps",
        lambda _audio: [],
    )
    class FakeNoCallPipeline:
        def __init__(self, _model):
            pytest.fail("pipeline must not be constructed when VAD finds no speech")

    monkeypatch.setattr(
        transcript,
        "_load_faster_whisper_classes",
        lambda: (FakeWhisperModel, FakeNoCallPipeline),
    )
    silent = transcript._extract_with_faster_whisper(tmp_path / "silent.mp4", "medium", LINUX)
    assert silent.segments == ()
    assert silent.language == "unknown"

    # _load_faster_whisper_classes degrades gracefully when BatchedInferencePipeline is missing.
    monkeypatch.undo()
    fake_mod = SimpleNamespace(WhisperModel=FakeWhisperModel, BatchedInferencePipeline="not-callable")
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_mod)
    wm, bp = transcript._load_faster_whisper_classes()
    assert wm is FakeWhisperModel
    assert bp is None


def test_build_faster_whisper_clip_timestamps_preserves_long_silences(monkeypatch):
    import numpy as np

    audio = np.zeros(100 * 16000, dtype=np.float32)
    fake_vad = SimpleNamespace(
        VadOptions=lambda **kw: SimpleNamespace(speech_pad_ms=400, **kw),
        get_speech_timestamps=lambda _a, _opts, sampling_rate=16000: [
            {"start": 0, "end": 5 * sampling_rate},
            # 0.2s padded gap (= 1.0s unpadded) merges within 15s cap
            {"start": int(5.2 * sampling_rate), "end": 10 * sampling_rate},
            # 0.1s padded gap, but combined 0..16s exceeds 15s cap -> stays separate
            {"start": int(10.1 * sampling_rate), "end": 16 * sampling_rate},
            # 0.5s padded gap (= 1.3s unpadded > 1.0s) -> stays separate
            {"start": int(16.5 * sampling_rate), "end": 20 * sampling_rate},
            # > 30s continuous chunk splits into 15s slices
            {"start": 50 * sampling_rate, "end": 85 * sampling_rate},
        ],
    )
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", fake_vad)

    clips = transcript._build_faster_whisper_clip_timestamps(audio)
    assert clips == [
        {"start": 0.0, "end": 10.0},
        {"start": 10.1, "end": 16.0},
        {"start": 16.5, "end": 20.0},
        {"start": 50.0, "end": 65.0},
        {"start": 65.0, "end": 80.0},
        {"start": 80.0, "end": 85.0},
    ]
    assert transcript._build_faster_whisper_clip_timestamps(np.zeros(0, dtype=np.float32)) == []

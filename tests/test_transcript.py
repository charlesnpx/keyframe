import json
import math
import sys
import warnings
from dataclasses import FrozenInstanceError
from types import ModuleType, SimpleNamespace

import pytest

from keyframe import transcript


def _stub_cli_media_preflight(monkeypatch):
    from keyframe import media_preflight

    monkeypatch.setattr(
        media_preflight,
        "probe_media",
        lambda _path: media_preflight.MediaProbeResult(
            (
                media_preflight.MediaStream(
                    codec_type="audio",
                    codec_name="aac",
                    channels=1,
                ),
            )
        ),
    )


def _video(tmp_path):
    video = tmp_path / "recording.mp4"
    video.write_bytes(b"not real media")
    return video


def _result(segments=(), language="en"):
    return transcript.TranscriptionResult(tuple(segments), language, {})


def test_transcript_segment_is_immutable():
    segment = transcript.TranscriptSegment(0, 1, "hello", "SPEAKER_00")

    with pytest.raises(FrozenInstanceError):
        segment.text = "changed"


def test_writers_include_speaker_labels_and_omit_absent_speaker(tmp_path):
    segments = (
        transcript.TranscriptSegment(0, 1.25, "hello there", "SPEAKER_00"),
        transcript.TranscriptSegment(1.25, 2.5, "plain segment"),
        transcript.TranscriptSegment(2.5, 3.5, "null-ish segment", " null "),
    )

    txt = tmp_path / "out.txt"
    srt = tmp_path / "out.srt"
    vtt = tmp_path / "out.vtt"
    js = tmp_path / "out.json"

    transcript.write_txt(segments, txt)
    transcript.write_srt(segments, srt)
    transcript.write_vtt(segments, vtt)
    transcript.write_json(segments, js)

    assert txt.read_text(encoding="utf-8") == (
        "[00:00:00.000 --> 00:00:01.250]  SPEAKER_00  hello there\n"
        "[00:00:01.250 --> 00:00:02.500]  plain segment\n"
        "[00:00:02.500 --> 00:00:03.500]  null-ish segment\n"
    )
    assert "SPEAKER_00: hello there" in srt.read_text(encoding="utf-8")
    assert "SPEAKER_00: hello there" in vtt.read_text(encoding="utf-8")
    assert json.loads(js.read_text(encoding="utf-8")) == [
        {"start": 0.0, "end": 1.25, "text": "hello there", "speaker": "SPEAKER_00"},
        {"start": 1.25, "end": 2.5, "text": "plain segment"},
        {"start": 2.5, "end": 3.5, "text": "null-ish segment"},
    ]


def test_select_whisperx_device_uses_cuda_float16(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: True)),
    )

    assert transcript._select_whisperx_device(
        runtime_platform=transcript.RuntimePlatform("Linux", "x86_64")
    ) == ("cuda", "float16")


def test_select_whisperx_device_uses_cpu_int8(monkeypatch):
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: False)),
    )

    assert transcript._select_whisperx_device(
        runtime_platform=transcript.RuntimePlatform("Linux", "x86_64")
    ) == ("cpu", "int8")


def test_select_whisperx_device_uses_mps_float32_on_supported_mac():
    assert transcript._select_whisperx_device(
        runtime_platform=transcript.RuntimePlatform("Darwin", "arm64"),
        mps_available=True,
        cuda_available=False,
    ) == ("mps", "float32")


def test_mps_probe_requires_built_and_available_torch_backend(monkeypatch):
    backend = SimpleNamespace(
        is_built=lambda: True,
        is_available=lambda: False,
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(backends=SimpleNamespace(mps=backend)),
    )

    assert not transcript.mps_is_available()
    backend.is_available = lambda: True
    assert transcript.mps_is_available()


@pytest.mark.parametrize(
    ("requested", "runtime", "mps", "cuda", "expected"),
    [
        ("auto", transcript.RuntimePlatform("Darwin", "arm64"), True, False, "mps"),
        ("auto", transcript.RuntimePlatform("Darwin", "arm64"), False, False, "cpu"),
        ("auto", transcript.RuntimePlatform("Linux", "x86_64"), False, True, "cuda"),
        ("cpu", transcript.RuntimePlatform("Darwin", "arm64"), True, True, "cpu"),
    ],
)
def test_diarization_device_resolution(requested, runtime, mps, cuda, expected):
    assert transcript.resolve_diarization_device(
        requested,
        runtime_platform=runtime,
        mps_available=mps,
        cuda_available=cuda,
    ) == expected


def test_explicit_unavailable_mps_is_rejected():
    with pytest.raises(transcript.UnsupportedDiarizationDeviceError, match="MPS"):
        transcript.resolve_diarization_device(
            "mps",
            runtime_platform=transcript.RuntimePlatform("Darwin", "arm64"),
            mps_available=False,
            cuda_available=False,
        )


@pytest.mark.parametrize("token", ["hf_test", None])
def test_no_speaker_detection_runs_whisper_only_and_emits_no_speaker_warnings(
    tmp_path,
    monkeypatch,
    capsys,
    token,
):
    video = _video(tmp_path)
    out = tmp_path / "transcript.json"
    calls = []

    if token is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(
        transcript,
        "_detect_speakers",
        lambda *_args, **_kwargs: pytest.fail("speaker detection should not run"),
    )

    def fake_whisper(video_path, model_name):
        calls.append((video_path, model_name))
        return _result((transcript.TranscriptSegment(0, 1, "hello"),))

    monkeypatch.setattr(transcript, "_extract_with_whisper", fake_whisper)

    segments, language = transcript.extract_transcript(
        video,
        model_name="tiny",
        output=out,
        fmt="json",
        speaker_detection=False,
    )

    assert calls == [(video, "tiny")]
    assert language == "en"
    assert segments == (transcript.TranscriptSegment(0, 1, "hello"),)
    assert "speaker" not in json.loads(out.read_text(encoding="utf-8"))[0]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("token", [None, "   "])
def test_missing_or_blank_hf_token_warns_after_whisper(tmp_path, monkeypatch, capsys, token):
    video = _video(tmp_path)
    if token is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", token)
    monkeypatch.setattr(
        transcript,
        "_detect_speakers",
        lambda *_args, **_kwargs: pytest.fail("speaker detection should not run without HF_TOKEN"),
    )
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: _result(
            (transcript.TranscriptSegment(0, 1, "hello"),)
        ),
    )

    transcript.extract_transcript(video, output=tmp_path / "out.json", fmt="json")

    err = capsys.readouterr().err
    assert "Warning: no HF_TOKEN found" in err
    assert "https://huggingface.co/pyannote/speaker-diarization-community-1" in err
    assert "https://huggingface.co/settings/tokens" in err


def test_empty_whisper_output_skips_diarization_and_speaker_warnings(tmp_path, monkeypatch, capsys):
    video = _video(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        transcript,
        "_detect_speakers",
        lambda *_args, **_kwargs: pytest.fail("speaker detection should not run for empty transcript"),
    )
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: _result(),
    )

    segments, language = transcript.extract_transcript(video, output=tmp_path / "out.json", fmt="json")

    assert segments == ()
    assert language == "en"
    assert json.loads((tmp_path / "out.json").read_text(encoding="utf-8")) == []
    assert capsys.readouterr().err == ""


def test_valid_hf_token_runs_whisper_then_diarization_with_stripped_token(tmp_path, monkeypatch):
    video = _video(tmp_path)
    out = tmp_path / "transcript.json"
    calls = []
    whisper_segments = (
        transcript.TranscriptSegment(1.23456, 2.34567, "Whisper text"),
        transcript.TranscriptSegment(2.34567, 3.0, "unlabeled"),
    )

    def fake_whisper(video_path, model_name):
        calls.append(("whisper", video_path, model_name))
        return _result(whisper_segments)

    def fake_detect(video_path, hf_token):
        calls.append(("detect", video_path, hf_token))
        return (transcript.DiarizationRow(1.0, 2.5, "SPEAKER_00"),)

    monkeypatch.setenv("HF_TOKEN", "  hf_test  ")
    monkeypatch.setattr(transcript, "_extract_with_whisper", fake_whisper)
    monkeypatch.setattr(transcript, "_detect_speakers", fake_detect)

    segments, language = transcript.extract_transcript(video, model_name="tiny", output=out, fmt="json")

    assert calls == [("whisper", video, "tiny"), ("detect", video, "hf_test")]
    assert language == "en"
    assert segments == (
        transcript.TranscriptSegment(1.23456, 2.34567, "Whisper text", "SPEAKER_00"),
        transcript.TranscriptSegment(2.34567, 3.0, "unlabeled", "SPEAKER_00"),
    )
    assert json.loads(out.read_text(encoding="utf-8")) == [
        {"start": 1.235, "end": 2.346, "text": "Whisper text", "speaker": "SPEAKER_00"},
        {"start": 2.346, "end": 3.0, "text": "unlabeled", "speaker": "SPEAKER_00"},
    ]


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("gated model"),
        ModuleNotFoundError("No module named 'whisperx'"),
    ],
)
def test_speaker_detection_failure_warns_and_keeps_whisper_output(
    tmp_path,
    monkeypatch,
    capsys,
    failure,
):
    video = _video(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: _result(
            (transcript.TranscriptSegment(0, 1, "fallback"),)
        ),
    )
    monkeypatch.setattr(
        transcript,
        "_detect_speakers",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(failure),
    )

    segments, _language = transcript.extract_transcript(video, output=tmp_path / "out.json", fmt="json")

    err = capsys.readouterr().err
    assert "speaker detection failed" in err
    assert str(failure) in err
    assert segments == (transcript.TranscriptSegment(0, 1, "fallback"),)


def test_empty_diarization_warns_and_keeps_whisper_output(tmp_path, monkeypatch, capsys):
    video = _video(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "hf_test")
    monkeypatch.setattr(
        transcript,
        "_extract_with_whisper",
        lambda *_args, **_kwargs: _result(
            (transcript.TranscriptSegment(0, 1, "fallback"),)
        ),
    )
    monkeypatch.setattr(transcript, "_detect_speakers", lambda *_args, **_kwargs: ())

    segments, _language = transcript.extract_transcript(video, output=tmp_path / "out.json", fmt="json")

    err = capsys.readouterr().err
    assert "speaker detection failed" in err
    assert "no usable speaker overlaps" in err
    assert segments == (transcript.TranscriptSegment(0, 1, "fallback"),)


def test_detect_speakers_uses_only_whisperx_audio_and_pyannote(monkeypatch, tmp_path):
    video = _video(tmp_path)
    calls = []

    def forbidden(name):
        def fail(*_args, **_kwargs):
            pytest.fail(f"{name} should not be called")
        return fail

    class FakeDiarizationPipeline:
        def __init__(self, model_name, token, device):
            calls.append(("diarization_init", model_name, token, device))

        def __call__(self, audio, progress_callback=None):
            calls.append(("diarize", audio))
            if progress_callback is not None:
                progress_callback(25)
                progress_callback(100)
            return [{"start": 0, "end": 1, "speaker": " SPEAKER_00 "}]

    fake_whisperx = ModuleType("whisperx")
    fake_whisperx.__path__ = []
    fake_whisperx.load_audio = lambda path: calls.append(("load_audio", path)) or "audio"
    fake_whisperx.load_model = forbidden("whisperx.load_model")
    fake_whisperx.load_align_model = forbidden("whisperx.load_align_model")
    fake_whisperx.align = forbidden("whisperx.align")
    fake_whisperx.assign_word_speakers = forbidden("whisperx.assign_word_speakers")

    fake_faster_whisper = ModuleType("faster_whisper")
    fake_faster_whisper.WhisperModel = forbidden("faster_whisper.WhisperModel")

    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(
        sys.modules,
        "whisperx.diarize",
        SimpleNamespace(DiarizationPipeline=FakeDiarizationPipeline),
    )
    monkeypatch.setitem(
        sys.modules,
        "tqdm",
        SimpleNamespace(
            tqdm=lambda **_kwargs: SimpleNamespace(
                update=lambda _amount: None,
                close=lambda: None,
            )
        ),
    )
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_faster_whisper)
    monkeypatch.setattr(
        transcript,
        "_select_whisperx_device",
        lambda requested: calls.append(("select_device", requested))
        or ("cpu", "int8"),
    )

    rows = transcript._detect_speakers(video, "hf_test")

    assert rows == (transcript.DiarizationRow(0, 1, "SPEAKER_00"),)
    assert calls == [
        ("select_device", "cpu"),
        ("load_audio", str(video)),
        ("diarization_init", "pyannote/speaker-diarization-community-1", "hf_test", "cpu"),
        ("diarize", "audio"),
    ]


def test_detect_speakers_reports_monotonic_progress_and_closes_bar(monkeypatch, tmp_path):
    video = _video(tmp_path)
    updates = []
    closed = []

    class FakeProgress:
        def __init__(self, **kwargs):
            assert kwargs["total"] == 100
            assert kwargs["desc"] == "Detecting speakers"

        def update(self, amount):
            updates.append(amount)

        def close(self):
            closed.append(True)

    class FakeDiarizationPipeline:
        def __init__(self, *_args, **_kwargs):
            pass

        def __call__(self, _audio, progress_callback=None):
            progress_callback(20)
            progress_callback(10)  # WhisperX callbacks may be repeated.
            progress_callback(80)
            progress_callback(100)
            return [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}]

    fake_whisperx = ModuleType("whisperx")
    fake_whisperx.__path__ = []
    fake_whisperx.load_audio = lambda _path: "audio"
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(
        sys.modules,
        "whisperx.diarize",
        SimpleNamespace(DiarizationPipeline=FakeDiarizationPipeline),
    )
    monkeypatch.setitem(sys.modules, "tqdm", SimpleNamespace(tqdm=FakeProgress))
    monkeypatch.setattr(
        transcript,
        "_select_whisperx_device",
        lambda _requested: ("cpu", "int8"),
    )

    rows = transcript._detect_speakers(video, "hf_test")

    assert rows == (transcript.DiarizationRow(0, 1, "SPEAKER_00"),)
    assert updates == [20.0, 60.0, 20.0]
    assert closed == [True]


@pytest.mark.parametrize(
    ("phase", "failure", "expected_type"),
    [
        (
            "init",
            RuntimeError("MPS backend initialization failed"),
            transcript.MPSDiarizationModelLoadError,
        ),
        (
            "infer",
            RuntimeError("MPS kernel failed"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "gate",
            RuntimeError("MPS kernel failed"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            RuntimeError("MPS backend connection lost"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            RuntimeError("MPSGraph execution failed"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            RuntimeError("Metal command buffer failed"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            RuntimeError("invalid buffer size"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            NotImplementedError("MPS does not support this operator"),
            transcript.MPSDiarizationInferenceError,
        ),
        (
            "infer",
            MemoryError("MPS allocator out of memory"),
            transcript.MPSDiarizationInferenceError,
        ),
        ("init", MemoryError("Python heap exhausted"), MemoryError),
        ("init", RuntimeError("checkpoint protocol mismatch"), RuntimeError),
        (
            "init",
            RuntimeError("MPS authentication failed"),
            RuntimeError,
        ),
        (
            "init",
            RuntimeError("MPS model acquisition download failed"),
            RuntimeError,
        ),
        (
            "infer",
            RuntimeError("MPS checkpoint protocol rejected malformed timestamps"),
            RuntimeError,
        ),
        (
            "infer",
            RuntimeError("checkpoint contains malformed timestamps"),
            RuntimeError,
        ),
        (
            "infer",
            RuntimeError("MPS input has invalid shape"),
            RuntimeError,
        ),
        (
            "infer",
            RuntimeError("MPS audio decoding failed"),
            RuntimeError,
        ),
        (
            "infer",
            RuntimeError("MPS tensor size mismatch"),
            RuntimeError,
        ),
        (
            "init",
            RuntimeError("MPS invalid credentials"),
            RuntimeError,
        ),
        (
            "init",
            RuntimeError("MPS network timeout while fetching model"),
            RuntimeError,
        ),
        ("init", ValueError("gated model"), ValueError),
    ],
)
def test_detect_speakers_classifies_only_mps_compute_failures(
    monkeypatch,
    tmp_path,
    phase,
    failure,
    expected_type,
):
    class FakeDiarizationPipeline:
        def __init__(self, *_args, **_kwargs):
            if phase == "init":
                raise failure
            if phase == "gate":
                self.model = SimpleNamespace(
                    get_segmentations=lambda _file: (_ for _ in ()).throw(failure)
                )

        def __call__(self, *_args, **_kwargs):
            if phase == "gate":
                pytest.fail("full pipeline should not run after MPS compute failure in gate")
            raise failure

    fake_whisperx = ModuleType("whisperx")
    fake_whisperx.__path__ = []
    if phase == "gate":
        import numpy as np

        fake_whisperx.load_audio = lambda _path: np.zeros(16000 * 5, dtype=np.float32)
        monkeypatch.setitem(
            sys.modules,
            "torch",
            SimpleNamespace(from_numpy=np.asarray, vstack=np.vstack),
        )
    else:
        fake_whisperx.load_audio = lambda _path: "audio"
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(
        sys.modules,
        "whisperx.diarize",
        SimpleNamespace(DiarizationPipeline=FakeDiarizationPipeline),
    )
    monkeypatch.setitem(
        sys.modules,
        "tqdm",
        SimpleNamespace(
            tqdm=lambda **_kwargs: SimpleNamespace(
                update=lambda _amount: None,
                close=lambda: None,
            )
        ),
    )
    monkeypatch.setattr(
        transcript,
        "_select_whisperx_device",
        lambda *_args, **_kwargs: ("mps", "float32"),
    )

    with pytest.raises(expected_type) as raised:
        transcript._detect_speakers(_video(tmp_path), "hf_test", device="mps")
    assert type(raised.value) is expected_type


def _fake_inner_pipeline(data, embed_fn, *, seen_files=None):
    import numpy as np

    class FakeWindow(SimpleNamespace):
        def __getitem__(self, idx):
            return (idx * self.step, idx * self.step + self.duration)

    def embedding(waveforms, masks=None):
        return embed_fn(waveforms, masks)

    embedding.min_num_samples = 16000
    embedding.sample_rate = 16000

    def get_segmentations(audio_file):
        if seen_files is not None:
            seen_files.append(audio_file)
        return SimpleNamespace(
            data=data,
            sliding_window=FakeWindow(duration=10.0, step=5.0),
        )

    return SimpleNamespace(
        get_segmentations=get_segmentations,
        _embedding=embedding,
        _audio=SimpleNamespace(
            crop=lambda _file, _window, mode="pad": (
                np.zeros((1, 16000 * 10), dtype=np.float32),
                16000,
            )
        ),
        embedding_batch_size=2,
    )


def _stub_diarization_gate(monkeypatch, *, inner, audio, full_call):
    import numpy as np

    class FakeDiarizationPipeline:
        def __init__(self, *_args, **_kwargs):
            self.model = inner

        def __call__(self, call_audio, progress_callback=None):
            return full_call(call_audio, progress_callback)

    fake_whisperx = ModuleType("whisperx")
    fake_whisperx.__path__ = []
    fake_whisperx.load_audio = lambda _path: audio
    monkeypatch.setitem(sys.modules, "whisperx", fake_whisperx)
    monkeypatch.setitem(
        sys.modules,
        "whisperx.diarize",
        SimpleNamespace(DiarizationPipeline=FakeDiarizationPipeline),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(from_numpy=np.asarray, vstack=np.vstack),
    )
    monkeypatch.setitem(
        sys.modules,
        "tqdm",
        SimpleNamespace(
            tqdm=lambda **_kwargs: SimpleNamespace(
                update=lambda _amount: None,
                close=lambda: None,
            )
        ),
    )
    monkeypatch.setattr(
        transcript,
        "_select_whisperx_device",
        lambda _requested: ("cpu", "int8"),
    )


def test_single_speaker_min_pair_thresholds_and_insufficient_rows():
    assert transcript._single_speaker_min_pair([[1.0, 0.0]]) is None
    assert (
        transcript._single_speaker_min_pair(
            [[1.0, 0.0], [1.0, 0.0], [float("nan"), 0.0]]
        )
        is None
    )

    above = transcript._single_speaker_min_pair(
        [[2.0, 0.0], [0.6, 2.0 * math.sqrt(1.0 - 0.30**2)]]
    )
    assert above == pytest.approx(0.30, abs=1e-6)
    assert above > transcript.SINGLE_SPEAKER_MIN_SIMILARITY

    boundary = transcript._single_speaker_min_pair(
        [[1.0, 0.0], [0.25, math.sqrt(1.0 - 0.25**2)]]
    )
    assert boundary == pytest.approx(0.25, abs=1e-6)
    assert not (boundary > transcript.SINGLE_SPEAKER_MIN_SIMILARITY)

    mixed = transcript._single_speaker_min_pair([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    assert mixed == pytest.approx(0.0, abs=1e-6)
    assert not (mixed > transcript.SINGLE_SPEAKER_MIN_SIMILARITY)


def test_detect_speakers_single_speaker_gate_skips_full_pipeline(
    monkeypatch,
    tmp_path,
    capsys,
):
    import numpy as np

    video = _video(tmp_path)
    seen_files = []
    data = np.zeros((5, 20, 2), dtype=np.float32)
    data[:, :, 0] = 1.0

    inner = _fake_inner_pipeline(
        data,
        lambda waveforms, _masks: np.tile(
            np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
            (len(waveforms), 1),
        ),
        seen_files=seen_files,
    )
    _stub_diarization_gate(
        monkeypatch,
        inner=inner,
        audio=np.zeros(16000 * 30, dtype=np.float32),
        full_call=lambda *_args: pytest.fail("full diarization pipeline should not be called"),
    )

    rows = transcript._detect_speakers(video, "hf_test")

    assert len(seen_files) == 1
    assert seen_files[0]["sample_rate"] == 16000
    assert seen_files[0]["waveform"].shape == (1, 16000 * 30)
    assert rows == (transcript.DiarizationRow(0.0, 30.0, "SPEAKER_00"),)
    assert "Single speaker detected" in capsys.readouterr().out


def test_detect_speakers_multi_speaker_gate_runs_full_pipeline(
    monkeypatch,
    tmp_path,
):
    import numpy as np

    video = _video(tmp_path)
    full_calls = []
    data = np.zeros((5, 20, 2), dtype=np.float32)
    data[:, :, 0] = 1.0
    data[1, :6, 1] = 1.0
    expected_second_mask = data[1, :, 1].copy()

    def embed_multi(_waveforms, masks):
        return np.asarray(
            [
                [0.0, 1.0, 0.0, 0.0]
                if np.array_equal(mask, expected_second_mask)
                else [1.0, 0.0, 0.0, 0.0]
                for mask in masks
            ],
            dtype=np.float32,
        )

    def full_call(audio, progress_callback):
        full_calls.append(len(audio))
        if progress_callback is not None:
            progress_callback(100)
        return [
            {"start": 0.0, "end": 12.0, "speaker": "SPEAKER_00"},
            {"start": 12.0, "end": 30.0, "speaker": "SPEAKER_01"},
        ]

    _stub_diarization_gate(
        monkeypatch,
        inner=_fake_inner_pipeline(data, embed_multi),
        audio=np.zeros(16000 * 30, dtype=np.float32),
        full_call=full_call,
    )

    rows = transcript._detect_speakers(video, "hf_test")

    assert full_calls == [16000 * 30]
    assert rows == (
        transcript.DiarizationRow(0.0, 12.0, "SPEAKER_00"),
        transcript.DiarizationRow(12.0, 30.0, "SPEAKER_01"),
    )


@pytest.mark.parametrize("mode", ["no_speech", "gate_error"])
def test_detect_speakers_gate_fails_open_to_full_pipeline(
    monkeypatch,
    tmp_path,
    capsys,
    mode,
):
    import numpy as np

    video = _video(tmp_path)
    full_calls = []

    if mode == "no_speech":
        inner = _fake_inner_pipeline(
            np.zeros((3, 20, 2), dtype=np.float32),
            lambda *_args, **_kwargs: pytest.fail("embedding should not run without speech"),
        )
    else:
        inner = SimpleNamespace(
            get_segmentations=lambda _file: (_ for _ in ()).throw(
                RuntimeError("unexpected pyannote layout")
            )
        )

    def full_call(_audio, progress_callback):
        full_calls.append(True)
        if progress_callback is not None:
            progress_callback(100)
        return [{"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"}]

    _stub_diarization_gate(
        monkeypatch,
        inner=inner,
        audio=np.zeros(16000 * 5, dtype=np.float32),
        full_call=full_call,
    )

    rows = transcript._detect_speakers(video, "hf_test")

    assert full_calls == [True]
    assert rows == (transcript.DiarizationRow(0.0, 5.0, "SPEAKER_00"),)
    err = capsys.readouterr().err
    if mode == "gate_error":
        assert (
            "Warning: single-speaker pre-check failed (unexpected pyannote layout); "
            "running full speaker clustering."
        ) in err
    else:
        assert err == ""


def test_active_slot_embeddings_wrapper_embeds_only_active_slots(monkeypatch):
    import numpy as np

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(from_numpy=np.asarray, vstack=np.vstack),
    )

    class FakeWindow(SimpleNamespace):
        def __getitem__(self, idx):
            return (idx * self.step, idx * self.step + self.duration)

    embed_calls = []
    next_id = 1

    def fake_embed(waveforms, masks=None):
        nonlocal next_id
        embed_calls.append((len(waveforms), masks.copy()))
        rows = []
        for mask in masks:
            rows.append([float(next_id), float(mask.sum())])
            next_id += 1
        return np.asarray(rows, dtype=np.float32)

    fake_embed.min_num_samples = 16000
    fake_embed.sample_rate = 16000

    cropped_chunks = []

    class FakeInner:
        def __init__(self):
            self._embedding = fake_embed
            self._audio = SimpleNamespace(
                crop=lambda _file, chunk, mode="pad": (
                    cropped_chunks.append(chunk)
                    or np.zeros((1, 16000 * 10), dtype=np.float32),
                    16000,
                )
            )
            self.embedding_batch_size = 2
            self.clustering = SimpleNamespace(
                constrained_argmax=lambda scores: scores
            )

        def get_embeddings(self, *_args, **_kwargs):
            pytest.fail("stock get_embeddings should be replaced")

    inner = FakeInner()
    assert transcript._install_active_slot_embeddings(inner) is True

    data = np.zeros((3, 10, 3), dtype=np.float32)
    data[0, :, 0] = 1.0
    data[0, 3, 1] = np.nan
    data[2, :, 0] = 1.0
    data[2, :2, 1] = 1.0
    segs = SimpleNamespace(
        data=data,
        sliding_window=FakeWindow(duration=10.0, step=5.0),
    )

    hook_events = []
    embeddings = inner.get_embeddings(
        {"uri": "test"},
        segs,
        exclude_overlap=True,
        hook=lambda name, _artifact, total=None, completed=None: hook_events.append(
            (name, total, completed)
        ),
    )

    assert embeddings.shape == (3, 3, 2)
    assert [batch_len for batch_len, _ in embed_calls] == [2, 1]
    assert len(cropped_chunks) == 2
    assert hook_events == [
        ("embeddings", 2, 0),
        ("embeddings", 2, 1),
        ("embeddings", 2, 2),
    ]

    for chunk_idx, slot_idx in [(0, 1), (0, 2), (1, 0), (1, 1), (1, 2), (2, 2)]:
        assert np.all(np.isnan(embeddings[chunk_idx, slot_idx]))

    assert np.allclose(embeddings[0, 0], [1.0, 9.0])
    assert np.allclose(embeddings[2, 0], [2.0, 8.0])
    assert np.allclose(embeddings[2, 1], [3.0, 2.0])


def test_constrained_argmax_tie_fix_keeps_active_slot_assigned():
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    class FakeClustering:
        def constrained_argmax(self, soft_clusters):
            soft_clusters = np.nan_to_num(
                soft_clusters,
                nan=np.nanmin(soft_clusters),
            )
            num_chunks, num_speakers, _num_clusters = soft_clusters.shape
            hard_clusters = -2 * np.ones((num_chunks, num_speakers), dtype=np.int8)
            for c, cost in enumerate(soft_clusters):
                speakers, clusters = linear_sum_assignment(cost, maximize=True)
                for s, k in zip(speakers, clusters):
                    hard_clusters[c, s] = k
            return hard_clusters

    soft_clusters = np.array(
        [
            [
                [np.nan, np.nan],
                [0.9, 0.2],
                [0.1, 0.1],
            ]
        ],
        dtype=np.float64,
    )

    clustering = FakeClustering()
    unwrapped = FakeClustering()
    assert clustering.constrained_argmax(soft_clusters).tolist() == [[1, 0, -2]]

    inner = SimpleNamespace(
        get_embeddings=lambda *_args, **_kwargs: None,
        _embedding=lambda *_args, **_kwargs: None,
        _audio=SimpleNamespace(crop=lambda *_args, **_kwargs: None),
        embedding_batch_size=4,
        clustering=clustering,
    )
    assert transcript._install_active_slot_embeddings(inner) is True

    assert clustering.constrained_argmax(soft_clusters).tolist() == [[-2, 0, 1]]
    assert unwrapped.constrained_argmax(soft_clusters).tolist() == [[1, 0, -2]]


def test_expected_pyannote_warnings_are_condensed_once_per_fingerprint(
    monkeypatch,
    capsys,
):
    delegated = []

    def delegate(*args, **kwargs):
        delegated.append((args, kwargs))

    monkeypatch.setattr(warnings, "showwarning", delegate)
    torchcodec_message = """
        torchcodec is not installed correctly so built-in audio decoding will
        fail. Solutions are: use preloaded audio instead.
    """
    pooling_message = (
        "std(): degrees of freedom is <= 0. Correction should be strictly less "
        "than the reduction factor (input numel divided by output numel)."
    )

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with transcript._condense_expected_pyannote_warnings():
            for _ in range(2):
                warnings.warn_explicit(
                    torchcodec_message,
                    UserWarning,
                    "/runtime/pyannote/audio/core/io.py",
                    48,
                )
                warnings.warn_explicit(
                    pooling_message,
                    UserWarning,
                    "/runtime/pyannote/audio/models/blocks/pooling.py",
                    103,
                )

    assert delegated == []
    error_output = capsys.readouterr().err
    assert error_output.count("pyannote TorchCodec decoding is unavailable") == 1
    assert error_output.count("pyannote encountered a too-short pooling window") == 1


@pytest.mark.parametrize(
    ("message", "category", "filename"),
    [
        (
            "torchcodec decoding behavior changed",
            UserWarning,
            "/runtime/pyannote/audio/core/io.py",
        ),
        (
            "torchcodec is not installed correctly so built-in audio decoding "
            "will fail. Solutions are:",
            RuntimeWarning,
            "/runtime/pyannote/audio/core/io.py",
        ),
        (
            "std(): degrees of freedom is <= 0. Correction should be strictly "
            "less than the reduction factor",
            UserWarning,
            "/runtime/not-pyannote/pooling.py",
        ),
    ],
)
def test_pyannote_warning_near_misses_delegate_to_the_active_handler(
    monkeypatch,
    message,
    category,
    filename,
):
    delegated = []

    def delegate(*args, **kwargs):
        delegated.append((args, kwargs))

    monkeypatch.setattr(warnings, "showwarning", delegate)
    with warnings.catch_warnings():
        warnings.simplefilter("always")
        with transcript._condense_expected_pyannote_warnings():
            warnings.warn_explicit(message, category, filename, 1)

    assert len(delegated) == 1
    assert str(delegated[0][0][0]) == message
    assert delegated[0][0][1] is category
    assert delegated[0][0][2] == filename


def test_strict_diarization_rows_ignore_only_known_source_columns():
    source_segment = object()

    class FakeDataFrame:
        def to_dict(self, orientation):
            assert orientation == "records"
            return [
                {
                    "segment": source_segment,
                    "label": "track",
                    "speaker": " SPEAKER_00 ",
                    "start": 0,
                    "end": 1.5,
                }
            ]

    assert transcript._strict_diarization_rows(FakeDataFrame()) == (
        transcript.DiarizationRow(0.0, 1.5, "SPEAKER_00"),
    )
    assert transcript._strict_diarization_rows([]) == ()


@pytest.mark.parametrize(
    "invalid_row",
    [
        {"start": 0, "end": 1},
        {"start": -1, "end": 1, "speaker": "SPEAKER_00"},
        {"start": 0, "end": float("nan"), "speaker": "SPEAKER_00"},
        {"start": 1, "end": 1, "speaker": "SPEAKER_00"},
        {"start": 0, "end": 1, "speaker": " "},
        {"start": 0, "end": 1, "speaker": "SPEAKER_00", "extra": True},
        "not a row",
    ],
)
def test_malformed_diarization_rejects_the_whole_uncommitted_checkpoint(
    tmp_path,
    invalid_row,
):
    checkpoint = tmp_path / "diarization.json"
    previous = (transcript.DiarizationRow(10, 11, "SPEAKER_PREVIOUS"),)
    transcript.write_diarization_checkpoint(previous, checkpoint)
    valid_row = {"start": 0, "end": 1, "speaker": "SPEAKER_00"}

    with pytest.raises(transcript.CheckpointValidationError):
        rows = transcript._strict_diarization_rows([valid_row, invalid_row])
        transcript.write_diarization_checkpoint(rows, checkpoint)

    assert transcript.read_diarization_checkpoint(checkpoint) == previous


def test_assign_speakers_uses_largest_summed_overlap():
    segments = (transcript.TranscriptSegment(0, 10, "hello"),)
    diarization = [
        {"start": 0, "end": 3, "speaker": "SPEAKER_00"},
        {"start": 4, "end": 5, "speaker": "SPEAKER_00"},
        {"start": 5, "end": 8, "speaker": "SPEAKER_01"},
    ]

    assert transcript._assign_speakers(segments, diarization) == (
        transcript.TranscriptSegment(0, 10, "hello", "SPEAKER_00"),
    )


def test_assign_speakers_reads_all_tuple_diarization_rows():
    segments = (transcript.TranscriptSegment(0, 10, "hello"),)
    diarization = (
        {"start": 0, "end": 1, "speaker": "SPEAKER_00"},
        {"start": 1, "end": 6, "speaker": "SPEAKER_01"},
    )

    assert transcript._assign_speakers(segments, diarization) == (
        transcript.TranscriptSegment(0, 10, "hello", "SPEAKER_01"),
    )


def test_assign_speakers_ties_by_earliest_clipped_overlap_start_then_label():
    segment = transcript.TranscriptSegment(0, 10, "hello")

    earliest = transcript._assign_speakers(
        (segment,),
        [
            {"start": 2, "end": 4, "speaker": "SPEAKER_B"},
            {"start": 1, "end": 3, "speaker": "SPEAKER_A"},
        ],
    )
    lexical = transcript._assign_speakers(
        (segment,),
        [
            {"start": 1, "end": 3, "speaker": "SPEAKER_B"},
            {"start": 1, "end": 3, "speaker": "SPEAKER_A"},
        ],
    )

    assert earliest == (transcript.TranscriptSegment(0, 10, "hello", "SPEAKER_A"),)
    assert lexical == (transcript.TranscriptSegment(0, 10, "hello", "SPEAKER_A"),)


def test_assign_speakers_ignores_invalid_rows_and_strips_labels():
    segments = (transcript.TranscriptSegment(10, 20, "hello"),)
    diarization = [
        {"start": 0, "end": 5, "speaker": "SPEAKER_NO_OVERLAP"},
        {"start": 20, "end": 25, "speaker": "SPEAKER_ABUTTING"},
        {"start": 11, "end": 12, "speaker": " "},
        {"start": 11, "end": 12, "speaker": None},
        {"start": 11, "end": 12, "speaker": "none"},
        {"start": 11, "end": 12, "speaker": "NULL"},
        {"start": 11, "end": 12, "speaker": "nan"},
        {"start": 11, "end": 12, "speaker": "<NA>"},
        {"start": 11, "end": 12, "speaker": "NaT"},
        {"start": "bad", "end": 12, "speaker": "SPEAKER_BAD_START"},
        {"start": 11, "end": "bad", "speaker": "SPEAKER_BAD_END"},
        {"start": float("nan"), "end": 12, "speaker": "SPEAKER_NAN"},
        {"start": 11, "end": float("inf"), "speaker": "SPEAKER_INF"},
        {"start": 12, "end": 12, "speaker": "SPEAKER_ZERO"},
        {"start": 13, "end": 12, "speaker": "SPEAKER_NEGATIVE"},
        {"start": 11, "end": 12},
        {"end": 12, "speaker": "SPEAKER_MISSING_START"},
        {"start": 11, "speaker": "SPEAKER_MISSING_END"},
        {"start": 11, "end": 12, "speaker": " SPEAKER_02 "},
    ]

    assert transcript._assign_speakers(segments, diarization) == (
        transcript.TranscriptSegment(10, 20, "hello", "SPEAKER_02"),
    )


def test_assign_speakers_returns_new_segments_and_omits_no_overlap_speaker_in_json(tmp_path):
    original = transcript.TranscriptSegment(0, 1, "hello")
    segments = (original, transcript.TranscriptSegment(10, 11, "bye"))

    assigned = transcript._assign_speakers(
        segments,
        [{"start": 0, "end": 1, "speaker": "SPEAKER_00"}],
    )

    assert assigned[0] is not original
    assert original.speaker is None
    assert assigned == (
        transcript.TranscriptSegment(0, 1, "hello", "SPEAKER_00"),
        transcript.TranscriptSegment(10, 11, "bye"),
    )

    out = tmp_path / "out.json"
    transcript.write_json(assigned, out)
    assert json.loads(out.read_text(encoding="utf-8")) == [
        {"start": 0.0, "end": 1.0, "text": "hello", "speaker": "SPEAKER_00"},
        {"start": 10.0, "end": 11.0, "text": "bye"},
    ]


def test_companion_json_uses_same_speaker_semantics(tmp_path, monkeypatch):
    from keyframe import cli
    import keyframe.transcript as transcript_module

    video = _video(tmp_path)
    out_dir = tmp_path / "out"

    segments = (
        transcript_module.TranscriptSegment(0, 1, "hello", "SPEAKER_00"),
        transcript_module.TranscriptSegment(1, 2, "plain"),
    )

    def fake_run_transcript(_video, output, _preflight):
        transcript_module.write_txt(segments, output / "transcript.txt")
        transcript_module.write_json(segments, output / "transcript.json")
        return SimpleNamespace(
            segments=segments,
            language="en",
        )

    monkeypatch.setattr(cli, "_preflight_transcript", lambda _args: object())
    monkeypatch.setattr(cli, "_run_transcript", fake_run_transcript)
    _stub_cli_media_preflight(monkeypatch)

    cli.cmd_extract(
        SimpleNamespace(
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
            transcript_format="txt",
            no_speaker_detection=False,
        )
    )

    assert json.loads((out_dir / "transcript.json").read_text(encoding="utf-8")) == [
        {"start": 0.0, "end": 1.0, "text": "hello", "speaker": "SPEAKER_00"},
        {"start": 1.0, "end": 2.0, "text": "plain"},
    ]


def test_transcript_window_remains_text_only_with_speaker_labels():
    from keyframe.manifest import transcript_window

    assert transcript_window(
        [{"start": 0.0, "end": 2.0, "text": "hello", "speaker": "SPEAKER_00"}],
        1.0,
    ) == "hello"

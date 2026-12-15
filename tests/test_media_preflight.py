import json
import subprocess
from types import SimpleNamespace

import pytest

from keyframe.frame_preflight import (
    FramePreflightError,
    FrameRuntimePlatform,
    preflight_frame_runtime,
)
from keyframe.media_preflight import (
    MediaPreflightError,
    parse_ffprobe_payload,
    probe_media,
    resolve_extraction_mode,
)


def test_attached_art_video_does_not_enable_frames():
    probe = parse_ffprobe_payload(
        {
            "streams": [
                {
                    "codec_type": "video",
                    "codec_name": "mjpeg",
                    "width": 600,
                    "height": 600,
                    "disposition": {"attached_pic": 1},
                },
                {
                    "codec_type": "audio",
                    "codec_name": "aac",
                    "channels": 2,
                },
            ]
        }
    )

    assert not probe.has_usable_video
    assert probe.has_usable_audio
    mode = resolve_extraction_mode(probe, frames_only=False, transcript_only=False)
    assert not mode.do_frames
    assert mode.do_transcript

    with pytest.raises(MediaPreflightError, match="usable non-attached-picture"):
        resolve_extraction_mode(probe, frames_only=True, transcript_only=False)


def test_probe_media_wraps_ffprobe_json():
    def runner(command, **kwargs):
        assert command[:4] == ("ffprobe", "-v", "error", "-show_streams")
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(
                {
                    "streams": [
                        {
                            "codec_type": "video",
                            "codec_name": "h264",
                            "width": 1280,
                            "height": 720,
                        }
                    ]
                }
            ),
            stderr="",
        )

    probe = probe_media("recording.mp4", runner=runner)

    assert probe.has_usable_video
    assert not probe.has_usable_audio


def test_linux_x86_64_frame_preflight_requires_frames_and_usable_worker(tmp_path):
    import sys
    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    def failing_importer(name):
        raise ImportError(name)

    with pytest.raises(FramePreflightError, match="Linux frame dependencies"):
        preflight_frame_runtime(
            FrameRuntimePlatform("Linux", "x86_64"),
            importer=failing_importer,
            paddle_setup=lambda **_kw: PaddleWorkerSelection(
                status="cpu",
                distribution="paddlepaddle",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device="cpu",
                worker_python=sys.executable,
                venv_dir=str(tmp_path / "venv"),
                reason="ok",
            ),
        )

    # Missing/non-executable worker_python is rejected without importing paddleocr.
    with pytest.raises(FramePreflightError, match="Linux Paddle worker is unusable"):
        preflight_frame_runtime(
            FrameRuntimePlatform("Linux", "x86_64"),
            importer=lambda _name: object(),
            paddle_setup=lambda **_kw: PaddleWorkerSelection(
                status="cpu",
                distribution="paddlepaddle",
                version=PADDLE_VERSION,
                paddleocr_version=PADDLEOCR_VERSION,
                ocr_device="cpu",
                worker_python=str(tmp_path / "missing-python"),
                venv_dir=str(tmp_path / "venv"),
                reason="broken symlink",
            ),
        )


def test_linux_frame_preflight_sets_up_worker_without_importing_paddleocr(
    tmp_path,
):
    import os
    import sys
    from keyframe.paddle_runtime import PADDLE_VERSION, PADDLEOCR_VERSION, PaddleWorkerSelection

    before_env = dict(os.environ)
    events = []
    selection = PaddleWorkerSelection(
        status="gpu",
        distribution="paddlepaddle-gpu",
        version=PADDLE_VERSION,
        paddleocr_version=PADDLEOCR_VERSION,
        ocr_device="gpu:0",
        cuda_flavor="cu126",
        worker_python=sys.executable,
        venv_dir=str(tmp_path / "venv"),
        reason="ok",
    )

    def setup(**kwargs):
        events.append(("setup", kwargs.get("force")))
        return selection

    def importer(name):
        assert name != "paddleocr", "parent preflight must never load paddleocr"
        events.append(("import", name))
        return object()

    runtime = preflight_frame_runtime(
        FrameRuntimePlatform("Linux", "x86_64"),
        importer=importer,
        paddle_setup=setup,
    )

    assert events == [("setup", False), ("import", "keyframe.frames")]
    assert runtime.paddle_runtime is selection
    assert dict(os.environ) == before_env

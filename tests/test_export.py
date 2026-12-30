"""End-to-end export of a generated recording, with stand-in models."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys

import cv2
import numpy as np
from PIL import Image
import pytest

import keyframe.frames as frames_module
from keyframe import cli
from keyframe.media_preflight import probe_media
from keyframe.pipeline.config import KeyframeExtractionConfig
from keyframe.pipeline.orchestrator import extract_keyframes
from tests.test_controls import call_tile, caret, checkbox, countdown, cursor, moving_cursor, paper, radio


class _Clip:
    def __init__(self, **_kwargs):
        pass

    def embed_images(self, batch, batch_size=32):
        return np.array([[1.0, index] for index in range(len(batch))], dtype=np.float32)

    def cleanup(self):
        pass


class _Preloader:
    ocr_device = "cpu"
    paddle_runtime = None
    needs_ocr_verification = False

    def __getattr__(self, _name):
        return lambda *_args, **_kwargs: None


@pytest.fixture
def export(tmp_path, monkeypatch):
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("FFmpeg and ffprobe required")
    monkeypatch.setattr(frames_module, "CLIPEncoder", _Clip)
    monkeypatch.setattr(frames_module, "read_text", lambda image, _engine: [
        {"text": "Orders", "score": 0.99, "box": [0, 0, 60, 20]},
    ] if image.width == 1920 else [])

    def run(images: list[np.ndarray], limit: int = 400):
        video = tmp_path / f"generated-{limit}.mp4"
        height, width = images[0].shape
        result = subprocess.run([
            "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{width}x{height}", "-r", "2",
            "-i", "-", "-vf", "fps=10,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-y", str(video),
        ], input=b"".join(image.tobytes() for image in images), capture_output=True)
        if b"Unknown encoder" in result.stderr:
            pytest.skip("libx264 required")
        assert result.returncode == 0, result.stderr
        folder = tmp_path / f"extraction-{limit}"
        extract_keyframes(video, folder, KeyframeExtractionConfig(
            device="cpu", max_images=limit, frame_cache_dir=tmp_path,
            video_timing=probe_media(video).selected_video_timing,
        ), preloader=_Preloader())
        return folder, json.loads((folder / "diagnostics/manifest.json").read_text())

    return run


def options(chosen: int) -> np.ndarray:
    image = paper(False)
    for option in range(3):
        radio(image, 400 + 300 * option, 500, 11, option == chosen)
    return image


def chosen_in(path) -> int:
    with Image.open(path) as image:
        pixels = np.asarray(image.convert("L"))
    return int(np.argmin([pixels[498:503, 398 + 300 * option:403 + 300 * option].mean() for option in range(3)]))


SELECTIONS = [0] * 10 + [1, 2, 0, 1] + [0] * 10


def test_each_short_selection_has_a_correct_image_and_each_repeat_keeps_its_time(export):
    folder, manifest = export([options(chosen) for chosen in SELECTIONS])
    shown = {chosen_in(folder / frame["filename"]): frame for frame in manifest["frames"]}
    assert set(shown) == {0, 1, 2} and len(manifest["frames"]) == 3
    for option, frame in shown.items():
        for period in frame["occurrences"]:
            samples = range(int(period["start"] * 2), int(period["end"] * 2))
            assert {SELECTIONS[sample] for sample in samples} == {option}
    listed = [(row["time"], row["reason"]) for row in manifest["metadata"]["unsaved"]]
    assert (6.5, "same_screen") in listed


def test_limit_leaves_every_omitted_selection_discoverable_without_the_video(export, monkeypatch, capsys):
    images = [options(chosen) for chosen in SELECTIONS]
    full, limited = export(images)[1], export(images, limit=1)
    folder, manifest = limited
    assert len(manifest["frames"]) == 1
    assert manifest["metadata"]["selection"]["distinct_states"] == len(full["frames"])
    capsys.readouterr()
    monkeypatch.setattr(sys, "argv", ["keyframe", "evidence", str(folder), "--range", "0", "12", "--json"])
    cli.main()
    found = json.loads(capsys.readouterr().out)
    captured = manifest["frames"][0]["timestamp"]
    for time in (5.0, 5.5, 6.0, 6.5):
        assert time == captured or any(
            row["start"] <= time < row["end"] for row in found["candidates"] + found["changes"]
        ), time
    assert "over image limit" in (folder / "timeline.txt").read_text()


@pytest.mark.parametrize("marked", [False, True], ids=["check", "clear"])
def test_click_under_the_cursor_has_a_clear_image_on_each_side_and_its_covered_time(export, marked):
    pages = [paper(False), paper(False)]
    for image, state in zip(pages, (marked, not marked)):
        checkbox(image, 570, 250, 16, state)
    covered = [cursor(page, 572, 252) for page in pages]
    folder, manifest = export([pages[0]] * 8 + [covered[0]] * 3 + [covered[1]] * 3 + [pages[1]] * 8)
    before, after = manifest["frames"]
    assert before["timestamp"] < 4 and after["timestamp"] >= 7
    for frame, state in ((before, marked), (after, not marked)):
        with Image.open(folder / frame["filename"]) as image:
            assert (np.asarray(image.convert("L"))[255:262, 574:584].min() < 120) == state
    hidden = [row for row in manifest["metadata"]["unsaved"] if row["reason"] == "hidden_control"]
    assert [(row["start"], row["end"]) for row in hidden] == [(4.0, 7.0)]


@pytest.mark.parametrize("motion", [moving_cursor, caret, countdown, call_tile])
def test_motion_alone_saves_one_state_and_lists_few_changes(export, motion):
    base = paper(False)
    for row in range(4):
        checkbox(base, 570, 250 + 60 * row, 16, row == 2)
    _, manifest = export([motion(base, index) for index in range(60)])
    assert len(manifest["frames"]) <= 2
    unconfirmed = [row for row in manifest["metadata"]["unsaved"] if row["reason"] != "same_screen"]
    assert len(unconfirmed) <= 3, unconfirmed
    if motion is countdown:
        assert unconfirmed[0]["times"] == list(range(1, 20))

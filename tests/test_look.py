"""Generated clips only. Exercise the actual seek, sample and export paths."""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from keyframe import cli
from keyframe.look import MAX_RANGE_SECONDS, parse_time
from keyframe.regions import LARGE_CHANGE, region_change, signature


def _clip(tmp_path, levels, *, fps=2, filters="null"):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("ffmpeg and ffprobe required")
    path = tmp_path / 'test "video".mkv'
    pixels = b"".join(bytes([level]) * 320 * 176 * 3 for level in levels)
    subprocess.run([
        "ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", "320x176", "-r", str(fps), "-i", "-", "-vf", filters,
        "-fps_mode", "passthrough", "-c:v", "ffv1", str(path),
    ], input=pixels, check=True)
    return path


def _run(monkeypatch, capsys, path, *args):
    monkeypatch.setattr(sys, "argv", [
        "keyframe", "look", str(path), "-o", str(path.parent / "looks"), *args,
    ])
    cli.main()
    return capsys.readouterr().out


def test_times():
    assert parse_time("70:21.5") == parse_time("1:10:21.5") == parse_time("4221.5") == 4221.5
    for value in ("", "-2", "nan", "inf", "1:60", "0:60:21", "1:2:3:4"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_time(value)


@pytest.mark.parametrize("edge", [0, 304])
def test_change_at_screen_edge_in_both_directions(edge):
    image = Image.new("RGB", (320, 176), "white")
    a = signature(image)
    image.paste("black", (edge, 0, edge + 16, 48))
    b = signature(image)
    assert region_change(a, a) == 0
    assert region_change(a, b) == region_change(b, a) == 255 > LARGE_CHANGE


def test_range_keeps_first_and_biggest_changes_in_time_order(tmp_path, monkeypatch, capsys):
    path = _clip(tmp_path, [0, 20, 140, 140, 110, 255, 0])
    result = json.loads(_run(
        monkeypatch, capsys, path, "--range", "0", "00:02.5", "--max-frames", "3", "--json",
    ))
    assert result["sample_count"] == 6
    assert [frame["seconds"] for frame in result["frames"]] == [0, 1, 2.5]
    assert result["omitted_count"] == 2
    assert result["omitted_times"] == ["00:00:00.5", "00:00:02.0"]
    assert result["small_change_times"] == []
    for frame, expected in zip(result["frames"], (0, 140, 255), strict=True):
        with Image.open(frame["path"]) as image:
            assert image.format == "WEBP"
            assert image.size == (320, 176)
            assert image.getpixel((0, 0)) == (expected,) * 3


def test_range_default_limit_reports_skipped_times(tmp_path, monkeypatch, capsys):
    path = _clip(tmp_path, [0, 255] * 7)
    text = _run(monkeypatch, capsys, path, "--range", "0", "6.5")
    assert text.count(".webp") == 12
    assert "Omitted 2" in text
    assert "00:00:06.0, 00:00:06.5" in text


def test_range_static_and_repeated_queries(tmp_path, monkeypatch, capsys):
    video = _clip(tmp_path, [80] * 10, fps=4)
    previous = _run(monkeypatch, capsys, video, "--range", "0", "2")
    assert previous.count(".webp") == 1
    assert "No large changes detected" in previous
    assert "Possible small changes" not in previous
    second = _run(monkeypatch, capsys, video, "--range", "0", "2")
    assert previous != second
    assert Path(previous.splitlines()[0].split(maxsplit=1)[1]).is_file()


def test_changed_digit_is_not_reported_as_no_change(tmp_path, monkeypatch, capsys):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("ffmpeg and ffprobe required")
    for index in range(8):
        image = Image.new("RGB", (2560, 1400), "white")
        ImageDraw.Draw(image).text(
            (1200, 700), f"{6 if index < 4 else 0} records", fill="black", font=ImageFont.load_default(24),
        )
        image.save(tmp_path / f"{index}.png")
    video = tmp_path / "records.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-r", "2", "-i", str(tmp_path / "%d.png"),
        "-c:v", "mpeg4", "-q:v", "3", str(video),
    ], check=True)
    result = json.loads(_run(monkeypatch, capsys, video, "--range", "0", "3.5", "--json"))
    assert result["small_change_times"] == ["00:00:02.0"]
    assert "Possible small changes: 00:00:02.0" in _run(monkeypatch, capsys, video, "--range", "0", "3.5")


def test_folder_at_uses_actual_pts_without_model_imports(tmp_path):
    # First PTS is 3.0 seconds. Relative timestamps are 0, .25, .75, 1.0.
    video = _clip(tmp_path, [0, 50, 90, 140, 255], fps=4, filters="select='not(eq(n,2))',setpts=PTS+3/TB")
    folder = tmp_path / "extraction"
    folder.mkdir()
    (folder / "timeline.txt").write_text(f"# source {json.dumps(str(video))}\n", encoding="utf-8")
    command = (
        "import sys; from keyframe.cli import main; main(); "
        "assert not {'torch', 'transformers', 'open_clip', 'whisper', 'whisperx', 'av'} & sys.modules.keys()"
    )
    stdout = subprocess.check_output([
        sys.executable, "-c", command, "look", str(folder), "--at", "0.3",
        "-o", str(tmp_path), "--json",
    ], text=True)
    result = json.loads(stdout)
    assert result["source"] == str(video.resolve())
    [frame] = result["frames"]
    assert frame["seconds"] == 0.75
    assert frame["time"] == "00:00:00.75"
    assert Path(frame["path"]).name == "F001_00-00-00.75.webp"
    with Image.open(frame["path"]) as image:
        assert image.getpixel((0, 0)) == (140, 140, 140)


def test_range_no_frames_does_not_leak_next_one(tmp_path, monkeypatch, capsys):
    video = _clip(tmp_path, [0, 255, 0])
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, capsys, video, "--range", "0.1", "0.4")
    assert exc.value.code == 2
    assert "no decoded frame" in capsys.readouterr().err


def test_range_accepts_duration_copied_from_timeline(tmp_path, monkeypatch, capsys):
    # MP4 records the stream duration. Matroska can omit it entirely.
    clip = _clip(tmp_path, [0, 64, 255], fps=4)
    video = tmp_path / "rounded.mp4"
    subprocess.run([
        "ffmpeg", "-v", "error", "-i", str(clip), "-c:v", "mpeg4", str(video),
    ], check=True)
    result = json.loads(_run(
        monkeypatch, capsys, video, "--range", "0", "00:00:00.8", "--json",
    ))
    assert [frame["seconds"] for frame in result["frames"]] == [0, 0.5]
    for args in (("--range", "0", "0.81"), ("--at", "0.8")):
        with pytest.raises(SystemExit) as exc:
            _run(monkeypatch, capsys, video, *args)
        assert exc.value.code == 2
        assert "outside video duration" in capsys.readouterr().err


@pytest.mark.parametrize(("args", "message"), [
    (["--range", "0", str(MAX_RANGE_SECONDS + 1)], f"{MAX_RANGE_SECONDS} seconds"),
    (["--range", "1", "1"], "after start"),
    (["--at", "2", "--max-frames", "0"], "positive integer"),
    (["--at", "2", "--range", "2", "3"], "not allowed"),
    (["--at", "2"], "source header"),
])
def test_invalid_requests_fail_before_ffmpeg(tmp_path, monkeypatch, capsys, args, message):
    folder = tmp_path / "invalid"
    folder.mkdir()
    (folder / "timeline.txt").write_text("missing header", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, capsys, folder, *args)
    assert exc.value.code == 2
    assert message in capsys.readouterr().err

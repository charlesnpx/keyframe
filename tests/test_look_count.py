"""Consecutive frame lookup on small generated inputs."""
import json
from pathlib import Path
import shutil
import subprocess
from PIL import Image
import pytest

from keyframe.cli import _cmd_look
from keyframe.look import look


def video(tmp_path, filt, rate=60):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    src = tmp_path / "test.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", f"color=black:s=320x176:r={rate}:d=2", "-vf", filt,
        "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "1",
        "-crf", "0", "-g", "12", "-movie_timescale", "60000", str(src),
    ], check=True)
    return src


def pixel(frame):
    with Image.open(frame["path"]) as im:
        return im.getpixel((30, 30))[0]


def test_cli_count_keeps_duplicates_and_one_frame_change(tmp_path, capsys):
    path = video(tmp_path, "drawbox=t=fill:color=white:enable='eq(n,32)'")
    _cmd_look([str(path), "--at", "0.499", "--count", "6", "-o", str(tmp_path), "--json"])
    out = json.loads(capsys.readouterr().out)
    assert out["sample_count"] == len(out["frames"]) == 6
    assert not out["omitted_times"] and not out["small_change_times"]
    assert [x["seconds"] for x in out["frames"]] == [round(i / 60, 6) for i in range(30, 36)]
    assert [pixel(f) > 210 for f in out["frames"]] == [False, False, True, False, False, False]


def test_variable_intervals_nonzero_origin_match_points(tmp_path):
    path = video(tmp_path, "drawbox=t=fill:color=white:enable='eq(n,32)',"
                 "select='not(eq(n,31))',setpts=PTS+60")
    out = look(path, start=.484, end=None, count=4, limit=4, output=tmp_path)
    assert [x["seconds"] for x in out["frames"]] == [.5, .533333, .55, .566667]
    for x in out["frames"]:
        one = look(path, start=x["seconds"], end=None, limit=1, output=tmp_path)["frames"][0]
        assert x["time"] == one["time"]
        assert Path(x["path"]).read_bytes() == Path(one["path"]).read_bytes()


def test_count_returns_short_tail(tmp_path):
    path = video(tmp_path, "null", rate=25)
    result = look(path, start=1.911, end=None, limit=4, count=4, output=tmp_path)
    assert [x["seconds"] for x in result["frames"]] == [1.92, 1.96]
    assert "2 of 4" in result["notices"][0]


@pytest.mark.parametrize("args", [
    ["--range", "0", "1", "--count", "2"], ["--at", "0", "--count", "0"],
    ["--at", "0", "--count", "13", "--max-frames", "20"],
    ["--at", "0", "--count", "8", "--max-frames", "2"],
])
def test_count_limits_checked_before_file_access(args, capsys):
    with pytest.raises(SystemExit):
        _cmd_look(["missing.mp4", *args])
    assert "--count" in capsys.readouterr().err


def test_count_preserves_duplicate_and_colliding_pts_frames(tmp_path):
    if not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")):
        pytest.skip("FFmpeg and ffprobe required")
    # Three distinct colored frames whose sub-microsecond PTS values collide at 1.000000 s.
    src = tmp_path / "colliding_pts.mp4"
    vf = (
        "drawbox=x=10:y=10:w=100:h=100:t=fill:color=red:enable='eq(n,1)',"
        "drawbox=x=10:y=10:w=100:h=100:t=fill:color=blue:enable='eq(n,2)',"
        "drawbox=x=10:y=10:w=100:h=100:t=fill:color=green:enable='eq(n,3)',"
        "settb=1/10000000,setpts='if(eq(N,0),0,if(eq(N,1),10000000,if(eq(N,2),10000001,10000002)))'"
    )
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", "color=black:s=320x176:r=1:d=4", "-vf", vf,
        "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "1",
        "-crf", "0", "-g", "1", "-video_track_timescale", "10000000", str(src),
    ], check=True)
    result = look(src, start=0.0, end=None, limit=12, output=tmp_path, count=4)
    assert len(result["frames"]) == 4
    assert [f["seconds"] for f in result["frames"]] == [0.0, 1.0, 1.0, 1.0]
    pixels = []
    for f in result["frames"]:
        with Image.open(f["path"]) as im:
            pixels.append(im.getpixel((30, 30)))
    # Frame 0 black, frame 1 red-dominant, frame 2 blue-dominant, frame 3 green-dominant
    assert pixels[0] == (0, 0, 0)
    assert pixels[1][0] > 200 and pixels[1][2] < 30
    assert pixels[2][2] > 200 and pixels[2][0] < 30
    assert pixels[3][1] > 100 and pixels[3][0] < 30 and pixels[3][2] < 30

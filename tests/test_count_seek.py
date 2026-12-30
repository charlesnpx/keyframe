"""Seek boundaries for explicit consecutive frame requests."""
import json
import shutil
import subprocess

from PIL import Image
import pytest

from keyframe.cli import _cmd_look
from keyframe.look import _group_times, look


pytestmark = pytest.mark.skipif(
    not all(shutil.which(x) for x in ("ffmpeg", "ffprobe")), reason="FFmpeg and ffprobe required",
)


def make(src, filt, duration=4):
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi",
        "-i", f"color=black:s=320x176:r=1:d={duration}", "-vf", filt,
        "-fps_mode", "passthrough", "-c:v", "libx264", "-threads", "1",
        "-crf", "0", "-g", "1", "-video_track_timescale", "10000000", str(src),
    ], check=True)


def pixel(frame):
    with Image.open(frame["path"]) as im:
        return im.getpixel((30, 30))[0]


@pytest.mark.parametrize("suffix,pts", [
    ("mp4", "settb=1/10000000,setpts='if(eq(N,0),0,if(eq(N,1),9999996,if(eq(N,2),10000000,10000001)))'"),
    ("mkv", "setpts='min(1,N)'"),
])
def test_count_seek_keeps_first_frame_rounded_up_to_request(tmp_path, suffix, pts):
    src = tmp_path / f"rounded.{suffix}"
    # All frames are keyframes. The white frame at 0.9999996 rounds to 1.0.
    # An input seek to 1.0 can skip it and jump straight to the black frame.
    make(src, "drawbox=t=fill:color=white:enable='eq(n,1)'," + pts)
    sequential = look(src, start=0, end=None, count=4, limit=4, output=tmp_path)["frames"][1:]
    assert len(sequential) == 3 and pixel(sequential[0]) > 210
    assert all(f["seconds"] == 1.0 for f in sequential)
    for n in (1, 3):
        frames = look(src, start=1, end=None, count=n, limit=4, output=tmp_path)["frames"]
        assert [pixel(f) for f in frames] == [pixel(f) for f in sequential[:n]]


def test_explicit_count_obeys_sixty_second_limit_even_for_one(tmp_path, capsys):
    path = tmp_path / "gap.mp4"
    make(path, "setpts=PTS*71", duration=4)
    for n in (1, 2):
        with pytest.raises(SystemExit):
            _cmd_look([str(path), "--at", "1", "--count", str(n), "-o", str(tmp_path)])
        assert "no decoded frame in the requested interval" in capsys.readouterr().err
        _cmd_look([str(path), "--at", "11", "--count", str(n), "-o", str(tmp_path), "--json"])
        assert [f["seconds"] for f in json.loads(capsys.readouterr().out)["frames"]] == [71.0]


def test_only_tagged_ordered_frame_headers_can_label_images():
    log = (
        b"frame:0    pts:-1000000   pts_time:-1\nkf_preroll=1\n"
        b"frame:0    pts:10         pts_time:0.00001\nkf_seq=1\n"
        b"frame:1    pts:1000       pts_time:0.001\nkf_seq=1\n"
        b"frame:2    pts:1000       pts_time:0.001\nkf_seq=1\n"
    )
    assert _group_times(log, 2) == [10, 1000]
    assert _group_times(log.replace(b"\n", b"\r\n"), 3) == [10, 1000, 1000]
    with pytest.raises(ValueError, match="timestamps"):
        _group_times(log.replace(b"pts:1000", b"pts:NOPTS", 1), 2)

"""Evidence and lookup precision checks on generated inputs."""
import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image
import pytest

from keyframe.evidence import find_evidence, format_evidence
from keyframe.look import look, parse_time
from keyframe.timeline import precise_stamp


def _archive(folder, instant):
    src = folder / "example.mp4"
    src.touch()
    path = folder / "diagnostics" / "manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps({
        "metadata": {"source": str(src), "duration": 3, "unsaved": []},
        "frames": [{"filename": "test.webp", "timestamp": instant,
                    "occurrences": [{"start": 0, "end": 2, "match_reason": "same_screen"},
                                    {"start": 2, "end": 3, "match_reason": "same_text"}]}],
    }))


def test_fractional_microsecond_print_and_lookup_agree(tmp_path):
    t = 1 / 640
    _archive(tmp_path, t)
    when = parse_time(precise_stamp(t))
    assert [item["image"] for item in find_evidence(tmp_path, when, when)["captures"]] == ["F001"]


def test_endpoint_can_end_a_range_but_is_not_a_picture(tmp_path):
    _archive(tmp_path, 1)
    assert "--range" in find_evidence(tmp_path, 1, 3)["inspect"]
    with pytest.raises(ValueError, match="end of the recording"):
        find_evidence(tmp_path, 3, 3)


def test_candidate_reuse_must_not_imply_a_second_observation(tmp_path):
    _archive(tmp_path, 1)
    found = find_evidence(tmp_path, 1.5, 2.5)
    assert not found["captures"] and len(found["candidates"]) == 2
    assert "second visit" in format_evidence(found)
    assert all(item["direct_evidence"] is False for item in found["candidates"])


def _clip(folder, filt):
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        pytest.skip("Requires FFmpeg and ffprobe")
    video = folder / "test.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=320x176:r=60:d=1",
        "-vf", filt, "-fps_mode", "passthrough", "-threads", "1", "-c:v", "libx264", "-crf", "0", str(video),
    ], check=True)
    return video


def _pixel(frame):
    with Image.open(frame["path"]) as image:
        return image.getpixel((33, 33))[0]


def test_small_change_time_opens_the_actual_frame(tmp_path):
    clip = _clip(tmp_path, "drawbox=x=32:y=32:w=4:h=4:t=fill:color=white:enable='eq(n,34)'")
    found = look(clip, start=0.066667, end=0.99, limit=12, output=tmp_path)
    [hint] = found["small_change_times"]
    [frame] = look(clip, start=parse_time(hint), end=None, limit=1, output=tmp_path)["frames"]
    assert _pixel(frame) > 240, (hint, frame)
    assert frame["seconds"] == 0.566667 and frame["time"] == hint
    assert hint.replace(":", "-") in Path(frame["path"]).name


def test_omitted_time_opens_the_actual_frame(tmp_path):
    clip = _clip(tmp_path, "drawbox=t=fill:color=white:enable='eq(n,34)'")
    found = look(clip, start=0.066667, end=0.99, limit=1, output=tmp_path)
    [hint] = found["omitted_times"]
    [frame] = look(clip, start=parse_time(hint), end=None, limit=1, output=tmp_path)["frames"]
    assert _pixel(frame) > 240, (hint, frame)


def test_sampling_alone_cannot_disprove_a_brief_change(tmp_path):
    clip = _clip(tmp_path, "drawbox=t=fill:color=white:enable='between(n,12,23)'")
    found = look(clip, start=0, end=0.99, limit=12, output=tmp_path)
    assert found["sample_count"] == 2 and len(found["frames"]) == 1
    assert _pixel(found["frames"][0]) < 10
    assert any("between samples" in message for message in found["notices"])
    [other] = look(clip, start=0.25, end=None, limit=1, output=tmp_path)["frames"]
    assert _pixel(other) > 240

"""Inspect a bounded part of the original video without initializing any models."""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image

from keyframe.media_preflight import probe_media, resolve_readable_media_file
from keyframe.regions import GRID_H, GRID_W, LARGE_CHANGE, SMALL_PIXELS, region_change, signature, small_change
from keyframe.timeline import _micros, lookup_time, precise_stamp, stamp


MAX_RANGE_SECONDS = 60
MICROSECONDS = 1_000_000


def parse_time(value: str) -> float:
    """Accept seconds, elapsed minutes and seconds, or hours, minutes and seconds."""
    if re.fullmatch(r"(?:[0-9]+:){0,2}[0-9]+(?:\.[0-9]+)?", value):
        parts = [Decimal(piece) for piece in value.split(":")]
        seconds = sum(piece * 60**i for i, piece in enumerate(reversed(parts)))
        if seconds < 2**63 / MICROSECONDS and all(piece < 60 for piece in parts[1:]):
            return float(seconds)
    raise argparse.ArgumentTypeError("use nonnegative seconds, MM:SS or HH:MM:SS.s")


def _resolve_source(path: Path) -> Path:
    if path.is_dir():
        timeline = path / "timeline.txt"
        with timeline.open(encoding="utf-8") as file:
            header = file.readline()
        if not header.startswith("# source "):
            raise ValueError(f"missing source header in {timeline}")
        try:
            source = json.loads(header.removeprefix("# source "))
        except json.JSONDecodeError:
            raise ValueError(f"invalid source header in {timeline}") from None
        if not isinstance(source, str) or not Path(source).is_absolute():
            raise ValueError(f"expected an absolute source path in {timeline}")
        path = Path(source)
    return resolve_readable_media_file(path)


def _tail_frame_time(
    video: Path,
    stream_index: int,
    origin_frac: Fraction,
    time_base: Fraction | None,
    search_from: float,
) -> float | None:
    """Read packet PTS values near the end of a stream without decoding video frames."""
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error",
                "-select_streams", str(stream_index),
                "-read_intervals", f"{max(0.0, search_from):.6f}%",
                "-show_entries", "packet=pts,pts_time",
                "-of", "json", str(video),
            ],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    try:
        packets = json.loads(result.stdout).get("packets") or []
    except json.JSONDecodeError:
        return None
    times: list[float] = []
    for pkt in packets:
        raw_pts = pkt.get("pts")
        if raw_pts is not None and time_base is not None:
            try:
                times.append(lookup_time(Fraction(int(raw_pts)) * time_base - origin_frac))
                continue
            except (TypeError, ValueError):
                pass
        raw_time = pkt.get("pts_time")
        if raw_time is not None:
            try:
                times.append(lookup_time(Fraction(Decimal(str(raw_time))) - origin_frac))
            except (TypeError, ValueError):
                pass
    return max(times) if times else None


def _group_times(log: bytes, size: int) -> list[int]:
    """Read only kf_seq timestamps. A missing frame must never relabel later images."""
    headers = re.finditer(rb"(?m)^frame:(\d+)\s+pts:(-?\d+)\b[^\n]*\nkf_seq=1\r?$", log)
    times = []
    for index in range(size):
        match = next(headers, None)
        if match is None or int(match[1]) != index:
            raise ValueError(f"ffmpeg did not report timestamps for all {size} decoded frames")
        times.append(int(match[2]))
    return times


def _sample(video: Path, work: Path, start: float, end: float | None, *, count: int | None = None) -> list[tuple[float, Path]]:
    probe = probe_media(video)
    stream = probe.selected_video_stream
    if stream is None or stream.video_timing is None:
        raise ValueError(f"no video stream in {video}")
    stream_index = probe.streams.index(stream)
    timing = stream.video_timing
    time_base = Fraction(timing.time_base) if timing.time_base else None
    if stream.start_pts is not None and time_base is not None:
        origin_frac = Fraction(stream.start_pts) * time_base
    else:
        origin_frac = Fraction(Decimal(str(timing.stream_start_seconds or 0.0)))
    if timing.duration_ts is not None and time_base is not None:
        duration = lookup_time(Fraction(timing.duration_ts) * time_base)
    elif timing.duration_seconds is not None:
        duration = lookup_time(timing.duration_seconds)
    else:
        duration = None

    # Allow rounded timeline duration endpoints and real captures that extend
    # past nominal stream duration without clamping away real tail frames.
    effective_duration = duration
    if duration is not None and end is not None:
        needs_tail_check = start > duration or (end > duration and end != parse_time(stamp(duration)))
        if needs_tail_check:
            tail = _tail_frame_time(
                video, stream_index, origin_frac, time_base, float(origin_frac) + max(0.0, duration - 1.0),
            )
            if tail is not None and tail > duration:
                effective_duration = tail
            if start > effective_duration or (
                end > effective_duration and end != parse_time(stamp(effective_duration))
            ):
                raise ValueError(f"request outside video duration {precise_stamp(effective_duration)}")

    # Input seek keeps short requests fast even at the end of a long recording.
    # Seek to a keyframe and trim by absolute PTS ourselves. FFmpeg's default
    # accurate seek can apply the stream start offset twice with -copyts.
    # Express real presentation timestamps relative to the request, in microseconds.
    # Using a relative offset also keeps image2's integer frame names small.
    start_us = _micros(start)
    offset_us = math.floor((origin_frac + Fraction(start_us, MICROSECONDS)) * MICROSECONDS)
    # A keyframe just below the requested microsecond can round up to it.
    # On finer time bases, include that tick before trimming in microseconds.
    if time_base is not None and time_base < Fraction(1, MICROSECONDS):
        offset_us = max(0, offset_us - 1)
    # Subtract the stream origin before rounding to microseconds. Separately
    # rounding two timestamps can shift a frame across a point query by 1 µs.
    if stream.start_pts is not None and timing.time_base:
        zero = "0" if stream.start_pts == 0 else f"round(({stream.start_pts})*({timing.time_base})/TB)"
    else:
        zero = f"round(({float(origin_frac):.9f})/TB)"
    filters = [f"setpts=PTS-({zero})", "settb=AVTB", f"setpts=PTS-({start_us})"]
    if end is None:
        filters.append(f"trim=start_pts=0:end_pts={MAX_RANGE_SECONDS * MICROSECONDS + 1}"
                       if count is not None else "trim=start_pts=0")
    else:
        # Take the first real frame per half-second bucket. Trim uses an
        # exclusive upper bound, so include the endpoint by adding 1 µs.
        stop = _micros(end) - start_us + 1
        filters.extend([
            f"trim=start_pts=0:end_pts={stop}",
            "select='isnan(prev_selected_pts)+gt(floor(pts/500000),floor(prev_selected_pts/500000))'",
        ])
    use_seq = count is not None and count > 1
    if use_seq:
        # Sequential filenames prevent frames with identical or sub-microsecond
        # colliding PTS values from overwriting one another in image2 output.
        # Add a tag so metadata=mode=print emits frame headers even on frames
        # without existing metadata entries.
        filters.extend([
            "metadata=mode=add:key=kf_seq:value=1",
            "metadata=mode=print:key=kf_seq:file=-",
        ])
    seek = (
        ["-seek_timestamp", "1", "-noaccurate_seek", "-ss", f"{offset_us / MICROSECONDS:.6f}"]
        if offset_us > 0
        else []
    )
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", *seek,
        "-threads", "4", "-i", str(video), "-map", f"0:{stream_index}",
        "-filter_threads", "1", "-vf", ",".join(filters),
        "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
    ]
    if not use_seq:
        command.extend(["-frame_pts", "1"])
    command.extend(["-threads", "2", "-c:v", "png", "-compression_level", "1"])
    if end is None:
        command.extend(["-frames:v", str(count or 1)])
    command.append("%06d.png" if use_seq else "%d.png")
    try:
        result = subprocess.run(command, cwd=work, capture_output=True, timeout=120)
    except subprocess.TimeoutExpired:
        raise ValueError("ffmpeg timed out. Try a shorter range.") from None
    if result.returncode:
        detail = result.stderr.decode(errors="replace").strip()
        raise ValueError(f"ffmpeg failed to read {video}: {detail}")
    if use_seq:
        pngs = sorted(work.glob("*.png"))
        # FFmpeg can filter ahead of the encoder. Pair output files only with
        # the corresponding consecutive, tagged frames in presentation order.
        times = _group_times(result.stdout, len(pngs))
        samples = [((start_us + rel_us) / MICROSECONDS, path) for rel_us, path in zip(times, pngs, strict=True)]
    else:
        samples = sorted(
            ((start_us + int(path.stem)) / MICROSECONDS, path)
            for path in work.glob("*.png")
        )
    if not samples:
        if effective_duration is not None and start >= effective_duration:
            raise ValueError(f"request outside video duration {precise_stamp(effective_duration)}")
        raise ValueError("no decoded frame in the requested interval")
    return samples


def _rank(samples: list[tuple[float, Path]], limit: int):
    """Keep the first sample and the largest changes. List possible small changes separately."""
    changes = []
    small = []
    previous = previous_gray = previous_color = previous_rgb = None
    for seconds, path in samples:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
        gray = rgb.convert("L")
        current, current_gray = signature(gray), np.asarray(gray)
        color = np.asarray(rgb.resize((GRID_W, GRID_H), Image.Resampling.BOX))
        if previous is not None:
            # Score every transition on the same scale before applying the
            # threshold. Crossing it in brightness must not discard color.
            brightness = region_change(previous, current)
            channel = max(region_change(previous_color[:, :, i], color[:, :, i]) for i in range(3))
            score = max(brightness, 0.5 * channel)
            if score >= LARGE_CHANGE:
                changes.append((score, seconds, path))
            elif small_change(previous_gray, current_gray) >= SMALL_PIXELS or any(
                small_change(np.asarray(previous_rgb.getchannel(c)), np.asarray(rgb.getchannel(c))) >= SMALL_PIXELS
                for c in "RGB"
            ):
                small.append(seconds)
        previous, previous_gray = current, current_gray
        previous_color, previous_rgb = color, rgb
    changes.sort(key=lambda change: -change[0])
    chosen = [samples[0]] + sorted((t, p) for _, t, p in changes[:limit - 1])
    omitted = sorted(t for _, t, _ in changes[limit - 1:])
    return chosen, omitted, small


def look(
    path: Path, *, start: float, end: float | None, limit: int, output: Path | None, count: int | None = None,
) -> dict:
    if count is not None and end is not None:
        raise ValueError("--count requires --at")
    if limit < 1:
        raise ValueError("max-frames must be a positive integer")
    if count is not None and not 1 <= count <= min(limit, 12):
        raise ValueError("--count must be 1 to 12 and cannot exceed --max-frames")
    start = lookup_time(start)
    if end is not None:
        end = lookup_time(end)
        if end <= start:
            raise ValueError("range end must be after start")
        if round(end - start, 6) > MAX_RANGE_SECONDS:
            raise ValueError(f"range limit is {MAX_RANGE_SECONDS} seconds. Request a shorter interval.")
    video = _resolve_source(path)
    with tempfile.TemporaryDirectory(prefix="keyframe-look-samples-") as raw:
        samples = _sample(video, Path(raw), start, end, count=count)
        if end is None:
            # Point queries preserve each observation, even identical frames.
            chosen, omitted, small = samples, [], []
        else:
            chosen, omitted, small = _rank(samples, limit)
        if output is not None:
            output.mkdir(parents=True, exist_ok=True)
        # A unique directory keeps queries separate, even for repeated requests.
        directory = Path(tempfile.mkdtemp(prefix="keyframe-look-", dir=output)).resolve()

        def save_frame(item):
            index, (seconds, source) = item
            label = precise_stamp(seconds)
            target = directory / f"F{index:03}_{label.replace(':', '-')}.webp"
            with Image.open(source) as image:
                image.save(target, format="WEBP", lossless=True, method=0)
            return {"time": label, "seconds": seconds, "path": str(target)}

        try:
            with ThreadPoolExecutor(max_workers=3) as pool:
                frames = list(pool.map(save_frame, enumerate(chosen, 1)))
        except BaseException:
            shutil.rmtree(directory, ignore_errors=True)
            raise

    notices = []
    if count is not None and count > 1:
        notices.append(
            f"Returned {len(frames)} of {count} requested frames in presentation order, "
            f"starting at or after {precise_stamp(start)}. No ranking. Cite the returned times."
        )
        if len(frames) < count:
            notices.append(f"Fewer frames returned. Check the actual times and the {MAX_RANGE_SECONDS} s limit.")
    if end is not None:
        notices.append("State what the inspected frames show. A brief event can occur between samples.")
        if len(samples) == 1:
            notices.append("Only one sample in range. No comparison possible.")
        elif len(chosen) == 1 and not omitted:
            notices.append("No large changes detected among sampled frames.")
        if omitted:
            count = len(omitted)
            noun = "change" if count == 1 else "changes"
            notices.append(f"Omitted {count} {noun}. Narrow the range for more detail.")
        if small:
            notices.append(
                "Possible small changes, such as a number, a checkbox or the cursor. "
                "Compare those times with --at."
            )
        notices.append(
            f"Returned {len(frames)} of {len(samples)} samples. Half-second buckets begin at the range start. "
            "Only the first frame in each nonempty bucket is sampled. Ranking can drop a sampled change. "
            "Use --at for a specific moment."
        )
    return {
        "source": str(video),
        "sample_count": len(samples),
        "sample_times": [precise_stamp(t) for t, _ in samples],
        "frames": frames,
        "omitted_count": len(omitted),
        "omitted_times": [precise_stamp(t) for t in omitted],
        "small_change_times": [precise_stamp(t) for t in small],
        "notices": notices,
    }

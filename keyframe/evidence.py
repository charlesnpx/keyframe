"""Find what an extraction can show about a time or a range. This needs no video and no models."""

from __future__ import annotations

import json
import shlex
from pathlib import Path

from keyframe.pipeline.contracts import period_contains, period_intersects
from keyframe.timeline import describe_change, lookup_time, precise_stamp

LOOK_SECONDS = 60
MATCHES = ("same_screen", "same_text")


def _read_manifest(folder: Path) -> tuple[Path, dict]:
    paths = [folder / "frames/diagnostics/manifest.json", folder / "diagnostics/manifest.json"]
    path = next((path for path in paths if path.is_file()), None)
    if path is None:
        raise ValueError(f"no diagnostics/manifest.json in {folder}")
    return path.parent.parent, json.loads(path.read_text(encoding="utf-8"))


def _uncovered(
    first: float, last: float, links: list[tuple[float, float]], *, include_last: bool,
) -> list[dict]:
    """Subtract linked half-open periods and single points from the requested range."""
    gaps = []
    cursor, include_cursor = first, True

    def gap_until(stop: float, inclusive: bool) -> None:
        if cursor < stop or (cursor == stop and include_cursor and inclusive):
            gaps.append({
                "start": cursor, "end": stop,
                "start_inclusive": include_cursor, "end_inclusive": inclusive,
            })

    for begin, stop in sorted(links):
        if begin > last or cursor > last:
            break
        if stop < cursor or (stop == cursor and begin < stop):
            continue
        gap_until(begin, False)
        # A period ends just before stop. A point occupies stop itself.
        cursor, include_cursor = stop, begin < stop
    gap_until(last, include_last)
    return gaps


def find_evidence(folder: Path, start: float, end: float) -> dict:
    """List the images that were captured in a range, the images that can cover it, and the changes without an image.

    Only a capture shows the screen at its own time. Every other image is linked by an
    approximate comparison, and `basis` names it. `conflicts` are listed changes in the same period.
    """
    if end < start:
        raise ValueError("range end must not be before start")
    images, manifest = _read_manifest(folder)
    frames, metadata = manifest["frames"], manifest["metadata"]
    # Use the same time base as 'look'. A decoded timestamp can contain
    # fractions of a microsecond that do not survive a CLI round trip.
    start, end = lookup_time(start), lookup_time(end)
    # A stream's nominal duration can equal or precede its last capture.
    # Only an actual capture can establish an image at the final endpoint.
    last_capture = max((lookup_time(frame["timestamp"]) for frame in frames), default=-1.0)
    duration = max(lookup_time(metadata["duration"]), last_capture)
    if start > duration or (start == duration and start != last_capture):
        raise ValueError(f"no capture at or beyond the end of the recording, {precise_stamp(duration)}")
    # A rounded display label cannot turn an adjacent capture into direct evidence.
    first, last = start, min(end, duration)
    periods = [(lookup_time(period["start"]), lookup_time(period["end"]))
               for frame in frames for period in frame["occurrences"]]

    def image(number: int) -> dict:
        frame = frames[number - 1]
        return {
            "image": f"F{number:03}", "path": str(images / frame["filename"]), "captured": frame["timestamp"],
        }

    changes = sorted((
        {
            "time": time, "start": begin, "end": stop, "reason": change["reason"], "area": change["area"],
            "related": image(change["image"]) if change["image"] else None,
        }
        for change in metadata["unsaved"] if change["reason"] not in MATCHES
        for time, (begin, stop) in zip(change["times"], change["periods"], strict=True)
        if first <= lookup_time(time) <= last or period_intersects(lookup_time(begin), lookup_time(stop), first, last)
    ), key=lambda change: change["time"])
    capture_times = {lookup_time(frame["timestamp"]) for frame in frames}
    captures, candidates = [], []
    for number, frame in enumerate(frames, 1):
        captured = first <= lookup_time(frame["timestamp"]) <= last
        if captured:
            captures.append({**image(number), "point_only": True})
        for period in frame["occurrences"]:
            begin, stop = period["start"], period["end"]
            own = period_contains(lookup_time(begin), lookup_time(stop), lookup_time(frame["timestamp"]))
            if not period_intersects(lookup_time(begin), lookup_time(stop), first, last):
                continue
            if captured and own:
                if lookup_time(begin) < lookup_time(stop):
                    captures[-1]["point_only"] = False
                    if first != last:
                        captures[-1].update(start=begin, end=stop)
                continue
            candidates.append({
                **image(number), "start": begin, "end": stop,
                "basis": "text" if period["match_reason"] == "same_text" else "visual",
                "captured_in_period": own, "direct_evidence": False,
                "conflicts": [
                    change for change in changes
                    if begin < change["end"] and change["start"] < stop or begin <= change["time"] < stop
                ],
            })
    nearest = []
    if not captures and not candidates:
        before = [number for number, frame in enumerate(frames, 1) if lookup_time(frame["timestamp"]) < first]
        nearest = [image(number) for number in (*before[-1:], len(before) + 1) if number <= len(frames)]
    candidates.sort(key=lambda candidate: (candidate["start"], candidate["basis"] == "text"))

    uncovered_intervals = _uncovered(
        first, last, [*periods, *((t, t) for t in capture_times)],
        include_last=last < duration or last == last_capture,
    )
    without_image = [(gap["start"], gap["end"]) for gap in uncovered_intervals]
    return {
        "start": first, "end": last, "captures": captures, "candidates": candidates, "changes": changes,
        "without_image": without_image, "uncovered_intervals": uncovered_intervals,
        "nearest": nearest, "inspect": _inspect(folder, Path(metadata["source"]), first, last),
    }


def _inspect(folder: Path, source: Path, start: float, end: float) -> str | None:
    """Return the command that shows the original frames, if the video is available."""
    if not source.is_file():
        return None
    # Use fixed-point seconds at the precision supported by the video reader.
    # Six significant digits can round forward to the next frame on a long video.
    when = f"--at {start:.6f}"
    if lookup_time(end - start) > 0:
        when = f"--range {start:.6f} {min(end, start + LOOK_SECONDS):.6f}"
    return f"keyframe look {shlex.quote(str(folder))} {when}"


def _span(start: float, end: float) -> str:
    return precise_stamp(start) if start == end else f"{precise_stamp(start)} to {precise_stamp(end)}"


def _interval(item: dict) -> str:
    if item["start"] == item["end"]:
        return precise_stamp(item["start"])
    left = "[" if item["start_inclusive"] else "("
    right = "]" if item["end_inclusive"] else ")"
    return f"{left}{precise_stamp(item['start'])}, {precise_stamp(item['end'])}{right}"


def format_evidence(found: dict) -> str:
    """Write one line for each result. The first words say how strong it is."""
    lines = [f"{_span(found['start'], found['end'])}"]
    if found["start"] != found["end"]:
        lines.append("Report what the samples show. Events between observations may be missed.")
    for item in found["captures"]:
        lines.append(f"captured   {item['image']} at {precise_stamp(item['captured'])}  {item['path']}")
        if "start" in item and item["start"] != item["end"]:
            lines.append(f"           estimated visual period [{precise_stamp(item['start'])}, {precise_stamp(item['end'])})")
        elif item.get("point_only"):
            lines.append(f"           point capture only; verifies {precise_stamp(item['captured'])} alone, no linked period")
    if not found["captures"]:
        lines.append("captured   no image at this time" if found["start"] == found["end"] else "captured   no image in this range")
    if found["candidates"]:
        lines.append("Similarity leads only. Each image verifies its capture time alone. "
                     "Reusing it cannot establish a second visit, order or duration.")
    for item in found["candidates"]:
        basis = "text comparison only, visual state unverified" if item["basis"] == "text" else "similar picture"
        if not item["captured_in_period"]:
            basis += ", captured in another period"
        lines.append(
            f"lead only  {item['image']} captured {precise_stamp(item['captured'])}  "
            f"estimated match {_span(item['start'], item['end'])}, "
            f"{basis}  {item['path']}"
        )
        reasons = dict.fromkeys(describe_change(change) for change in item["conflicts"])
        if reasons:
            lines.append(f"           uncertain: {', '.join(reasons)} in the same period")
    for change in found["changes"]:
        area = change["area"]
        place = f"  at x {area[0]}-{area[2]}, y {area[1]}-{area[3]}" if area else ""
        lines.append(
            f"not saved  {precise_stamp(change['time'])}  {describe_change(change)}  "
            f"{_span(change['start'], change['end'])}{place}"
        )
    intervals = found.get("uncovered_intervals")
    if intervals:
        lines.append("no linked image  " + ", ".join(_interval(item) for item in intervals))
    elif found["without_image"]:
        lines.append("no linked image  " + ", ".join(_span(*gap) for gap in found["without_image"]))
    if found["nearest"]:
        lines.append("nearest    " + ", ".join(
            f"{item['image']} at {precise_stamp(item['captured'])}" for item in found["nearest"]
        ) + ", not linked to this time")
    if not found["changes"]:
        lines.append("No unsaved change is listed. This does not prove that the screen stayed the same.")
    lines.append(
        f"Inspect the source with {found['inspect']}" if found["inspect"]
        else "The source video is not available, so only the saved images can be checked."
    )
    if found["inspect"] and lookup_time(found["end"] - found["start"]) > LOOK_SECONDS:
        lines.append(f"This command checks only the first {LOOK_SECONDS} seconds. Split the remaining range.")
    return "\n".join(lines)

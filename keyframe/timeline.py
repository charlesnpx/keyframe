"""Text interfaces to an extraction. No model or device imports."""

from __future__ import annotations

import hashlib
import json
import math
import re
import subprocess
from bisect import bisect_left, bisect_right
from collections import Counter
from decimal import Decimal, ROUND_HALF_UP
from fractions import Fraction
from importlib import metadata
from itertools import pairwise
from pathlib import Path
from typing import Iterable

from keyframe.artifacts import atomic_write_text

GAP_SECONDS = 30
MAX_SPEECH_ROW_SECONDS = 20
TRANSCRIPT_GAP_SECONDS = 2
MAX_HINT = 120
MAX_UNSAVED = 5
UNCONFIRMED = ("possible_change", "hidden_control", "brief")


def stamp(seconds: float) -> str:
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("time must be finite and non-negative")
    hours, remainder = divmod(math.floor(seconds * 10 + 0.5), 36000)
    minutes, tenths = divmod(remainder, 600)
    return f"{hours:02}:{minutes:02}:{tenths // 10:02}.{tenths % 10}"


def _micros(seconds: int | float | Decimal | Fraction) -> int:
    """Match FFmpeg's half-away-from-zero rescaling of elapsed timestamps."""
    if isinstance(seconds, Fraction):
        num, den = seconds.numerator, seconds.denominator
        scaled = abs(num) * 1_000_000
        rounded = (scaled * 2 + den) // (2 * den)
        return -rounded if num < 0 else rounded
    # Direct float multiplication can push an exact decimal tie just below
    # the cutoff, e.g. 0.5046875 * 1e6 gives 504687.49999999994.
    value = seconds.scaleb(6) if isinstance(seconds, Decimal) else Decimal(str(seconds)).scaleb(6)
    return int(value.to_integral_value(rounding=ROUND_HALF_UP))


def lookup_time(seconds: int | float | Decimal | Fraction) -> float:
    """Use the same microsecond rounding for display and comparison."""
    return _micros(seconds) / 1_000_000


def precise_stamp(seconds: float) -> str:
    """Keep sub-tenth boundaries when a time will be used for another lookup."""
    micros = _micros(seconds)
    hours, remainder = divmod(micros, 3_600_000_000)
    minutes, remainder = divmod(remainder, 60_000_000)
    whole, fraction = divmod(remainder, 1_000_000)
    decimal = f"{fraction:06}".rstrip("0") or "0"
    return f"{hours:02}:{minutes:02}:{whole:02}.{decimal}"


def frame_name(index: int, seconds: float) -> str:
    return f"F{index:03}_{stamp(seconds).replace(':', '-')}.webp"


def _source_digest(package: Path) -> str:
    """Identify the code itself, for a copy without Git data or with local changes."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def build_id() -> str:
    root = Path(__file__).resolve().parent.parent
    commit = "unknown"
    try:
        package = metadata.distribution("keyframe")
        version = package.version
        origin = json.loads(package.read_text("direct_url.json") or "{}")
        commit = origin.get("vcs_info", {}).get("commit_id", commit)
    except metadata.PackageNotFoundError:
        import tomllib
        version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    if (root / ".git").exists():
        try:
            commit = subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "HEAD"], text=True,
                stderr=subprocess.DEVNULL, timeout=3,
            ).strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return f"keyframe {version} ({commit}, source {_source_digest(root / 'keyframe')})"


def clean(text: str) -> str:
    return " ".join(text.split())


_ADDRESS = re.compile(r"https?://|www\.|\b[\w.-]+\.[a-z]{2,}/\S", re.I)
_CLOCK = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")


def _priority(line: str) -> int:
    """Rank changed text by its form. The words of any one app have no special meaning."""
    words = len(line.split())
    if _ADDRESS.search(line) or "×" in line or _CLOCK.search(line):
        return 6
    if any(char.isdigit() for char in line):
        if re.match(r"^\d+ \| ", line) and len(line) <= 74:
            return -1
        return 0 if words <= 6 and not line.isdecimal() else 3
    letters = [char for char in line if char.isalpha()]
    if words <= 3 and letters and letters[0].isupper():
        return 1
    if words <= 8 and letters and all(char.isupper() for char in letters):
        return 2
    return 4 if words <= 8 else 5


def text_hint(previous: list[str], current: list[str], fid: str) -> str:
    """Compare OCR lines as a multiset, retaining repeated labels and changed values."""
    if not current:
        return "no OCR text"
    remaining = Counter(previous)
    added = []
    added_at = []
    # Browser tabs and bookmarks often OCR differently on adjacent images.
    # Rank those lines last, but keep them searchable and count omissions.
    address = next((i for i, line in enumerate(current[:20]) if _ADDRESS.search(line)), -1)
    chrome_end = -1
    if address >= 0 and any("×" in line or "|" in line for line in current[:address]):
        chrome_end = next((i for i in range(address, min(len(current), address + 24))
                           if current[i].casefold() == "all bookmarks"), address)
    chrome = []
    for i, line in enumerate(current):
        if remaining[line]:
            remaining[line] -= 1
        elif i <= chrome_end:
            chrome.append(line)
        else:
            added.append(line)
            added_at.append(i)
    if not added and not chrome:
        return "no new OCR text"
    if not added:
        added, chrome = chrome, []
        added_at = list(range(len(added)))
    distinct = len(set(added))
    new_page = not previous or (distinct >= 5 and distinct >= 0.85 * len(set(current)))
    if new_page:
        # Avoid treating a tab strip, URL or bare number as the page heading.
        heading = next((s for s in added if 1 <= len(s.split()) <= 10
                        and any(c.isalpha() for c in s)
                        and not _ADDRESS.search(s) and not re.search(r"[×|]", s)), added[0])
        choices = [heading]
    else:
        # Keep a number next to its label when OCR split them into adjacent
        # lines. Show repeated controls after the first instance of each change.
        groups = []
        for i, line in enumerate(added):
            if (groups and groups[-1].isdecimal() and line[:1].islower()
                    and added_at[i] == added_at[i - 1] + 1):
                groups[-1] += " | " + line
            else:
                groups.append(line)
        repeats = Counter(groups)
        choices = sorted(repeats, key=_priority)
        choices.extend(line for line, n in repeats.items() for _ in range(n - 1))
        choices.extend(chrome)
    prefix = "new page? " if new_page else "new "
    total = sum(len(line.split()) for line in added + chrome)
    truncated = new_page and len(added) + len(chrome) > 1
    summary = " | ".join(choices)
    # A long OCR line can differ only in the last word. Preserve context around
    # that value even when the beginning would otherwise use the entire budget.
    if not new_page and len(choices[0]) > 78:
        previous_words = Counter(" ".join(previous).split())
        words = choices[0].split()
        changed = []
        for index, word in enumerate(words):
            if previous_words[word]:
                previous_words[word] -= 1
            else:
                changed.append(index)
        if changed:
            index = min(changed, key=lambda i: _priority(words[i]))
            if len(" ".join(words[:index + 1])) > 70:
                start = index
                while start and len(" ".join(words[start - 1:index + 1])) <= 54:
                    start -= 1
                prefix += "… "
                summary = " ".join(words[start:])
                truncated = True
    if len(prefix + summary) <= MAX_HINT and not truncated:
        return prefix + summary
    # Count omitted words even when an entire heading fits and the body is hidden.
    budget = MAX_HINT - len(prefix) - len(f" … (+{total} words, see ocr {fid})")
    excerpt = summary[:budget]
    if len(summary) > budget and not summary[budget].isspace() and " " in excerpt:
        excerpt = excerpt.rsplit(" ", 1)[0]
    excerpt = excerpt.rstrip(" |")
    visible = len(excerpt.replace(" | ", " ").split())
    if summary.startswith(excerpt) and len(excerpt) < len(summary) and not summary[len(excerpt)].isspace():
        visible -= 1
    return f"{prefix}{excerpt} … (+{max(1, total - visible)} words, see ocr {fid})"


def _speech_rows(segments: Iterable, captures: list[float], duration: float) -> list[dict]:
    """Join one speaker's consecutive rows unless a timeline event falls between them."""
    points = [0.0, *captures, duration]
    breaks = {left for left, right in pairwise(points) if right - left >= GAP_SECONDS}.union(captures)
    rows = []
    for segment in segments:
        row = {
            "start": float(segment["start"]),
            "end": float(segment["end"]),
            "speaker": clean(segment.get("speaker") or "?"),
            "mixed": bool(segment.get("mixed")),
            "text": clean(segment["text"]),
        }
        previous = rows[-1] if rows else None
        if (
            previous
            and (previous["speaker"], previous["mixed"]) == (row["speaker"], row["mixed"])
            and lookup_time(row["start"] - previous["end"]) <= TRANSCRIPT_GAP_SECONDS
            and row["end"] - previous["start"] <= MAX_SPEECH_ROW_SECONDS
            and not any(previous["start"] < point <= row["start"] for point in breaks)
        ):
            previous["end"] = max(previous["end"], row["end"])
            previous["text"] = f"{previous['text']} {row['text']}"
        else:
            rows.append(row)
    return rows


def describe_change(change: dict) -> str:
    """Say how a saved image relates to a time without its own image."""
    image = change["related"]["image"] if change.get("related") else f"F{change['image']:03}" if change.get("image") else None
    return {
        "same_screen": f"similar picture {image}",
        "same_text": f"text only {image}",
        "limit": f"over image limit, nearest {image}" if image else "over image limit",
        "partial_page": f"partly loaded, see {image}" if image else "partly loaded",
        "possible_change": "possible change",
        "hidden_control": "control covered",
        "brief": "brief",
    }[change["reason"]]


def _unsaved_rows(unsaved: Iterable[dict], captures: list[float]) -> list[tuple[float, str]]:
    """List a few unsaved changes after each image. Name the time range for the others.

    A brief period around a capture has no row, because the image row already leads to its time.
    """
    between: dict[int, list[dict]] = {}
    for change in unsaved:
        if change["reason"] == "brief" and all(
            bisect_left(captures, start) < bisect_left(captures, end) for start, end in change["periods"]
        ):
            continue
        between.setdefault(bisect_right(captures, change["time"]), []).append(change)
    rows = []
    for changes in between.values():
        shown = sorted(
            changes, key=lambda change: (change["reason"] in UNCONFIRMED, change["start"] - change["end"]),
        )[:MAX_UNSAVED]
        shown.sort(key=lambda change: change["time"])
        times = ", ".join(
            f"{precise_stamp(change['time'])} ({describe_change(change)}"
            + (f", {len(change['times'])} times to {precise_stamp(change['times'][-1])})" if len(change["times"]) > 1 else ")")
            for change in shown
        )
        more = ""
        if len(changes) > len(shown):
            instants = [t for change in changes for t in change["times"]]
            first, last = precise_stamp(min(instants)), precise_stamp(max(instants))
            more = f", {len(changes) - len(shown)} more in --range {first} {last}"
        rows.append((shown[0]["time"], f"-- not saved: {times}{more} --"))
    return rows


def write_indexes(folder: Path, source: Path, duration: float, frames: list[dict],
                  segments: Iterable = (), *, unsaved: Iterable[dict] = (), prefix: str = "frames/") -> Path:
    captures = [float(frame["timestamp"]) for frame in frames]
    events = _unsaved_rows(unsaved, captures)
    rows = _speech_rows(segments, captures, duration)
    covered_to = None
    for index, row in enumerate(rows, 1):
        # Earlier overlapping speakers can extend beyond the previous row.
        if covered_to is not None and lookup_time(row["start"] - covered_to) > TRANSCRIPT_GAP_SECONDS:
            events.append((covered_to, f"-- transcript gap {precise_stamp(covered_to)} to "
                                       f"{precise_stamp(row['start'])} (audio unverified) --"))
        covered_to = row["end"] if covered_to is None else max(covered_to, row["end"])
        warning = " [mixed]" if row["mixed"] else ""
        events.append((row["start"], f"S{index:04}  to {stamp(row['end'])}  {row['speaker']}{warning}  "
                                     f"{row['text']}"))
    previous = []
    last = 0.0
    ocr = []
    for index, frame in enumerate(frames, 1):
        captured = float(frame["timestamp"])
        fid = f"F{index:03}"
        lines = [clean(s) for s in frame["ocr_text"].splitlines() if s.strip()]
        hint = text_hint(previous, lines, fid)
        ocr.append(f"{fid}  {stamp(captured)}  " + " ".join(lines))
        if captured - last >= GAP_SECONDS:
            events.append((last, f"-- image gap to {stamp(captured)} --"))
        events.append((captured, f"{fid}  {hint}  {prefix}{frame['filename']}"))
        previous, last = lines, captured
    if duration - last >= GAP_SECONDS or not frames:
        events.append((last, f"-- no further image to {stamp(duration)} --"))
    header = [
        "# source " + json.dumps(str(source.resolve()), ensure_ascii=False),
        f"# {stamp(duration)} | {build_id()} | {len(rows)} segments | {len(frames)} images",
        "# S = speech. A transcript gap alone cannot tell whether anyone spoke. F = image. Open it to verify. Row times round to tenths.",
        "# Search ocr.txt by ID. Hints are OCR differences. Nearby speech may concern a different screen.",
        "# not saved = other screen changes. For any time, find the images that can cover it and all changes with "
        "keyframe evidence FOLDER --at TIME or --range START END.",
    ]
    events.sort(key=lambda event: event[0])
    text = header + [f"{stamp(t)}  {event}" for t, event in events]
    atomic_write_text(folder / "ocr.txt", "".join(s + "\n" for s in ocr))
    return atomic_write_text(folder / "timeline.txt", "\n".join(text) + "\n")

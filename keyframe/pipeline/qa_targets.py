"""Explain, for each target time, whether an image was saved and where it was lost."""

from __future__ import annotations

from collections.abc import Mapping
import json
from pathlib import Path
from typing import Any

from keyframe.pipeline.contracts import period_intersects

CANDIDATE_STAGES = ("evidence.ocr", "selection.distinct", "selection.final")


def load_targets(path: str | Path) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [dict(item) for item in payload]
    if isinstance(payload, Mapping) and isinstance(payload.get("targets"), list):
        return [dict(item) for item in payload["targets"]]
    raise ValueError("QA target file must be a list or an object with a 'targets' list")


def _cause(near: dict[str, list[float]], screens: list[dict[str, Any]], shown_at: list[float]) -> tuple[str, str]:
    if near["selection.final"]:
        return "captured", f"Images at {near['selection.final']}."
    if near["selection.distinct"]:
        return "over_limit", f"Candidates at {near['selection.distinct']} were over the image limit."
    if near["evidence.ocr"]:
        return "repeat", f"Candidates at {near['evidence.ocr']} showed the same text as a nearby image, or less."
    if shown_at:
        return "grouped_with_another_screen", f"The same screen is saved from {shown_at}."
    if screens:
        return "representative_outside_window", "A stable screen covers the target, but its image does not."
    return "too_brief", "No stable screen covers the target."


def build_debug_qa_trace(
    *, trace_records: list[dict[str, Any]], targets: list[dict[str, Any]], video: str,
) -> dict[str, Any]:
    stages = {
        record["stage"]: record["payload"] for record in trace_records
        if record.get("event") == "exit" and record.get("payload")
    }
    rows = []
    for target in targets:
        time, tolerance = float(target["time"]), float(target.get("tolerance", 2.25))
        first, last = time - tolerance, time + tolerance
        near = {
            stage: [
                candidate["timestamp"] for candidate in stages[stage]["candidates"]
                if first <= candidate["timestamp"] <= last
            ]
            for stage in CANDIDATE_STAGES
        }
        screens = [
            {"start": screen["start"], "end": screen["end"]} for screen in stages["features"]["screens"]
            if period_intersects(screen["start"], screen["end"], first, last)
        ]
        shown_at = [
            candidate["timestamp"] for candidate in stages["selection.final"]["candidates"]
            if any(period_intersects(period["start"], period["end"], first, last) for period in candidate["occurrences"])
        ]
        cause, detail = _cause(near, screens, shown_at)
        rows.append({
            "label": str(target.get("label", target["time"])),
            "time": time,
            "tolerance": tolerance,
            "cause": cause,
            "cause_detail": detail,
            "stable_screens": screens,
            "candidates": near,
            "occurrence_images": shown_at,
        })
    return {
        "schema": 4,
        "matching": "Temporal only. Verify image contents separately. Occurrences do not count as captures.",
        "video": video,
        "captured_count": sum(row["cause"] == "captured" for row in rows),
        "targets": rows,
        "integrity_violations": [
            violation for stage in CANDIDATE_STAGES for violation in stages[stage]["integrity_violations"]
        ],
    }


def write_debug_qa_trace(
    *, trace_records: list[dict[str, Any]], targets_path: str | Path, video: str, output_path: str | Path,
) -> Path:
    payload = build_debug_qa_trace(
        trace_records=trace_records, targets=load_targets(targets_path), video=video,
    )
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path

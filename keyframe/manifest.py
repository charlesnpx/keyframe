"""Deterministic manifest writer for extracted key frames."""

from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

from keyframe.pipeline.contracts import Candidate
from keyframe.timeline import frame_name


def write_manifest(
    selected: Sequence[Candidate], output_dir: str | Path, metadata: dict[str, Any] | None = None,
) -> Path:
    folder = Path(output_dir) / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, candidate in enumerate(selected, 1):
        row = candidate.to_dict()
        rows.append({
            "filename": frame_name(index, candidate.timestamp),
            "timestamp": candidate.timestamp,
            "source_frame_index": candidate.frame_idx,
            "source": candidate.source,
            "ocr_text": "\n".join(candidate.ocr_lines),
            "new_lines": row["new_lines"],
            "occurrences": row["occurrences"],
            "edits": row["edits"],
        })
    payload: dict[str, Any] = {"schema_version": 2, "frames": rows}
    if metadata:
        payload["metadata"] = metadata
    path = folder / "manifest.json"
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return path

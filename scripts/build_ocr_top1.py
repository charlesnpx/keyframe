"""Prepare optional GPU text recognition from the cached PP-OCRv6 medium model."""

from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile


SOURCE = {
    "inference.pdiparams": "1b01c79a914587933f615569e75de54f2e638ebb5d3f3b3c1b38c24ede8c7319",
    "inference.yml": "991b700facf5b50a7de193468207d5f4255b538dde0d312ae3b7c7a9b6873129",
    "inference.json": "0b2e25e990bd072f1bf77d59d67d508bce6c4bd44af6624e0fb27d6da2cd00e8",
}
OUTPUT = {
    **SOURCE,
    "inference.json": "04b07a4f3f74c734639a26405e788d0213c45d8cebbe7fd85781f4635011cc5d",
}


def verify(folder: Path, expected: dict[str, str]) -> None:
    for name, digest in expected.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checksum for {name}")


def _attribute(name: str, kind: str, value: object) -> dict:
    return {"AT": {"#": kind, "D": value}, "N": name}


def _output(index: int, dtype: str, shape: list[int]) -> dict:
    return {"%": index, "TT": {"#": "0.t_dtensor", "D": [{"#": dtype}, shape, "NCHW", [], 0]}}


def top1_graph(raw: bytes) -> bytes:
    """Append top-k to the pinned softmax and fetch only probability and index."""
    doc = json.loads(raw)
    ops = doc["program"]["regions"][0]["blocks"][0]["ops"]
    fetch = ops.pop()
    if fetch["#"] != "1.fetch" or ops[-1]["#"] != "1.softmax" or fetch["I"] != [{"%": 613}]:
        raise ValueError("Unexpected recognition output")
    # The pinned program ends with softmax result 613. Use 614 for k = 1.
    ops.append({
        "#": "1.full",
        "A": [
            _attribute("shape", "1.a_intarray", [1]),
            _attribute("value", "0.a_f64", 1.0),
            _attribute("dtype", "1.a_dtype", "int32"),
            _attribute("place", "1.a_place", [1, 0, ""]),
        ],
        "I": [],
        "O": [_output(614, "0.t_i32", [1])],
    })
    results = [_output(615, "0.t_f32", [-1, -1, 1]), _output(616, "0.t_i64", [-1, -1, 1])]
    ops.append({
        "#": "1.topk",
        "A": [
            _attribute("axis", "0.a_i32", -1),
            _attribute("largest", "0.a_bool", True),
            _attribute("sorted", "0.a_bool", True),
        ],
        "I": [{"%": 613}, {"%": 614}],
        "O": results,
    })
    for position, result in enumerate(results):
        output = deepcopy(fetch)
        output["I"][0]["%"] = result["%"]
        output["O"][0] = {"%": 617 + position, "TT": result["TT"]}
        output["A"][0]["AT"]["D"] = f"fetch_name_{position}"
        output["A"][1]["AT"]["D"] = position
        ops.append(output)
    return json.dumps(doc, separators=(",", ":")).encode("utf-8")


def build(source: Path, target: Path) -> None:
    target = target.expanduser().resolve()
    source = source.expanduser().resolve(strict=True)
    project = Path(__file__).resolve().parents[1]
    if target.is_relative_to(project) or target.is_relative_to(source):
        raise ValueError("Choose a destination outside the checkout and original model")
    if target.exists():
        raise FileExistsError("Choose a new output directory")
    verify(source, SOURCE)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as work:
        folder = Path(work) / "model"
        folder.mkdir(mode=0o700)
        for name in ("inference.pdiparams", "inference.yml"):
            shutil.copyfile(source / name, folder / name)
        (folder / "inference.json").write_bytes(top1_graph((source / "inference.json").read_bytes()))
        verify(folder, OUTPUT)
        folder.rename(target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("--source", type=Path,
                        default=Path.home() / ".paddlex/official_models/PP-OCRv6_medium_rec")
    args = parser.parse_args()
    try:
        build(args.source, args.target)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

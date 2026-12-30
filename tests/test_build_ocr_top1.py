"""Check the GPU OCR graph builder without model downloads."""

import hashlib
import json
from pathlib import Path

import pytest

from keyframe._paddle_ocr_worker import _TOP1_HASHES
from scripts import build_ocr_top1 as builder


def _small_graph():
    return json.dumps({"program": {"regions": [{"blocks": [{"ops": [
        {"#": "1.softmax", "O": [{"%": 613}]},
        {"#": "1.fetch", "I": [{"%": 613}], "O": [{}], "A": [{"AT": {}}, {"AT": {}}]},
    ]}]}]}}).encode()


def test_output_contract():
    assert builder.OUTPUT == _TOP1_HASHES
    graph = json.loads(builder.top1_graph(_small_graph()))
    ops = graph["program"]["regions"][0]["blocks"][0]["ops"]
    assert [o["#"] for o in ops] == ["1.softmax", "1.full", "1.topk", "1.fetch", "1.fetch"]
    assert ops[2]["I"] == [{"%": 613}, {"%": 614}]
    assert [o["I"][0]["%"] for o in ops[-2:]] == [615, 616]
    assert [o["O"][0]["TT"]["D"][0]["#"] for o in ops[-2:]] == ["0.t_f32", "0.t_i64"]
    with pytest.raises(ValueError, match="recognition output"):
        builder.top1_graph(_small_graph().replace(b"softmax", b"other"))


def test_build_checks_input_and_output(tmp_path: Path, monkeypatch):
    source = tmp_path / "cache"
    target = tmp_path / "dest"
    source.mkdir()
    for name in builder.SOURCE:
        (source / name).write_bytes(_small_graph() if name.endswith(".json") else b"fixture")
    with pytest.raises(ValueError, match="checksum"):
        builder.build(source, target)
    assert not target.exists()
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.iterdir()}
    monkeypatch.setattr(builder, "SOURCE", hashes)
    with pytest.raises(ValueError, match="checksum"):
        builder.build(source, target)
    assert not target.exists()
    rewritten = builder.top1_graph(_small_graph())
    monkeypatch.setattr(builder, "OUTPUT",
                        {**hashes, "inference.json": hashlib.sha256(rewritten).hexdigest()})
    builder.build(source, target)
    assert (target / "inference.json").read_bytes() == rewritten
    assert (target / "inference.pdiparams").read_bytes() == b"fixture"
    assert (source / "inference.json").read_bytes() == _small_graph()
    with pytest.raises(FileExistsError):
        builder.build(source, target)

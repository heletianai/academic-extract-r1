import json
import sys
from types import SimpleNamespace

import pytest

from src.data import decontaminate as dc
from src.eval.evaluate import load_jsonl
from src.eval.prediction_path import prediction_path


@pytest.mark.parametrize("hits,apply", [(1, False), (1, True), (2, True), (3, True)])
def test_gate(tmp_path, monkeypatch, hits, apply):
    train, ref = tmp_path / "train", tmp_path / "ref"
    text = "a b c d e f g h i j k l m"
    ref.write_text(json.dumps(dict(id="g", abstract=text)))
    train.write_text("\n".join(json.dumps(dict(id=i, abstract=text if i < hits else str(i)))
                               for i in range(100)))
    argv = ["dc", "--train", str(train), "--against", str(ref)]
    monkeypatch.setattr(sys, "argv", argv + ["--apply"] * apply)
    if hits >= 2:
        with pytest.raises(SystemExit) as err:
            dc.main()
        assert err.value.code == 2
    else:
        dc.main()
    assert len(dc.load(train)) == (99 if hits == 1 and apply else 100)
    report = json.loads((tmp_path / "decontamination_report.json").read_text())
    assert report["pass_2pct_gate"] is (hits < 2)


def test_isolation(tmp_path):
    gold, out = tmp_path / "gold", tmp_path / "pred"
    gold.write_text('{"id":1}\n{"id":"1"}')
    with pytest.raises(ValueError, match="duplicate"):
        load_jsonl(gold)
    args = SimpleNamespace(mode="student_zeroshot", model="sft", gold=str(gold), out="")
    first = prediction_path(args)
    args.model = "grpo"
    assert prediction_path(args) != first
    args.out = str(out)
    assert prediction_path(args) == prediction_path(args) == out
    gold.write_text('{"id":1}')
    with pytest.raises(ValueError, match="mismatch"):
        prediction_path(args)


def test_pool_to_index(tmp_path, monkeypatch):
    from src.data import filter_papers as f, to_sft_format as fmt
    from src.retrieval.bm25_index import BM25Index
    from tests.test_eval import EX

    pool, data = tmp_path / "pool", tmp_path / "labels"
    rows = [dict(id=str(i), title="T", abstract=(f"word{i} " * 20), numeric_signal=False)
            for i in range(20)]
    monkeypatch.setattr(f, "load_and_filter", lambda: (rows, {"numeric": 0}))
    for mod in (f, fmt):
        monkeypatch.setattr(mod, "OUT_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["filter", "--out", str(pool)])
    f.main()
    assert not pool.exists()
    monkeypatch.setattr(sys, "argv", sys.argv + ["--sample", "20"])
    f.main()
    data.write_text("\n".join(json.dumps(dict(p, validator_status="VALID", extraction=EX()))
                              for p in dc.load(pool)))
    monkeypatch.setattr(sys, "argv", ["split", "--input", str(data), "--holdout", "3"])
    fmt.main()
    train, gold = tmp_path / "sft_train.jsonl", tmp_path / "holdout.jsonl"
    monkeypatch.setattr(sys, "argv", ["dc", "--train", str(train), "--against", str(gold), "--apply"])
    dc.main()
    BM25Index.build_from_jsonl(pool).save(tmp_path / "ix")
    assert (len(dc.load(train)), len(dc.load(gold)), len(BM25Index.load(tmp_path / "ix").docs)) == (17, 3, 20)

import csv
import json
import sys
from pathlib import Path

from nyaya.agreement import cohen_kappa, judge_agreement
from nyaya.corpus import build_passages, load_articles

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import judge_check  # noqa: E402


def test_kappa_known_values():
    assert cohen_kappa([True, False, True, False], [True, False, True, False]) == 1.0
    assert cohen_kappa([True, True, False, False], [False, False, True, True]) == -1.0
    # 90% agreement but the judge always says yes: kappa 0, not 0.9
    assert cohen_kappa([True] * 10, [True] * 9 + [False]) == 0.0
    assert cohen_kappa([True] * 3, [True] * 3) is None
    assert cohen_kappa([], []) is None


def test_confusion_counts():
    r = judge_agreement([True, True, False, True], [True, False, False, True])
    assert r["agreement"] == 0.75 and r["judge_supported_human_not"] == 1 and r["human_supported_judge_not"] == 0


def test_sample_and_score_roundtrip(tmp_path):
    p = build_passages(load_articles())[100]
    rec = {"id": "q1", "question": "Q?", "answer": "A.", "citations": [p.article], "context": [p.id],
           "judge_claims": [{"claim": "c1", "supported": True}, {"claim": "c2", "supported": False}]}
    raw = tmp_path / "run.jsonl"
    raw.write_text(json.dumps(rec) + "\n")
    out = judge_check.sample(raw, n=5, seed=0, out_dir=tmp_path)
    rows = list(csv.DictReader(out.open()))
    assert [r["claim"] for r in rows] == ["c1", "c2"] and p.text[:40] in rows[0]["cited_text"]
    for r, h in zip(rows, ["1", "1"]):
        r["human_supported"] = h
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, judge_check.FIELDS)
        w.writeheader()
        w.writerows(rows)
    res = judge_check.score(out)
    assert res["claims"] == 2 and res["agreement"] == 0.5 and res["human_supported_judge_not"] == 1


def test_score_skips_empty_claims_and_reads_a_bom(tmp_path):
    out = tmp_path / "labels.csv"
    rows = [{"qid": "a", "claim_no": 0, "question": "", "answer": "", "cited_text": "", "claim": "x",
             "judge_supported": 1, "human_supported": 1},
            {"qid": "a", "claim_no": 1, "question": "", "answer": "", "cited_text": "", "claim": "",
             "judge_supported": 1, "human_supported": 1},
            {"qid": "b", "claim_no": 0, "question": "", "answer": "", "cited_text": "", "claim": "y",
             "judge_supported": 0, "human_supported": 0}]
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, judge_check.FIELDS)
        w.writeheader()
        w.writerows(rows)
    res = judge_check.score(out)
    assert res["claims"] == 2 and res["empty_claims_skipped"] == 1 and res["kappa"] == 1.0

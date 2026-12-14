#!/usr/bin/env python3
"""Measures how far the faithfulness judge can be trusted, against hand labels.

1. sample: draws a seeded random sample of judged answers from a results/raw/answers_*.jsonl run
   and writes one CSV row per claim, with the cited passage text alongside and an empty
   `human_supported` column (write 1 or 0).
2. score: reads the filled CSV and reports agreement, Cohen's kappa and the confusion counts.

    python3 scripts/judge_check.py sample results/raw/answers_....jsonl --n 20
    # label results/judge_check/<run>.csv by hand
    python3 scripts/judge_check.py score results/judge_check/<run>.csv
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nyaya.agreement import judge_agreement  # noqa: E402
from nyaya.corpus import build_passages, load_articles  # noqa: E402

FIELDS = ["qid", "claim_no", "question", "answer", "cited_text", "claim", "judge_supported", "human_supported"]


def sample(raw: Path, n: int, seed: int, out_dir: Path) -> Path:
    by_id = {p.id: p for p in build_passages(load_articles())}
    recs = [json.loads(l) for l in raw.open()]
    judged = [r for r in recs if r.get("judge_claims")]
    if not judged:
        sys.exit(f"no judged answers in {raw}; run eval_answers.py with --judge first")
    pick = random.Random(seed).sample(judged, min(n, len(judged)))
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / (raw.stem + ".csv")
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        for r in pick:
            cited = set(r["citations"])
            text = "\n\n".join(f"{by_id[i].citation}: {by_id[i].text}" for i in r["context"]
                               if i in by_id and by_id[i].article in cited)
            for j, c in enumerate(r["judge_claims"]):
                w.writerow({"qid": r["id"], "claim_no": j, "question": r["question"], "answer": r["answer"],
                            "cited_text": text, "claim": c["claim"],
                            "judge_supported": int(c["supported"]), "human_supported": ""})
    return out


def score(path: Path) -> dict:
    # utf-8-sig: spreadsheet programs often save a byte-order mark. Empty claims (the judge's claim
    # extraction returned nothing) have no content to agree or disagree on, so they are not scored.
    all_rows = list(csv.DictReader(path.open(newline="", encoding="utf-8-sig")))
    rows = [r for r in all_rows if r["human_supported"].strip() in ("0", "1") and r["claim"].strip()]
    if not rows:
        sys.exit(f"no labelled rows in {path} (fill human_supported with 1 or 0)")
    res = judge_agreement([r["judge_supported"] == "1" for r in rows],
                          [r["human_supported"].strip() == "1" for r in rows])
    res["answers"] = len({r["qid"] for r in rows})
    res["empty_claims_skipped"] = sum(not r["claim"].strip() for r in all_rows)
    return res


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample")
    s.add_argument("raw", type=Path)
    s.add_argument("--n", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out-dir", type=Path, default=ROOT / "results" / "judge_check")
    c = sub.add_parser("score")
    c.add_argument("csv", type=Path)
    a = ap.parse_args()
    if a.cmd == "sample":
        print(sample(a.raw, a.n, a.seed, a.out_dir))
    else:
        res = score(a.csv)
        print(json.dumps(res, indent=2))
        a.csv.with_suffix(".agreement.json").write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()

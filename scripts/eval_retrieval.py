#!/usr/bin/env python3
"""Scores a retriever on the question set and writes results/retrieval_<name>_<split>.{json,md}.

    python3 scripts/eval_retrieval.py --retriever bm25 --split dev
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nyaya.corpus import build_passages, load_articles  # noqa: E402
from nyaya.evaluation import evaluate_retrieval, load_questions  # noqa: E402
from nyaya.retrievers import BM25Retriever  # noqa: E402


def make_retriever(name, passages):
    """bm25 variants, "dense:<model>" (needs embeddings/<model>.*.npz from scripts/embed.py), or
    "hybrid:<model>" (bm25+stem fused with dense:<model>, explicit article references first)."""
    if name.startswith("dense:"):
        from nyaya.dense import DenseRetriever
        return DenseRetriever.from_cache(passages, name.split(":", 1)[1])
    if name.startswith("hybrid:"):
        from nyaya.dense import DenseRetriever
        from nyaya.hybrid import HybridRetriever
        dense = DenseRetriever.from_cache(passages, name.split(":", 1)[1])
        return HybridRetriever([BM25Retriever(passages, stem=True), dense], known_articles={p.article for p in passages})
    variants = {
        "bm25": dict(),
        "bm25+stem": dict(stem=True),
        "bm25+refs": dict(follow_refs=True),
        "bm25+stem+refs": dict(stem=True, follow_refs=True),
    }
    if name in variants:
        return BM25Retriever(passages, **variants[name])
    raise SystemExit(f"unknown retriever {name}; choose from {sorted(variants)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", default="bm25")
    ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
    a = ap.parse_args()
    passages = build_passages(load_articles())
    r = make_retriever(a.retriever, passages)
    questions = load_questions(split=a.split)
    summary, records = evaluate_retrieval(questions, r.rank_articles)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    stem = "retrieval_" + a.retriever.replace("+", "-").replace(":", "-") + f"_{a.split}"
    with open(out / f"{stem}.json", "w") as f:
        json.dump({"retriever": a.retriever, "split": a.split, "passages": len(passages), "summary": summary,
                   "questions": records}, f, indent=1)
    cols = ["n", "hit@1", "hit@3", "hit@5", "hit@10", "recall@10", "mrr"]
    lines = [f"# Retrieval: {a.retriever}, {a.split} split", "",
             f"{len(passages)} passages; article-level metrics (see nyaya/evaluation.py).", "",
             "| type | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for t, s in summary.items():
        lines.append(f"| {t} | " + " | ".join(str(s.get(c, "")) for c in cols) + " |")
    misses = [r for r in records if r["first_gold_rank"] is None]
    lines += ["", f"Questions with no gold article in the top 10: {len(misses)}"]
    for m in misses:
        lines.append(f"- {m['id']}: gold {m['gold']}, got {m['ranked'][:5]}")
    (out / f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

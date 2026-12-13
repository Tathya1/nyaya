#!/usr/bin/env python3
"""Embeds the passages and the question set with a sentence-transformers model and writes
embeddings/<model>.passages.npz and embeddings/<model>.questions.npz (float16, unit length).

Run once per model where the Hugging Face hub is reachable; the cached vectors are small enough to
commit (582 x 384 float16 = 0.4 MB), so evaluation and CI need no model download.

    pip install sentence-transformers
    python3 scripts/embed.py --model sentence-transformers/all-MiniLM-L6-v2
    python3 scripts/embed.py --model BAAI/bge-small-en-v1.5
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from nyaya.corpus import build_passages, load_articles  # noqa: E402
from nyaya.dense import SentenceTransformerEmbedder, cache_path, save_vectors  # noqa: E402
from nyaya.evaluation import load_questions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    a = ap.parse_args()
    emb = SentenceTransformerEmbedder(a.model)
    passages = build_passages(load_articles())
    t0 = time.time()
    pv = emb.embed([p.indexed_text() for p in passages], "passage")
    save_vectors(cache_path(emb.name, "passages"), [p.id for p in passages], pv)
    questions = load_questions()
    qv = emb.embed([q.question for q in questions], "query")
    save_vectors(cache_path(emb.name, "questions"), [q.question for q in questions], qv)
    print(f"{emb.name}: {len(passages)} passages, {len(questions)} questions, dim {pv.shape[1]}, "
          f"{time.time() - t0:.1f} s -> {cache_path(emb.name, 'passages').parent}")


if __name__ == "__main__":
    main()

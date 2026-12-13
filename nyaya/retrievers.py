"""Retrievers over the passage list. Each exposes `rank_articles(query, depth) -> [article ids]`."""
from __future__ import annotations

from nyaya.bm25 import BM25
from nyaya.corpus import Passage


class BM25Retriever:
    name = "bm25"

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75):
        self.passages = passages
        self.index = BM25([p.indexed_text() for p in passages], k1=k1, b=b)

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        return [(self.passages[i], s) for i, s in self.index.search(query, k)]

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        # Over-fetch passages: several passages of one article collapse into one result.
        seen: list[str] = []
        for p, _ in self.search(query, depth * 4):
            if p.article not in seen:
                seen.append(p.article)
            if len(seen) == depth:
                break
        return seen

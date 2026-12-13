"""Hybrid retrieval: reciprocal-rank fusion of keyword (BM25) and dense rankings.

RRF (Cormack, Clarke & Buettcher, 2009) adds 1 / (k + rank) over the rankings, so it needs no score
calibration between BM25 and cosine similarity; k = 60 is the paper's default.
"""
from __future__ import annotations

from nyaya.retrievers import referenced_articles


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[str]:
    weights = weights or [1.0] * len(rankings)
    score: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + w / (k + rank)
    return sorted(score, key=lambda a: (-score[a], a))


class HybridRetriever:
    """Fuses the article rankings of several retrievers. Explicit article references in the query
    ("Article 21") still go first, as in BM25Retriever(follow_refs=True)."""

    def __init__(self, retrievers: list, k: int = 60, depth: int = 50, weights: list[float] | None = None,
                 follow_refs: bool = True, known_articles: set[str] | None = None):
        self.retrievers, self.k, self.depth, self.weights = retrievers, k, depth, weights
        self.follow_refs = follow_refs
        self.known = known_articles
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        fused = rrf([r.rank_articles(query, self.depth) for r in self.retrievers], self.k, self.weights)
        if self.follow_refs:
            refs = [a for a in referenced_articles(query) if self.known is None or a in self.known]
            fused = refs + [a for a in fused if a not in refs]
        return fused[:depth]

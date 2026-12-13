"""Hybrid retrieval: reciprocal-rank fusion of keyword (BM25) and dense passage rankings.

RRF (Cormack, Clarke & Buettcher, 2009) adds w / (k + rank) over the rankings, so it needs no score
calibration between BM25 and cosine similarity; k = 60 is the paper's default.
"""
from __future__ import annotations

from nyaya.corpus import Passage
from nyaya.retrievers import referenced_articles


def rrf(rankings: list[list[str]], k: int = 60, weights: list[float] | None = None) -> list[str]:
    weights = weights or [1.0] * len(rankings)
    score: dict[str, float] = {}
    for ranking, w in zip(rankings, weights):
        for rank, item in enumerate(ranking, start=1):
            score[item] = score.get(item, 0.0) + w / (k + rank)
    return sorted(score, key=lambda a: (-score[a], a))


class HybridRetriever:
    """Fuses the passage rankings of several retrievers (each with `search(query, k)`). Passages of
    articles the query names explicitly ("Article 21") go first."""

    def __init__(self, retrievers: list, passages: list[Passage], k: int = 60, depth: int = 50,
                 weights: list[float] | None = None, follow_refs: bool = True):
        self.retrievers, self.k, self.depth, self.weights = retrievers, k, depth, weights
        self.follow_refs = follow_refs
        self.by_id = {p.id: p for p in passages}
        self.by_article: dict[str, list[Passage]] = {}
        for p in passages:
            self.by_article.setdefault(p.article, []).append(p)
        self.name = "hybrid(" + "+".join(r.name for r in retrievers) + ")"

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        fused = rrf([[p.id for p, _ in r.search(query, self.depth)] for r in self.retrievers], self.k, self.weights)
        if self.follow_refs:
            refs = [p.id for a in referenced_articles(query) for p in self.by_article.get(a, [])]
            fused = list(dict.fromkeys(refs + fused))
        return [(self.by_id[i], 0.0) for i in fused[:k]]

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        seen: list[str] = []
        for p, _ in self.search(query, depth * 4):
            if p.article not in seen:
                seen.append(p.article)
            if len(seen) == depth:
                break
        return seen

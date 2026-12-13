"""Retrievers over the passage list. Each exposes `rank_articles(query, depth) -> [article ids]`."""
from __future__ import annotations

import re

from nyaya.bm25 import BM25
from nyaya.corpus import Passage


# "Article 21", "article 21A", "Art. 243ZT", "articles 54 and 55"
_ARTICLE_REF = re.compile(r"\bart(?:icle)?s?\.?\s+(\d+[a-z]{0,2})((?:\s*(?:,|and|or)\s*\d+[a-z]{0,2})*)", re.I)


def referenced_articles(query: str) -> list[str]:
    """Article ids the query names explicitly, in order."""
    out: list[str] = []
    for m in _ARTICLE_REF.finditer(query):
        out.append(m.group(1).upper())
        out.extend(x.upper() for x in re.findall(r"\d+[a-z]{0,2}", m.group(2), re.I))
    return list(dict.fromkeys(out))


class BM25Retriever:
    """BM25 over passages. `stem` turns on Snowball stemming; `follow_refs` puts articles the query
    names explicitly ("What does Article 21 say...") first, since that is an exact lookup."""

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75, stem: bool = False,
                 follow_refs: bool = False):
        self.passages = passages
        self.stem, self.follow_refs = stem, follow_refs
        self.name = "bm25" + ("+stem" if stem else "") + ("+refs" if follow_refs else "")
        self.index = BM25([p.indexed_text() for p in passages], k1=k1, b=b, stem=stem)
        self.articles = {p.article for p in passages}
        self.by_article: dict[str, list[int]] = {}
        for i, p in enumerate(passages):
            self.by_article.setdefault(p.article, []).append(i)

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        hits = self.index.search(query, k)
        if self.follow_refs:
            # Passages of explicitly named articles first (score inf marks them), then the rest.
            ref = [i for a in referenced_articles(query) for i in self.by_article.get(a, [])]
            hits = [(i, float("inf")) for i in ref] + [(i, s) for i, s in hits if i not in set(ref)]
        return [(self.passages[i], s) for i, s in hits[:k]]

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        # Over-fetch passages: several passages of one article collapse into one result.
        seen: list[str] = []
        for p, _ in self.search(query, depth * 4):
            if p.article not in seen:
                seen.append(p.article)
            if len(seen) == depth:
                break
        return seen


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
        return HybridRetriever([BM25Retriever(passages, stem=True), dense], passages)
    variants = {
        "bm25": dict(),
        "bm25+stem": dict(stem=True),
        "bm25+refs": dict(follow_refs=True),
        "bm25+stem+refs": dict(stem=True, follow_refs=True),
    }
    if name in variants:
        return BM25Retriever(passages, **variants[name])
    raise ValueError(f"unknown retriever {name!r}; choose from {sorted(variants)}, dense:<model>, hybrid:<model>")

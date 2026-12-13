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

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        return [(self.passages[i], s) for i, s in self.index.search(query, k)]

    def rank_articles(self, query: str, depth: int = 10) -> list[str]:
        # Over-fetch passages: several passages of one article collapse into one result.
        seen: list[str] = []
        if self.follow_refs:
            seen = [a for a in referenced_articles(query) if a in self.articles][:depth]
        for p, _ in self.search(query, depth * 4):
            if p.article not in seen:
                seen.append(p.article)
            if len(seen) == depth:
                break
        return seen

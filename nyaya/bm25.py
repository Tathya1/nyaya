"""Okapi BM25 over passages, with a tokenizer that keeps article numbers intact ("21a", "243zt").

Kept dependency-free and small on purpose: it is the keyword half of hybrid retrieval and the
baseline every other retriever is compared against.
"""
from __future__ import annotations

import math
import re
from collections import Counter

# A deliberately small stop list: legal text uses many "function" words meaningfully ("shall",
# "not", "no" change the meaning of a provision), so only the most frequent glue words are dropped.
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in into is it its of on or such that the their them "
    "then there these this those to was were which with".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str, stem: bool = False) -> list[str]:
    tokens = [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
    if stem:
        tokens = [_stem(t) for t in tokens]
    return tokens


_stemmer = None


def _stem(token: str) -> str:
    """Snowball (Porter2) stemming, so "pardon"/"pardons" and "elected"/"election" match. Numbers and
    article ids ("21a") are left alone."""
    global _stemmer
    if token[0].isdigit():
        return token
    if _stemmer is None:
        import snowballstemmer  # optional dependency, only needed with stem=True

        _stemmer = snowballstemmer.stemmer("english")
    return _stemmer.stemWord(token)


class BM25:
    def __init__(self, documents: list[str], k1: float = 1.2, b: float = 0.75, stem: bool = False):
        self.k1, self.b, self.stem = k1, b, stem
        self.docs = [Counter(tokenize(d, stem)) for d in documents]
        self.lengths = [sum(c.values()) for c in self.docs]
        self.avg_len = sum(self.lengths) / max(1, len(self.lengths))
        df: Counter = Counter()
        for c in self.docs:
            df.update(c.keys())
        n = len(self.docs)
        # The "+1" form of IDF (as in Lucene) never goes negative for very common terms.
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = {}
        for i, c in enumerate(self.docs):
            for t in c:
                self.postings.setdefault(t, []).append(i)

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = {}
        for t in set(tokenize(query, self.stem)):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                tf = self.docs[i][t]
                norm = tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len))
                out[i] = out.get(i, 0.0) + idf * norm
        return out

    def search(self, query: str, k: int = 10) -> list[tuple[int, float]]:
        s = self.scores(query)
        return sorted(s.items(), key=lambda x: (-x[1], x[0]))[:k]

"""Question set loading and retrieval metrics.

Metrics are computed at the article level: a retriever returns passages, which are mapped to the
article they cite (keeping the first occurrence), because a citation is to an article.

- hit@k: at least one gold article in the top k
- recall@k: fraction of the question's gold articles in the top k (differs from hit@k only for
  multi-article questions)
- MRR: 1 / rank of the first gold article (0 if not in the top `max_k`)
Unanswerable questions have no gold articles and are left out of retrieval metrics; they are scored
later, on whether the system refuses.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

DEFAULT_QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "questions.jsonl"
TYPES = ("direct", "paraphrase", "multi", "procedural", "unanswerable")


@dataclass(frozen=True)
class Question:
    id: str
    type: str
    question: str
    gold: tuple[str, ...]
    evidence: dict
    split: str

    @property
    def answerable(self) -> bool:
        return bool(self.gold)


def load_questions(path: Path | str = DEFAULT_QUESTIONS, split: str = "all") -> list[Question]:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            q = Question(r["id"], r["type"], r["question"], tuple(r["gold"]), r["evidence"], r["split"])
            if split in ("all", q.split):
                out.append(q)
    return out


def dedupe_articles(article_ids: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(article_ids))


@dataclass
class RetrievalScores:
    n: int = 0
    hits: dict = field(default_factory=dict)     # k -> count of questions with a gold article in top k
    recall: dict = field(default_factory=dict)   # k -> sum of per-question recall
    mrr: float = 0.0

    def add(self, ranked: Sequence[str], gold: Sequence[str], ks: Sequence[int]) -> None:
        self.n += 1
        gold_set = set(gold)
        for k in ks:
            top = set(ranked[:k])
            self.hits[k] = self.hits.get(k, 0) + (1 if top & gold_set else 0)
            self.recall[k] = self.recall.get(k, 0.0) + len(top & gold_set) / len(gold_set)
        for rank, a in enumerate(ranked, start=1):
            if a in gold_set:
                self.mrr += 1.0 / rank
                break

    def summary(self) -> dict:
        if self.n == 0:
            return {"n": 0}
        out = {"n": self.n, "mrr": round(self.mrr / self.n, 4)}
        for k in sorted(self.hits):
            out[f"hit@{k}"] = round(self.hits[k] / self.n, 4)
            out[f"recall@{k}"] = round(self.recall[k] / self.n, 4)
        return out


def evaluate_retrieval(
    questions: Sequence[Question],
    rank_articles: Callable[[str, int], list[str]],
    ks: Sequence[int] = (1, 3, 5, 10),
) -> tuple[dict, list[dict]]:
    """`rank_articles(question_text, depth)` returns article ids, best first. Returns the summary
    per question type (plus "all") and one record per question for error analysis."""
    depth = max(ks)
    per_type: dict[str, RetrievalScores] = {}
    overall = RetrievalScores()
    records = []
    for q in questions:
        if not q.answerable:
            continue
        ranked = dedupe_articles(rank_articles(q.question, depth))[:depth]
        per_type.setdefault(q.type, RetrievalScores()).add(ranked, q.gold, ks)
        overall.add(ranked, q.gold, ks)
        first = next((i + 1 for i, a in enumerate(ranked) if a in q.gold), None)
        records.append({"id": q.id, "type": q.type, "gold": list(q.gold), "ranked": ranked, "first_gold_rank": first})
    summary = {t: per_type[t].summary() for t in TYPES if t in per_type}
    summary["all"] = overall.summary()
    return summary, records

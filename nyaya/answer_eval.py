"""Scores generated answers against the question set.

Per answerable question: did the system answer (not refuse), and how do its citations compare with
the gold articles (precision: cited articles that are gold; recall: gold articles that were cited)?
Per unanswerable question: did it refuse? Faithfulness (are the answer's claims supported by the
cited text?) is scored separately by an LLM judge (nyaya/judge.py), because it needs a model.
"""
from __future__ import annotations

from nyaya.answer import Answer
from nyaya.evaluation import TYPES, Question


def score_answer(q: Question, a: Answer) -> dict:
    rec = {"id": q.id, "type": q.type, "gold": list(q.gold), "cited": a.citations, "refused": a.refused,
           "unsupported": a.unsupported_citations, "parse_error": a.parse_error}
    if not q.answerable:
        rec["correct_refusal"] = a.refused
        return rec
    gold, cited = set(q.gold), set(a.citations)
    rec["answered"] = not a.refused
    rec["citation_precision"] = len(cited & gold) / len(cited) if cited else 0.0
    rec["citation_recall"] = len(cited & gold) / len(gold)
    rec["any_gold_cited"] = bool(cited & gold)
    return rec


def summarize(records: list[dict]) -> dict:
    def agg(rs):
        out = {"n": len(rs)}
        ans = [r for r in rs if "answered" in r]
        if ans:
            out["answered"] = round(sum(r["answered"] for r in ans) / len(ans), 4)
            out["citation_precision"] = round(sum(r["citation_precision"] for r in ans) / len(ans), 4)
            out["citation_recall"] = round(sum(r["citation_recall"] for r in ans) / len(ans), 4)
            out["any_gold_cited"] = round(sum(r["any_gold_cited"] for r in ans) / len(ans), 4)
        un = [r for r in rs if "correct_refusal" in r]
        if un:
            out["correct_refusal"] = round(sum(r["correct_refusal"] for r in un) / len(un), 4)
        out["unsupported_citation_rate"] = round(sum(bool(r["unsupported"]) for r in rs) / len(rs), 4) if rs else 0.0
        out["parse_errors"] = sum(r["parse_error"] for r in rs)
        return out

    by_type = {t: agg([r for r in records if r["type"] == t]) for t in TYPES if any(r["type"] == t for r in records)}
    by_type["all"] = agg(records)
    return by_type

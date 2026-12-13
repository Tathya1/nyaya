"""Loads the Constitution and splits it into citable passages.

Every passage keeps the article it came from, so whatever retrieval or the model uses can be cited
as "Article 22(2)". Long articles are split at their top-level clauses ("(1)", "(2)", ...); a clause
that is still too long is split at its sub-clauses, then by sentences, never mid-sentence.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "data" / "constitution_of_india.json"
MAX_PASSAGE_CHARS = 1500


@dataclass(frozen=True)
class Article:
    id: str      # "21", "21A", "0" for the Preamble
    title: str
    text: str

    @property
    def label(self) -> str:
        return "Preamble" if self.id == "0" else f"Article {self.id}"


@dataclass(frozen=True)
class Passage:
    id: str          # "21", or "22.2" for clause (2) of article 22, "368.2-3" for a merged run
    article: str     # article id this passage cites
    clause: str      # "" for a whole article, "(2)" or "(2)-(3)" for clauses
    title: str
    text: str

    @property
    def citation(self) -> str:
        base = "Preamble" if self.article == "0" else f"Article {self.article}"
        return base + self.clause

    def indexed_text(self) -> str:
        """What retrieval sees: the citation and title help keyword search ("Article 21", "Rajya Sabha")."""
        return f"{self.citation}. {self.title}. {self.text}"


def normalize_id(raw) -> str:
    return re.sub(r"\s+", "", str(raw)).upper()


def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\s*\n\s*", "\n", text)
    return text.strip()


def load_articles(path: Path | str = DEFAULT_PATH) -> list[Article]:
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)
    articles = [Article(normalize_id(e["article"]), clean_text(e["title"]), clean_text(e["description"])) for e in raw]
    ids = [a.id for a in articles]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        raise ValueError(f"duplicate article ids: {sorted(dupes)}")
    return articles


_CLAUSE = re.compile(r"(?:^|\n)(?=\((\d+[A-Z]?)\)\s)")
_SUBCLAUSE = re.compile(r"\n(?=\([a-z]{1,4}\)\s)")
_SENTENCE = re.compile(r"(?<=[.;:])\s+")


def _pack(pieces: list[str], limit: int) -> list[str]:
    """Greedily joins consecutive pieces into chunks of at most `limit` characters (a single piece
    longer than the limit becomes its own chunk)."""
    out, cur = [], ""
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        if cur and len(cur) + 1 + len(p) > limit:
            out.append(cur)
            cur = p
        else:
            cur = f"{cur}\n{p}" if cur else p
    if cur:
        out.append(cur)
    return out


def _split_long(text: str, limit: int) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts = _SUBCLAUSE.split(text)
    if len(parts) == 1:
        parts = _SENTENCE.split(text)
    return _pack(parts, limit)


def split_article(article: Article, limit: int = MAX_PASSAGE_CHARS) -> list[Passage]:
    if len(article.text) <= limit:
        return [Passage(article.id, article.id, "", article.title, article.text)]
    # Top-level clauses with their numbers.
    starts = [(m.start(), m.group(1)) for m in _CLAUSE.finditer(article.text)]
    if not starts:
        chunks = _split_long(article.text, limit)
        return [Passage(f"{article.id}~{i + 1}", article.id, "", article.title, c) for i, c in enumerate(chunks)]
    clauses = []
    if starts[0][0] > 0:  # text before clause (1), e.g. an introduction
        clauses.append(("", article.text[: starts[0][0]]))
    for i, (pos, num) in enumerate(starts):
        end = starts[i + 1][0] if i + 1 < len(starts) else len(article.text)
        clauses.append((num, article.text[pos:end].strip()))
    # Merge short consecutive clauses, split over-long ones, keeping the clause range in the citation.
    passages: list[Passage] = []
    group: list[tuple[str, str]] = []

    def flush():
        if not group:
            return
        nums = [n for n, _ in group if n]
        clause = ""
        if nums:
            clause = f"({nums[0]})" if len(nums) == 1 else f"({nums[0]})-({nums[-1]})"
        text = "\n".join(t for _, t in group)
        pid = article.id + ("." + "-".join(dict.fromkeys([nums[0], nums[-1]])) if nums else ".0")
        passages.append(Passage(pid, article.id, clause, article.title, text))
        group.clear()

    for num, text in clauses:
        if len(text) > limit:
            flush()
            for j, chunk in enumerate(_split_long(text, limit)):
                passages.append(Passage(f"{article.id}.{num or 0}~{j + 1}", article.id, f"({num})" if num else "",
                                        article.title, chunk))
            continue
        if group and sum(len(t) for _, t in group) + len(text) > limit:
            flush()
        group.append((num, text))
    flush()
    return passages


def build_passages(articles: list[Article], limit: int = MAX_PASSAGE_CHARS) -> list[Passage]:
    out: list[Passage] = []
    for a in articles:
        out.extend(split_article(a, limit))
    ids = [p.id for p in out]
    if len(ids) != len(set(ids)):
        raise ValueError("passage ids are not unique")
    return out

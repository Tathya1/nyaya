"""Grounded answering: retrieve passages, ask the model to answer only from them, cite the
articles it used, and refuse when they do not contain the answer.

The model replies in JSON: {"answerable": bool, "answer": str, "citations": ["22", ...]}. Citations
are then checked against the passages it was shown: a citation to an article that was not in the
context is recorded as unsupported (it can only have come from the model's memory).
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

from nyaya.corpus import Passage
from nyaya.llm import ChatClient

SYSTEM_PROMPT = """You answer questions about the Constitution of India using ONLY the excerpts provided.

Rules:
- Use only the excerpts. Do not use outside knowledge, even if you are sure of it.
- If the excerpts do not contain the answer, set "answerable" to false and say briefly that the provided text does not answer the question.
- Cite every article you rely on by its number exactly as written in the excerpt header (for example "21A" or "243ZT"; the Preamble is "0").
- Be concise: at most 5 sentences. Quote short phrases from the text when precision matters.

Reply with a JSON object only:
{"answerable": true or false, "answer": "...", "citations": ["article number", ...]}"""


def format_context(passages: list[Passage]) -> str:
    # No excerpt numbers: models cited "[1]" (the excerpt) instead of the article, which reads as Article 1.
    return "\n\n".join(f"{p.citation} - {p.title}\n{p.text}" for p in passages)


def build_messages(question: str, passages: list[Passage]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Excerpts:\n\n{format_context(passages)}\n\nQuestion: {question}"},
    ]


_ID = re.compile(r"\d+[A-Z]{0,2}", re.I)


def normalize_citation(c) -> str | None:
    """"Article 22(1)" -> "22", "21a" -> "21A", "Preamble" -> "0". A bare bracketed number ("[1]")
    is an excerpt label, not an article, and gives None."""
    s = str(c).strip()
    if re.fullmatch(r"\[\s*\d+\s*\]", s):
        return None
    if s.lower().startswith("preamble"):
        return "0"
    m = _ID.search(s)
    return m.group(0).upper() if m else None


def parse_reply(text: str) -> dict:
    """Parses the model's JSON reply, tolerating code fences or text around the object."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        obj = json.loads(t)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            return {"answerable": None, "answer": text.strip(), "citations": [], "raw_citations": [], "parse_error": True}
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return {"answerable": None, "answer": text.strip(), "citations": [], "raw_citations": [], "parse_error": True}
    cites = obj.get("citations") or []
    if isinstance(cites, (str, int)):
        cites = [cites]
    norm = [c for c in (normalize_citation(x) for x in cites) if c]
    return {"answerable": obj.get("answerable"), "answer": str(obj.get("answer", "")).strip(),
            "citations": list(dict.fromkeys(norm)), "raw_citations": [str(x) for x in cites], "parse_error": False}


@dataclass
class Answer:
    question: str
    answer: str
    answerable: bool | None
    citations: list[str]
    unsupported_citations: list[str]
    context: list[str] = field(default_factory=list)  # passage ids shown to the model
    parse_error: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    llm_seconds: float = 0.0
    total_seconds: float = 0.0
    steps: int = 1                                       # model calls (agent mode can take several)
    tool_calls: list[dict] = field(default_factory=list)  # agent mode: the tools it used, in order
    finish_reason: str = ""                              # of the last model call; "length" = truncated
    raw_citations: list[str] = field(default_factory=list)  # as the model wrote them, before normalizing

    @property
    def refused(self) -> bool:
        return self.answerable is False


def answer_question(question: str, retriever, client: ChatClient, k: int = 6, max_tokens: int = 600) -> Answer:
    t0 = time.time()
    passages = [p for p, _ in retriever.search(question, k)]
    comp = client.complete(build_messages(question, passages), json_mode=True, max_tokens=max_tokens)
    reply = parse_reply(comp.text)
    shown = {p.article for p in passages}
    cites = reply["citations"]
    return Answer(question, reply["answer"], reply["answerable"], cites, [c for c in cites if c not in shown],
                  [p.id for p in passages], reply["parse_error"], comp.prompt_tokens, comp.completion_tokens,
                  comp.seconds, time.time() - t0, finish_reason=comp.finish_reason,
                  raw_citations=reply["raw_citations"])

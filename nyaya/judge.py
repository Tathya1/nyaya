"""LLM-as-judge for faithfulness: is every claim in the answer supported by the excerpts it cites?

The judge sees only the answer and the text of the cited articles' passages that were in the
context, never the gold labels. It splits the answer into claims and marks each supported or not;
faithfulness is the supported fraction. A judge can be wrong too, so scripts/sample_for_human_check.py
draws a sample for hand-labelling, and the judge's agreement with those labels is reported with it.
"""
from __future__ import annotations

import json
import re

from nyaya.corpus import Passage
from nyaya.llm import ChatClient

JUDGE_PROMPT = """You check whether an answer is supported by source excerpts from the Constitution of India.

Split the ANSWER into its individual factual claims (ignore statements that the text does not answer something). For each claim, decide whether the EXCERPTS state it or directly imply it. Do not use outside knowledge: a claim that is true but not in the excerpts is "unsupported".

Reply with JSON only:
{"claims": [{"claim": "...", "supported": true or false}]}"""


def judge_messages(answer: str, excerpts: list[Passage]) -> list[dict]:
    ctx = "\n\n".join(f"{p.citation} - {p.title}\n{p.text}" for p in excerpts) or "(none)"
    return [{"role": "system", "content": JUDGE_PROMPT},
            {"role": "user", "content": f"EXCERPTS:\n\n{ctx}\n\nANSWER:\n{answer}"}]


def parse_judgement(text: str) -> list[dict] | None:
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    try:
        claims = json.loads(m.group(0)).get("claims")
    except json.JSONDecodeError:
        return None
    if not isinstance(claims, list):
        return None
    return [{"claim": str(c.get("claim", "")), "supported": bool(c.get("supported"))} for c in claims if isinstance(c, dict)]


def faithfulness(claims: list[dict] | None) -> float | None:
    """Supported fraction; None when the judge's reply could not be parsed; 1.0 for no claims
    (a refusal makes no claims to be unsupported)."""
    if claims is None:
        return None
    if not claims:
        return 1.0
    return sum(c["supported"] for c in claims) / len(claims)


def judge(client: ChatClient, answer: str, excerpts: list[Passage], max_tokens: int = 800) -> tuple[list[dict] | None, float | None]:
    claims = parse_judgement(client.complete(judge_messages(answer, excerpts), json_mode=True, max_tokens=max_tokens).text)
    return claims, faithfulness(claims)

"""Agent mode: the model can look things up before it answers.

Single-shot answering sees only the top-k retrieved passages. Questions that span several articles
("How do Articles 74 and 163 differ?", or "who appoints X and who can remove them?") often need a
passage that the first retrieval missed. Here the model starts from the same top-k passages as
single-shot, and may then call tools over the corpus before giving its answer:

- search(query): BM25/hybrid search, top 5 passages;
- get_article(number): every passage of one article;
- answer(answerable, answer, citations): ends the episode.

Tool calls use the OpenAI function-calling format, so this works with any compatible endpoint that
supports tools (Groq, OpenAI, vLLM, llama.cpp with --jinja). The number of steps is capped; at the
cap the model is forced to call `answer`. Every passage returned by a tool counts as shown, so a
citation is unsupported only if the cited article never appeared in the episode.
"""
from __future__ import annotations

import json
import time

from nyaya.answer import Answer, format_context, normalize_citation, parse_reply
from nyaya.corpus import Passage, normalize_id
from nyaya.llm import ToolCallError, ToolChatClient

INVALID_CALL_NUDGE = ("Your last tool call could not be parsed: tool arguments must be a JSON object. "
                      "Call one of the tools again with valid JSON arguments.")

AGENT_PROMPT = """You answer questions about the Constitution of India using ONLY text from the constitution that you have been shown.

You start with some retrieved excerpts. If they are not enough (for example the question involves several articles, or an excerpt refers to another article), use the tools:
- search(query) finds more excerpts;
- get_article(number) returns the full text of one article.
Do not use outside knowledge, even if you are sure of it. When you are done, call answer(...) exactly once:
- answerable: false if the text you were shown does not answer the question;
- answer: at most 5 sentences, quoting short phrases when precision matters;
- citations: the article numbers you relied on, exactly as written in the excerpt headers ("21A", "243ZT"; the Preamble is "0")."""

TOOLS = [
    {"type": "function", "function": {
        "name": "search", "description": "Search the Constitution of India; returns the 5 most relevant excerpts.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_article", "description": "Full text of one article, by number (e.g. \"21A\", \"370\").",
        "parameters": {"type": "object", "properties": {"number": {"type": "string"}}, "required": ["number"]}}},
    {"type": "function", "function": {
        "name": "answer", "description": "Give the final answer. Call exactly once, last.",
        "parameters": {"type": "object", "properties": {
            "answerable": {"type": "boolean"},
            "answer": {"type": "string"},
            "citations": {"type": "array", "items": {"type": "string"}}},
            "required": ["answerable", "answer", "citations"]}}},
]

SEARCH_K = 5


class Toolbox:
    """Executes tool calls against the corpus and remembers every passage it has shown."""

    def __init__(self, retriever, passages: list[Passage]):
        self.retriever = retriever
        self.by_article: dict[str, list[Passage]] = {}
        for p in passages:
            self.by_article.setdefault(p.article, []).append(p)
        self.shown: dict[str, Passage] = {}

    def show(self, ps: list[Passage]) -> str:
        for p in ps:
            self.shown.setdefault(p.id, p)
        return format_context(ps)

    def call(self, name: str, args: dict) -> str:
        if name == "search":
            q = str(args.get("query", "")).strip()
            if not q:
                return "error: empty query"
            return self.show([p for p, _ in self.retriever.search(q, SEARCH_K)]) or "no results"
        if name == "get_article":
            num = normalize_citation(args.get("number", ""))
            ps = self.by_article.get(normalize_id(num)) if num else None
            if not ps:
                return f"error: no article {args.get('number')!r} in this text (it may have been repealed)"
            return self.show(ps)
        return f"error: unknown tool {name!r}"


def _args(call: dict) -> dict:
    try:
        a = json.loads(call["function"].get("arguments") or "{}")
        return a if isinstance(a, dict) else {}
    except json.JSONDecodeError:
        return {}


def answer_with_agent(question: str, retriever, passages: list[Passage], client: ToolChatClient,
                      k: int = 6, max_steps: int = 5, max_tokens: int = 700) -> Answer:
    t0 = time.time()
    box = Toolbox(retriever, passages)
    first = box.show([p for p, _ in retriever.search(question, k)])
    messages = [{"role": "system", "content": AGENT_PROMPT},
                {"role": "user", "content": f"Excerpts:\n\n{first}\n\nQuestion: {question}"}]
    ptok = ctok = 0
    llm_s = 0.0
    trace: list[dict] = []
    final: dict | None = None
    parse_error = False
    model_calls = 0
    comp = None

    for step in range(max_steps + 1):
        forced = step == max_steps
        choice = {"type": "function", "function": {"name": "answer"}} if forced else "auto"
        try:
            msg, comp = client.chat(messages, tools=TOOLS, tool_choice=choice, max_tokens=max_tokens)
        except ToolCallError as e:
            # The model wrote a malformed tool call (e.g. prose as arguments). Tell it and let it retry;
            # this uses up a step, and the server reports no token usage for the failed call.
            model_calls += 1
            trace.append({"tool": "invalid_call", "failed_generation": e.failed_generation[:500]})
            messages.append({"role": "user", "content": INVALID_CALL_NUDGE})
            continue
        model_calls += 1
        ptok, ctok, llm_s = ptok + comp.prompt_tokens, ctok + comp.completion_tokens, llm_s + comp.seconds
        calls = msg.get("tool_calls") or []
        if not calls:
            # No tool call: accept a JSON answer in the content, as single-shot does.
            final = parse_reply(comp.text)
            parse_error = final.pop("parse_error")
            trace.append({"tool": None})
            break
        messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for call in calls:
            name, args = call["function"]["name"], _args(call)
            if name == "answer" and final is None:
                final = args
                trace.append({"tool": "answer"})
                continue
            if name == "answer":
                continue
            result = box.call(name, args)
            trace.append({"tool": name, "args": args})
            messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
        if final is not None:
            break

    if final is None:
        final, parse_error = {"answerable": None, "answer": "", "citations": []}, True
    cites = final.get("citations") or []
    if isinstance(cites, (str, int)):
        cites = [cites]
    raw_cites = final.get("raw_citations") or [str(x) for x in cites]
    cites = list(dict.fromkeys(c for c in (normalize_citation(x) for x in cites) if c))
    shown_articles = {p.article for p in box.shown.values()}
    return Answer(question, str(final.get("answer", "")).strip(), final.get("answerable"), cites,
                  [c for c in cites if c not in shown_articles], list(box.shown), parse_error,
                  ptok, ctok, llm_s, time.time() - t0, steps=model_calls, tool_calls=trace,
                  finish_reason=comp.finish_reason if comp else "", raw_citations=raw_cites)

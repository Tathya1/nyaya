"""Agent mode with a scripted fake model: tool execution, what counts as shown, the step cap."""
import json

from nyaya.agent import answer_with_agent
from nyaya.corpus import build_passages, load_articles
from nyaya.llm import Completion, ToolCallError
from nyaya.retrievers import BM25Retriever

PASSAGES = build_passages(load_articles())
RETRIEVER = BM25Retriever(PASSAGES, stem=True, follow_refs=True)


def call(name, **args):
    return {"id": f"c-{name}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


class Scripted:
    model = "fake"

    def __init__(self, turns):
        self.turns, self.requests = list(turns), []

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=600):
        self.requests.append({"messages": [dict(m) for m in messages], "tool_choice": tool_choice})
        msg = self.turns.pop(0)
        if isinstance(msg, Exception):
            raise msg
        return msg, Completion(msg.get("content") or "", 10, 5, 0.01)


def test_agent_fetches_article_and_cites_it():
    q = "Who appoints the Comptroller and Auditor-General?"
    model = Scripted([
        {"content": None, "tool_calls": [call("get_article", number="Article 148")]},
        {"content": None, "tool_calls": [call("answer", answerable=True, answer="The President.", citations=["148"])]},
    ])
    a = answer_with_agent(q, RETRIEVER, PASSAGES, model, k=2)
    assert a.citations == ["148"] and a.unsupported_citations == [] and not a.refused
    assert a.steps == 2 and [c["tool"] for c in a.tool_calls] == ["get_article", "answer"]
    tool_msg = model.requests[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and "Comptroller" in tool_msg["content"]
    assert "148" in {p.article for p in PASSAGES if p.id in a.context}
    assert a.prompt_tokens == 20


def test_citation_never_shown_is_unsupported_and_bad_article_is_an_error():
    model = Scripted([
        {"content": None, "tool_calls": [call("get_article", number="320")]},
        {"content": None, "tool_calls": [call("answer", answerable=True, answer="x", citations=["999"])]},
    ])
    a = answer_with_agent("What does the text say about public service commissions?", RETRIEVER, PASSAGES, model, k=1)
    assert a.unsupported_citations == ["999"]
    assert model.requests[1]["messages"][-1]["content"].startswith("error: no article")


def test_step_cap_forces_answer():
    loops = [{"content": None, "tool_calls": [call("search", query="emergency")]}] * 2
    model = Scripted(loops + [{"content": None, "tool_calls": [call("answer", answerable=False, answer="Not in text.", citations=[])]}])
    a = answer_with_agent("q?", RETRIEVER, PASSAGES, model, k=1, max_steps=2)
    assert a.refused and a.steps == 3
    assert model.requests[-1]["tool_choice"] == {"type": "function", "function": {"name": "answer"}}
    assert model.requests[0]["tool_choice"] == "auto"


def test_plain_json_reply_without_tools_is_accepted():
    model = Scripted([{"content": '{"answerable": true, "answer": "Yes.", "citations": ["Article 21"]}'}])
    a = answer_with_agent("Right to life?", RETRIEVER, PASSAGES, model, k=3)
    assert a.citations == ["21"] and not a.parse_error and a.steps == 1


def test_malformed_tool_call_is_reported_back_and_retried():
    bad = ToolCallError("tool_use_failed", '{"name": "answer", "arguments": The President.}')
    model = Scripted([bad, {"content": None, "tool_calls": [call("answer", answerable=True, answer="The President.", citations=["148"])]}])
    a = answer_with_agent("Who appoints the CAG?", RETRIEVER, PASSAGES, model, k=2)
    assert a.citations == ["148"] and not a.parse_error and a.steps == 2
    assert [c["tool"] for c in a.tool_calls] == ["invalid_call", "answer"]
    assert "could not be parsed" in model.requests[1]["messages"][-1]["content"]


def test_malformed_final_answer_is_a_parse_error():
    model = Scripted([ToolCallError("tool_use_failed")] * 2)
    a = answer_with_agent("q?", RETRIEVER, PASSAGES, model, k=1, max_steps=1)
    assert a.parse_error and a.answerable is None and a.steps == 2

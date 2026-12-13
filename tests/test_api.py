import json

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from nyaya.api import create_app  # noqa: E402
from nyaya.corpus import build_passages, load_articles  # noqa: E402
from nyaya.llm import Completion  # noqa: E402
from nyaya.retrievers import BM25Retriever  # noqa: E402

PASSAGES = build_passages(load_articles())
RETRIEVER = BM25Retriever(PASSAGES, stem=True, follow_refs=True)


class Fake:
    model = "fake"

    def complete(self, messages, *, json_mode=False, max_tokens=600):
        return Completion(json.dumps({"answerable": True, "answer": "Protection of life.", "citations": ["21", "999"]}), 50, 9, 0.01)

    def chat(self, messages, *, tools=None, tool_choice=None, max_tokens=600):
        if not any(m["role"] == "tool" for m in messages):
            tc = [{"id": "1", "type": "function", "function": {"name": "get_article", "arguments": '{"number": "22"}'}}]
        else:
            tc = [{"id": "2", "type": "function", "function": {"name": "answer",
                   "arguments": '{"answerable": true, "answer": "x", "citations": ["21", "22"]}'}}]
        return {"content": None, "tool_calls": tc}, Completion("", 40, 5, 0.01)


@pytest.fixture(scope="module")
def api():
    return TestClient(create_app(RETRIEVER, PASSAGES, Fake()))


def test_health_and_article(api):
    h = api.get("/health").json()
    assert h["ok"] and h["passages"] == len(PASSAGES) and h["retriever"] == "bm25+stem+refs"
    a = api.get("/articles/Article 21A").json()
    assert a["article"] == "21A" and "free and compulsory education" in a["passages"][0]["text"]
    assert api.get("/articles/320").status_code == 404


def test_search_marks_explicit_reference_without_score(api):
    hits = api.get("/search", params={"q": "What does Article 19 say?", "k": 3}).json()
    assert hits[0]["article"] == "19" and hits[0]["score"] is None
    assert api.get("/search", params={"q": "x"}).status_code == 422


def test_ask_single_and_agent(api):
    r = api.post("/ask", json={"question": "What does Article 21 protect?"}).json()
    assert r["citations"] == ["21", "999"] and r["unsupported_citations"] == ["999"]
    assert r["passages"][0]["article"] == "21" and r["mode"] == "single" and r["steps"] == 1
    r = api.post("/ask", json={"question": "Compare Articles 21 and 22", "mode": "agent", "k": 2}).json()
    assert r["unsupported_citations"] == [] and r["steps"] == 2 and r["tool_calls"][0]["tool"] == "get_article"
    assert api.post("/ask", json={"question": "x"}).status_code == 422


def test_ask_without_model_is_503(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("NYAYA_BASE_URL", raising=False)
    c = TestClient(create_app(RETRIEVER, PASSAGES, client=None))
    assert c.get("/health").json()["model"] is None
    assert c.post("/ask", json={"question": "What is Article 21?"}).status_code == 503

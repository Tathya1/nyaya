"""HTTP API: search, read articles, and ask grounded questions.

    uvicorn nyaya.api:app --port 8000

Configuration comes from the environment, never from files:
    NYAYA_RETRIEVER   retriever name (default bm25+stem+refs; see nyaya.retrievers.make_retriever)
    NYAYA_BASE_URL    OpenAI-compatible endpoint (default Groq)
    NYAYA_MODEL       model name (default llama-3.3-70b-versatile)
    NYAYA_KEY_ENV     name of the variable holding the API key (default GROQ_API_KEY)
    NYAYA_CORS        comma-separated allowed origins for the web UI (default http://localhost:3000)

Search and article lookup work without an API key; /ask returns 503 until a key is set or
NYAYA_BASE_URL points at a local server (http://localhost..., e.g. llama.cpp or PrefixGate).
"""
from __future__ import annotations

import os
from dataclasses import asdict
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from nyaya.agent import answer_with_agent
from nyaya.answer import answer_question, normalize_citation
from nyaya.corpus import Passage, build_passages, load_articles, normalize_id
from nyaya.llm import OpenAICompatibleClient
from nyaya.retrievers import make_retriever


class PassageOut(BaseModel):
    id: str
    article: str
    citation: str
    title: str
    text: str
    score: float | None = None


class ArticleOut(BaseModel):
    article: str
    title: str
    passages: list[PassageOut]


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["single", "agent"] = "single"
    k: int = Field(6, ge=1, le=20)


class AskOut(BaseModel):
    question: str
    answer: str
    answerable: bool | None
    citations: list[str]
    unsupported_citations: list[str]
    passages: list[PassageOut]       # everything the model was shown, in order
    mode: str
    steps: int
    tool_calls: list[dict]
    prompt_tokens: int
    completion_tokens: int
    seconds: float


def _out(p: Passage, score: float | None = None) -> PassageOut:
    # inf marks an explicitly referenced article; JSON has no infinity.
    s = None if score is None or score == float("inf") else round(score, 4)
    return PassageOut(id=p.id, article=p.article, citation=p.citation, title=p.title, text=p.text, score=s)


def create_app(retriever=None, passages: list[Passage] | None = None, client=None) -> FastAPI:
    """Tests inject a retriever and a fake client; production builds them from the environment."""
    passages = passages if passages is not None else build_passages(load_articles())
    retriever = retriever or make_retriever(os.environ.get("NYAYA_RETRIEVER", "bm25+stem+refs"), passages)
    if client is None:
        key_env = os.environ.get("NYAYA_KEY_ENV", "GROQ_API_KEY")
        if os.environ.get(key_env) or os.environ.get("NYAYA_BASE_URL", "").startswith("http://localhost"):
            client = OpenAICompatibleClient(os.environ.get("NYAYA_BASE_URL", "https://api.groq.com/openai/v1"),
                                            os.environ.get("NYAYA_MODEL", "llama-3.3-70b-versatile"), key_env=key_env)
    by_id = {p.id: p for p in passages}
    by_article: dict[str, list[Passage]] = {}
    for p in passages:
        by_article.setdefault(p.article, []).append(p)

    app = FastAPI(title="nyaya", description="Grounded Q&A over the Constitution of India", version="0.1.0")
    app.add_middleware(CORSMiddleware, allow_methods=["GET", "POST"], allow_headers=["*"],
                       allow_origins=[o.strip() for o in os.environ.get("NYAYA_CORS", "http://localhost:3000").split(",")])

    @app.get("/health")
    def health():
        return {"ok": True, "passages": len(passages), "articles": len(by_article),
                "retriever": getattr(retriever, "name", type(retriever).__name__),
                "model": getattr(client, "model", None)}

    @app.get("/search", response_model=list[PassageOut])
    def search(q: str = Query(min_length=2, max_length=500), k: int = Query(10, ge=1, le=50)):
        return [_out(p, s) for p, s in retriever.search(q, k)]

    @app.get("/articles/{number}", response_model=ArticleOut)
    def article(number: str):
        num = normalize_citation(number)
        ps = by_article.get(normalize_id(num)) if num else None
        if not ps:
            raise HTTPException(404, f"no article {number!r} in this text (it may have been repealed)")
        return ArticleOut(article=ps[0].article, title=ps[0].title, passages=[_out(p) for p in ps])

    @app.post("/ask", response_model=AskOut)
    def ask(body: AskIn):
        if client is None:
            raise HTTPException(503, "no language model configured: set GROQ_API_KEY (or NYAYA_BASE_URL/NYAYA_MODEL)")
        if body.mode == "agent":
            a = answer_with_agent(body.question, retriever, passages, client, k=body.k)
        else:
            a = answer_question(body.question, retriever, client, k=body.k)
        d = asdict(a)
        return AskOut(question=a.question, answer=a.answer, answerable=a.answerable, citations=a.citations,
                      unsupported_citations=a.unsupported_citations,
                      passages=[_out(by_id[i]) for i in a.context if i in by_id], mode=body.mode,
                      steps=a.steps, tool_calls=d["tool_calls"], prompt_tokens=a.prompt_tokens,
                      completion_tokens=a.completion_tokens, seconds=round(a.total_seconds, 3))

    return app


def __getattr__(name):
    # `uvicorn nyaya.api:app` builds the app lazily, so importing this module (e.g. in tests) does not
    # load the corpus or read the environment.
    if name == "app":
        return create_app()
    raise AttributeError(name)

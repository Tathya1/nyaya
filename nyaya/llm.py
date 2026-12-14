"""A minimal client for OpenAI-compatible chat-completion APIs (Groq, OpenAI, a llama.cpp server,
or PrefixGate in front of any of them), using only the standard library."""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    finish_reason: str = ""  # "length" means the reply was cut off at max_tokens


class ToolCallError(RuntimeError):
    """The server could not parse what the model generated as a tool call (Groq: 400 "tool_use_failed"
    or "output_parse_failed").
    A model output error, not a request bug: the agent can tell the model and let it try again."""

    def __init__(self, message: str, failed_generation: str = ""):
        super().__init__(message)
        self.failed_generation = failed_generation


class DailyLimitError(RuntimeError):
    """A 429 for a per-day quota (Groq: "tokens per day (TPD)" / "requests per day (RPD)"). Not
    retried: waiting seconds will not help, and the caller should stop and resume later."""


class ChatClient(Protocol):
    model: str

    def complete(self, messages: list[dict], *, json_mode: bool = False, max_tokens: int = 600) -> Completion: ...


class ToolChatClient(ChatClient, Protocol):
    def chat(self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice=None,
             max_tokens: int = 600) -> tuple[dict, Completion]: ...


class OpenAICompatibleClient:
    """`base_url` like https://api.groq.com/openai/v1 or http://localhost:8080/v1. The API key comes
    from `api_key` or the environment variable named by `key_env` (never from source code).
    `extra_body` is merged into every request, e.g. {"reasoning_effort": "low"} for reasoning models."""

    def __init__(self, base_url: str, model: str, api_key: str | None = None, key_env: str = "GROQ_API_KEY",
                 timeout: float = 60.0, retries: int = 3, extra_body: dict | None = None):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.api_key = api_key if api_key is not None else os.environ.get(key_env, "")
        self.timeout, self.retries = timeout, retries

    def complete(self, messages: list[dict], *, json_mode: bool = False, max_tokens: int = 600) -> Completion:
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        return self._post(body)[1]

    def chat(self, messages: list[dict], *, tools: list[dict] | None = None, tool_choice=None,
             max_tokens: int = 600) -> tuple[dict, Completion]:
        """One chat turn with optional tool definitions (OpenAI function-calling format). Returns the
        assistant message as sent by the server (it may hold `tool_calls`) and its usage."""
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": max_tokens}
        if tools:
            body["tools"] = tools
            if tool_choice is not None:
                body["tool_choice"] = tool_choice
        return self._post(body)

    def _post(self, body: dict) -> tuple[dict, Completion]:
        body = {**body, **self.extra_body}
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=json.dumps(body).encode(),
            # A named User-Agent: Groq's CDN rejects urllib's default "Python-urllib/x.y" (403, error 1010).
            headers={"Content-Type": "application/json", "User-Agent": "nyaya/0.1",
                     **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})},
        )
        delay = 2.0
        for attempt in range(self.retries + 1):
            t0 = time.time()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as r:
                    data = json.loads(r.read())
                usage = data.get("usage") or {}
                choice = data["choices"][0]
                msg = choice["message"]
                return msg, Completion(msg.get("content") or "", usage.get("prompt_tokens", 0),
                                       usage.get("completion_tokens", 0), time.time() - t0,
                                       choice.get("finish_reason") or "")
            except urllib.error.HTTPError as e:
                if e.code == 429:
                    detail = e.read().decode(errors="replace")
                    if "per day" in detail.lower():
                        raise DailyLimitError(detail[:500]) from e
                # 429 (rate limit) and 5xx are worth retrying; anything else is a bug in the request.
                if attempt == self.retries or not (e.code == 429 or e.code >= 500):
                    detail = e.read().decode(errors="replace")[:4000]
                    if e.code == 400 and ("tool_use_failed" in detail or "output_parse_failed" in detail):
                        try:
                            gen = json.loads(detail)["error"].get("failed_generation", "")
                        except (ValueError, KeyError, TypeError):
                            gen = ""
                        raise ToolCallError(detail[:1000], gen) from e
                    raise RuntimeError(f"HTTP {e.code} from {self.base_url}: {detail}") from e
                retry_after = e.headers.get("Retry-After")
                time.sleep(float(retry_after) if retry_after and retry_after.replace(".", "").isdigit() else delay)
                delay *= 2
        raise RuntimeError("unreachable")

"""The stdlib OpenAI-compatible client against a local stub server: request shape, retries, usage."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from nyaya.llm import DailyLimitError, OpenAICompatibleClient, ToolCallError


agents = []


def serve(responses):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
            agents.append(self.headers.get("User-Agent"))
            seen.append((self.path, self.headers.get("Authorization"), json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            code, body = responses.pop(0)
            out = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            if code == 429:
                self.send_header("Retry-After", "0")
            self.send_header("Content-Length", str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, seen


def test_client_sends_openai_request_and_retries_on_429():
    ok = {"choices": [{"message": {"content": "hello"}}], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
    srv, seen = serve([(429, {"error": "slow down"}), (200, ok)])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="secret", retries=2)
        out = c.complete([{"role": "user", "content": "hi"}], json_mode=True)
    finally:
        srv.shutdown()
    assert out.text == "hello" and out.prompt_tokens == 7 and out.completion_tokens == 2
    assert len(seen) == 2
    path, auth, body = seen[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer secret"
    assert body["model"] == "m" and body["temperature"] == 0 and body["response_format"] == {"type": "json_object"}


def test_client_does_not_retry_client_errors():
    srv, seen = serve([(400, {"error": "bad"})])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="", retries=3)
        try:
            c.complete([{"role": "user", "content": "hi"}])
            raised = False
        except Exception:
            raised = True
    finally:
        srv.shutdown()
    assert raised and len(seen) == 1


def test_chat_sends_tools_and_returns_tool_calls():
    tc = [{"id": "1", "type": "function", "function": {"name": "search", "arguments": "{\"query\": \"x\"}"}}]
    srv, seen = serve([(200, {"choices": [{"message": {"content": None, "tool_calls": tc}}]})])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="")
        msg, comp = c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}], tool_choice="auto")
    finally:
        srv.shutdown()
    assert msg["tool_calls"] == tc and comp.text == ""
    _, auth, body = seen[0]
    assert auth is None and body["tools"] == [{"type": "function"}] and body["tool_choice"] == "auto"


def test_extra_body_is_sent_and_finish_reason_recorded():
    ok = {"choices": [{"message": {"content": "{\"a\": 1"}, "finish_reason": "length"}], "usage": {}}
    srv, seen = serve([(200, ok)])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="",
                                   extra_body={"reasoning_effort": "low"})
        out = c.complete([{"role": "user", "content": "hi"}], max_tokens=1500)
    finally:
        srv.shutdown()
    _, _, body = seen[0]
    assert body["reasoning_effort"] == "low" and body["max_tokens"] == 1500
    assert out.finish_reason == "length"


def test_daily_limit_is_raised_without_retrying():
    tpd = {"error": {"message": "Rate limit reached for model `m` on tokens per day (TPD): Limit 200000, Used 199000",
                     "type": "tokens", "code": "rate_limit_exceeded"}}
    srv, seen = serve([(429, tpd), (200, {"choices": [{"message": {"content": "x"}}]})])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="", retries=3)
        try:
            c.complete([{"role": "user", "content": "hi"}])
            err = None
        except DailyLimitError as e:
            err = e
    finally:
        srv.shutdown()
    assert err is not None and "per day" in str(err) and len(seen) == 1


def test_client_sends_a_named_user_agent():
    srv, _ = serve([(200, {"choices": [{"message": {"content": "x"}}]})])
    try:
        OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="").complete([{"role": "user", "content": "hi"}])
    finally:
        srv.shutdown()
    assert agents[-1] == "nyaya/0.1"  # Groq's CDN answers urllib's default agent with 403 (error 1010)


import pytest


@pytest.mark.parametrize("code", ["tool_use_failed", "output_parse_failed"])
def test_unparseable_model_output_raises_tool_call_error_with_the_generation(code):
    err = {"error": {"message": "Failed to parse tool call arguments as JSON", "type": "invalid_request_error",
                     "code": code, "failed_generation": "{\"name\": \"answer\", \"arguments\": prose}"}}
    srv, seen = serve([(400, err)])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="", retries=3)
        try:
            c.chat([{"role": "user", "content": "hi"}], tools=[{"type": "function"}])
            got = None
        except ToolCallError as e:
            got = e
    finally:
        srv.shutdown()
    assert got is not None and "prose" in got.failed_generation and len(seen) == 1


def test_final_429_error_keeps_the_response_body():
    slow = {"error": {"message": "Rate limit reached on tokens per minute (TPM): Limit 8000, Requested 9100"}}
    srv, _ = serve([(429, slow), (429, slow)])
    try:
        c = OpenAICompatibleClient(f"http://127.0.0.1:{srv.server_port}/v1", "m", api_key="", retries=1)
        with pytest.raises(RuntimeError, match="tokens per minute"):
            c.complete([{"role": "user", "content": "hi"}])
    finally:
        srv.shutdown()

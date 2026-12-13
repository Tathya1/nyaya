"""The stdlib OpenAI-compatible client against a local stub server: request shape, retries, usage."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from nyaya.llm import OpenAICompatibleClient


def serve(responses):
    seen = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_POST(self):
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

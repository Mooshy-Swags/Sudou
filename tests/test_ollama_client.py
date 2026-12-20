import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from sudou.ollama_client import OllamaClient, OllamaError


class _State:
    def __init__(self):
        self.requests = []
        self.next_chat = None
        self.next_status = 200
        self.get_status = 200
        self.raw_body = None


class _Handler(BaseHTTPRequestHandler):
    state: _State

    def log_message(self, *args):  # silence test output
        return

    def _record(self, body=None):
        self.state.requests.append(
            {"method": self.command, "path": self.path, "headers": dict(self.headers), "body": body}
        )

    def _send(self, code, payload, raw=False):
        data = payload if raw else json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        self._record()
        if self.state.get_status != 200:
            self._send(self.state.get_status, {"error": "server error"})
            return
        path = self.path
        if path.endswith("/api/version"):
            self._send(200, {"version": "9.9.9"})
        elif path.endswith("/api/tags"):
            self._send(
                200,
                {
                    "models": [
                        {"name": "zeta:latest", "size": 10, "details": {"parameter_size": "7B"}, "capabilities": ["tools"]},
                        {"name": "alpha:cloud", "size": 20, "remote_host": "https://ollama.com", "capabilities": ["tools", "vision"]},
                    ]
                },
            )
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            body = json.loads(raw.decode("utf-8")) if raw else None
        except Exception:
            body = None
        self._record(body)
        if self.path.endswith("/api/chat"):
            if self.state.next_status != 200:
                self._send(self.state.next_status, {"error": "unauthorized"})
            elif self.state.raw_body is not None:
                self._send(200, self.state.raw_body, raw=True)
            else:
                self._send(200, self.state.next_chat or {"message": {"role": "assistant", "content": "ok"}})
        else:
            self._send(404, {"error": "not found"})


@pytest.fixture()
def server():
    state = _State()

    class Handler(_Handler):
        pass

    Handler.state = state
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    host, port = httpd.server_address
    try:
        yield f"http://{host}:{port}", state
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=2)


def test_chat_parses_content_tool_calls_and_usage(server):
    base_url, state = server
    state.next_chat = {
        "model": "test-model",
        "message": {
            "role": "assistant",
            "content": "Hello!",
            "thinking": "hidden",
            "tool_calls": [
                {"id": "call_a", "function": {"name": "get_time", "arguments": {}}},
                {"function": {"name": "run_command", "arguments": '{"command": "ls"}'}},
                {"function": {"name": "broken", "arguments": "not json"}},
            ],
        },
        "prompt_eval_count": 123,
        "eval_count": 45,
        "done_reason": "stop",
    }
    client = OllamaClient(base_url, timeout=5)
    result = asyncio.run(
        client.chat(
            "test-model",
            [{"role": "user", "content": "hi"}],
            tools=[{"type": "function", "function": {"name": "get_time", "description": "d", "parameters": {}}}],
            options={"temperature": 0.4, "num_ctx": 4096, "skip": None},
            keep_alive="10m",
        )
    )
    assert result.content == "Hello!"
    assert result.thinking == "hidden"
    assert result.prompt_tokens == 123 and result.eval_tokens == 45
    assert result.model == "test-model"
    assert result.tool_calls[0] == {"id": "call_a", "function": {"name": "get_time", "arguments": {}}}
    assert result.tool_calls[1]["id"].startswith("call_")
    assert result.tool_calls[1]["function"]["arguments"] == {"command": "ls"}
    assert "__invalid_json__" in result.tool_calls[2]["function"]["arguments"]

    recorded = state.requests[-1]
    assert recorded["path"] == "/api/chat"
    assert recorded["headers"].get("Authorization") is None
    body = recorded["body"]
    assert body["model"] == "test-model"
    assert body["stream"] is False
    assert body["options"] == {"temperature": 0.4, "num_ctx": 4096}
    assert body["keep_alive"] == "10m"
    assert len(body["tools"]) == 1


def test_bearer_token_and_base_path_normalization(server):
    base_url, state = server
    client = OllamaClient(base_url + "/proxy/api/", api_key="sekret", verify_ssl=False, timeout=3)
    assert client.base_url == base_url + "/proxy"
    assert asyncio.run(client.version()) == "9.9.9"
    recorded = state.requests[-1]
    assert recorded["path"] == "/proxy/api/version"
    assert recorded["headers"]["Authorization"] == "Bearer sekret"

    client2 = OllamaClient(base_url + "/api/chat")
    assert client2.base_url == base_url


def test_list_models_and_test_connection(server):
    base_url, _state = server
    client = OllamaClient(base_url, timeout=3)
    models = asyncio.run(client.list_models())
    assert [m["name"] for m in models] == ["alpha:cloud", "zeta:latest"]
    assert models[0]["remote_host"] == "https://ollama.com"
    assert "vision" in models[0]["capabilities"]
    assert models[1]["parameter_size"] == "7B"

    result = asyncio.run(client.test_connection())
    assert result["ok"] is True
    assert result["version"] == "9.9.9"
    assert result["models"] == ["alpha:cloud", "zeta:latest"]


def test_http_error_includes_hint(server):
    base_url, state = server
    state.next_status = 401
    client = OllamaClient(base_url, timeout=3)
    with pytest.raises(OllamaError) as excinfo:
        asyncio.run(client.chat("m", [{"role": "user", "content": "hi"}]))
    text = str(excinfo.value)
    assert "HTTP 401" in text
    assert "API key" in text and "unauthorized" in text

    state.next_status = 404
    with pytest.raises(OllamaError) as excinfo2:
        asyncio.run(client.chat("missing", [{"role": "user", "content": "hi"}]))
    assert "HTTP 404" in str(excinfo2.value)
    assert "model name" in str(excinfo2.value)

    state.get_status = 500
    failed = asyncio.run(client.test_connection())
    assert failed["ok"] is False and "HTTP 500" in failed["error"]
    state.get_status = 200


def test_invalid_json_response(server):
    base_url, state = server
    state.raw_body = b"this is not json"
    client = OllamaClient(base_url, timeout=3)
    with pytest.raises(OllamaError) as excinfo:
        asyncio.run(client.chat("m", [{"role": "user", "content": "hi"}]))
    assert "invalid JSON" in str(excinfo.value)


def test_connection_refused_reports_error():
    client = OllamaClient("http://127.0.0.1:1", timeout=1)
    with pytest.raises(OllamaError) as excinfo:
        asyncio.run(client.version())
    assert "Cannot reach Ollama" in str(excinfo.value)
    result = asyncio.run(client.test_connection())
    assert result["ok"] is False
    assert "Cannot reach Ollama" in result["error"]


def test_chat_error_field_raises(server):
    base_url, state = server
    state.next_chat = {"error": "model 'x' not found"}
    client = OllamaClient(base_url, timeout=3)
    with pytest.raises(OllamaError, match="model 'x' not found"):
        asyncio.run(client.chat("x", [{"role": "user", "content": "hi"}]))

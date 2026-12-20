"""Minimal async Ollama client.

Works against any Ollama-compatible endpoint: a local daemon, Ollama Cloud, or
a self-hosted server behind a LAN address or reverse proxy.  Only the standard
library is used for HTTP so remote TLS and bearer-token handling stay simple.
"""

from __future__ import annotations

import asyncio
import json
import socket
import ssl
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class OllamaError(RuntimeError):
    """Raised when the Ollama endpoint cannot be reached or returns an error."""


@dataclass
class ChatResult:
    content: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    prompt_tokens: int = 0
    eval_tokens: int = 0
    model: str = ""
    done_reason: str = ""
    thinking: str = ""


def _normalize_tool_arguments(raw: Any) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        text = raw.strip()
        if not text:
            return {}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            return {"__invalid_json__": text}
        return parsed if isinstance(parsed, dict) else {"__invalid_json__": text}
    if raw is None:
        return {}
    return {"__invalid_json__": str(raw)}


def _parse_chat_response(data: dict[str, Any], requested_model: str) -> ChatResult:
    if isinstance(data.get("error"), str):
        raise OllamaError(data["error"])
    message = data.get("message") or {}
    calls: list[dict[str, Any]] = []
    for i, call in enumerate(message.get("tool_calls") or []):
        fn = call.get("function") or {}
        calls.append(
            {
                "id": call.get("id") or f"call_{i}",
                "function": {
                    "name": str(fn.get("name") or ""),
                    "arguments": _normalize_tool_arguments(fn.get("arguments")),
                },
            }
        )
    return ChatResult(
        content=str(message.get("content") or ""),
        tool_calls=calls,
        prompt_tokens=int(data.get("prompt_eval_count") or 0),
        eval_tokens=int(data.get("eval_count") or 0),
        model=str(data.get("model") or requested_model),
        done_reason=str(data.get("done_reason") or ""),
        thinking=str(message.get("thinking") or ""),
    )


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        api_key: str = "",
        verify_ssl: bool = True,
        timeout: float = 180.0,
    ) -> None:
        base = (base_url or "http://127.0.0.1:11434").strip().rstrip("/")
        for suffix in ("/api/chat", "/api"):
            if base.endswith(suffix):
                base = base[: -len(suffix)].rstrip("/")
        self.base_url = base or "http://127.0.0.1:11434"
        self.api_key = api_key or ""
        self.verify_ssl = verify_ssl
        self.timeout = float(timeout or 180.0)

    # ------------------------------------------------------------------ HTTP
    def _endpoint(self, path: str) -> str:
        return f"{self.base_url}{path}"

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json", "Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _ssl_context(self) -> ssl.SSLContext | None:
        if self.base_url.lower().startswith("https://") and not self.verify_ssl:
            return ssl._create_unverified_context()  # noqa: SLF001 - deliberate self-signed support
        return None

    def _request_sync(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        url = self._endpoint(path)
        data = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        effective_timeout = float(timeout or self.timeout)
        try:
            with urllib.request.urlopen(  # noqa: S310 - user-configured endpoint
                request, timeout=effective_timeout, context=self._ssl_context()
            ) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", "replace").strip()
            except Exception:
                pass
            if len(detail) > 400:
                detail = detail[:400] + "…"
            hint = ""
            if exc.code in (401, 403):
                hint = " (check the API key for this profile)"
            elif exc.code == 404:
                hint = " (is the model name correct and pulled on the server?)"
            raise OllamaError(f"Ollama at {self.base_url} returned HTTP {exc.code}{hint}: {detail or exc.reason}") from exc
        except urllib.error.URLError as exc:
            reason = exc.reason
            if isinstance(reason, ssl.SSLError):
                raise OllamaError(
                    f"TLS error talking to {self.base_url}: {reason}. "
                    "For a self-signed certificate, turn off 'Verify TLS' for this profile."
                ) from exc
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {reason}") from exc
        except (TimeoutError, socket.timeout) as exc:
            raise OllamaError(f"Ollama at {self.base_url} timed out after {effective_timeout:.0f}s") from exc
        except OSError as exc:
            raise OllamaError(f"Cannot reach Ollama at {self.base_url}: {exc}") from exc
        try:
            result = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise OllamaError(f"Ollama at {self.base_url} returned invalid JSON") from exc
        if not isinstance(result, dict):
            raise OllamaError(f"Ollama at {self.base_url} returned an unexpected response")
        return result

    async def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: float | None = None,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._request_sync, method, path, payload, timeout)

    # ------------------------------------------------------------------- API
    async def chat(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        options: dict[str, Any] | None = None,
        keep_alive: str | int | None = None,
        timeout: float | None = None,
    ) -> ChatResult:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
        if options:
            cleaned = {k: v for k, v in options.items() if v is not None}
            if cleaned:
                payload["options"] = cleaned
        if keep_alive not in (None, ""):
            payload["keep_alive"] = keep_alive
        data = await self._request("POST", "/api/chat", payload, timeout=timeout)
        return _parse_chat_response(data, model)

    async def list_models(self) -> list[dict[str, Any]]:
        data = await self._request("GET", "/api/tags", timeout=min(self.timeout, 15.0))
        models = data.get("models")
        if not isinstance(models, list):
            return []
        out: list[dict[str, Any]] = []
        for item in models:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            details = item.get("details") if isinstance(item.get("details"), dict) else {}
            out.append(
                {
                    "name": str(item["name"]),
                    "size": item.get("size"),
                    "capabilities": list(item.get("capabilities") or []),
                    "parameter_size": details.get("parameter_size", ""),
                    "remote_host": item.get("remote_host", ""),
                }
            )
        out.sort(key=lambda m: m["name"])
        return out

    async def version(self) -> str:
        data = await self._request("GET", "/api/version", timeout=min(self.timeout, 10.0))
        return str(data.get("version") or "unknown")

    async def test_connection(self) -> dict[str, Any]:
        try:
            version = await self.version()
            try:
                models = await self.list_models()
                names = [m["name"] for m in models]
                error = None
            except OllamaError as exc:
                names = []
                error = str(exc)
            return {
                "ok": True,
                "base_url": self.base_url,
                "version": version,
                "models": names,
                "warning": error,
            }
        except OllamaError as exc:
            return {"ok": False, "base_url": self.base_url, "error": str(exc), "models": []}

    def test_connection_sync(self) -> dict[str, Any]:
        return asyncio.run(self.test_connection())

    def list_models_sync(self) -> list[dict[str, Any]]:
        return asyncio.run(self.list_models())

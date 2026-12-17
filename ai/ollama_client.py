"""Reliable local Ollama HTTP client with streaming, timeouts, and error classification."""

from __future__ import annotations

import json
import re
import time
from typing import Callable, Iterator

import httpx

from ai.models import OllamaModelInfo, OllamaTestResult
from core.exceptions import (
    OllamaConnectionError,
    OllamaError,
    OllamaModelNotFoundError,
    OllamaOutOfMemoryError,
    OllamaTimeoutError,
)
from core.logging_config import get_logger


logger = get_logger("ai.ollama")
_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_think_tags(text: str) -> str:
    """Remove `<think>...</think>` blocks emitted by reasoning models."""
    return _THINK_TAG_RE.sub("", text or "").strip()


def classify_ollama_error_message(message: str, status_code: int | None = None, model: str = "") -> OllamaError:
    """Map raw Ollama HTTP status/error strings into typed MY CODER exceptions."""
    lowered = (message or "").lower()
    if any(
        needle in lowered
        for needle in (
            "out of memory",
            "not enough memory",
            "requires more system memory",
            "cudamalloc",
            "vram",
            "insufficient memory",
            "unable to allocate",
        )
    ):
        return OllamaOutOfMemoryError(
            f"Ollama ran out of memory for model '{model or 'unknown'}': {message}. "
            "Try a smaller quantized 7B/8B model (e.g., qwen2.5-coder:7b or llama3.1:8b Q4_K_M)."
        )

    if status_code == 404 or "not found" in lowered or "pull model" in lowered:
        return OllamaModelNotFoundError(
            f"Ollama model '{model or 'unknown'}' was not found locally: {message}"
        )

    return OllamaError(f"Ollama error ({status_code or 'n/a'}): {message}")


class OllamaClient:
    """Synchronous HTTP client for local Ollama inference and diagnostics."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        connect_timeout: float = 3.0,
        read_timeout: float = 90.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/")
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self._transport = transport

    def _timeout(self, read_override: float | None = None) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect_timeout,
            read=read_override if read_override is not None else self.read_timeout,
            write=10.0,
            pool=5.0,
        )

    def _client(self, read_override: float | None = None) -> httpx.Client:
        return httpx.Client(
            base_url=self.base_url,
            timeout=self._timeout(read_override),
            transport=self._transport,
        )

    def is_running(self) -> tuple[bool, str, str]:
        """Check whether Ollama is reachable. Returns (running, version, error_detail)."""
        try:
            with self._client(read_override=3.0) as client:
                resp = client.get("/api/version")
                if resp.status_code == 200:
                    data = resp.json()
                    return True, str(data.get("version", "unknown")), ""
                # Fallback check on /api/tags if /api/version differs
                tags_resp = client.get("/api/tags")
                if tags_resp.status_code == 200:
                    return True, "unknown", ""
                return False, "", f"Unexpected HTTP status {resp.status_code}"
        except httpx.TimeoutException:
            return False, "", f"Timed out connecting to Ollama at {self.base_url}"
        except httpx.RequestError as exc:
            return False, "", f"Cannot connect to Ollama at {self.base_url}: {exc}"
        except Exception as exc:
            return False, "", f"Ollama check failed: {exc}"

    def list_models(self) -> list[OllamaModelInfo]:
        """Fetch installed local models from `/api/tags`."""
        try:
            with self._client(read_override=8.0) as client:
                resp = client.get("/api/tags")
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(f"Timed out listing Ollama models at {self.base_url}") from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(f"Cannot connect to Ollama at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            raise classify_ollama_error_message(resp.text, status_code=resp.status_code)

        payload = resp.json()
        raw_models = payload.get("models", []) or []
        results: list[OllamaModelInfo] = []
        for item in raw_models:
            details = item.get("details") or {}
            results.append(
                OllamaModelInfo(
                    name=str(item.get("name", "")),
                    size_bytes=int(item.get("size", 0) or 0),
                    parameter_size=str(details.get("parameter_size", "") or ""),
                    quantization_level=str(details.get("quantization_level", "") or ""),
                    family=str(details.get("family", "") or ""),
                    modified_at=str(item.get("modified_at", "") or ""),
                    details=details,
                )
            )
        return results

    def show_model(self, model: str) -> dict:
        """Inspect model metadata via `/api/show`."""
        if not model:
            raise OllamaModelNotFoundError("No model name specified.")
        try:
            with self._client(read_override=10.0) as client:
                resp = client.post("/api/show", json={"name": model})
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(f"Timed out inspecting model '{model}'") from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(f"Cannot connect to Ollama at {self.base_url}: {exc}") from exc

        if resp.status_code >= 400:
            raise classify_ollama_error_message(self._extract_error(resp), resp.status_code, model)
        return resp.json()

    def generate(
        self,
        model: str,
        prompt: str,
        *,
        system: str = "",
        timeout: float | None = None,
        options: dict | None = None,
        think: bool | None = None,
    ) -> str:
        """Run a non-streaming completion via `/api/generate`."""
        if not model:
            raise OllamaModelNotFoundError("No Ollama model selected.")

        body: dict = {
            "model": model,
            "prompt": prompt,
            "stream": False,
        }
        if system:
            body["system"] = system
        if options:
            body["options"] = options
        if think is not None:
            body["think"] = think

        try:
            with self._client(read_override=timeout) as client:
                resp = client.post("/api/generate", json=body)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama request timed out after {timeout or self.read_timeout}s for model '{model}'."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(f"Ollama connection failure: {exc}") from exc

        if resp.status_code >= 400:
            raise classify_ollama_error_message(self._extract_error(resp), resp.status_code, model)

        data = resp.json()
        if "error" in data:
            raise classify_ollama_error_message(str(data["error"]), resp.status_code, model)
        raw_resp = str(data.get("response", "") or "")
        cleaned = strip_think_tags(raw_resp)
        if not cleaned and data.get("thinking"):
            cleaned = str(data.get("thinking", "") or "").strip()
        return cleaned

    def stream_chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        timeout: float | None = None,
        options: dict | None = None,
        think: bool | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ) -> Iterator[str]:
        """Stream assistant response tokens from `/api/chat`."""
        if not model:
            raise OllamaModelNotFoundError("No Ollama model selected.")

        body: dict = {
            "model": model,
            "messages": messages,
            "stream": True,
        }
        if options:
            body["options"] = options
        if think is not None:
            body["think"] = think

        try:
            with self._client(read_override=timeout) as client:
                with client.stream("POST", "/api/chat", json=body) as resp:
                    if resp.status_code >= 400:
                        raw_body = resp.read().decode("utf-8", errors="replace")
                        raise classify_ollama_error_message(
                            self._parse_error_text(raw_body),
                            resp.status_code,
                            model,
                        )
                    for line in resp.iter_lines():
                        if should_cancel and should_cancel():
                            logger.info("Ollama stream cancelled by caller.")
                            break
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if "error" in chunk:
                            raise classify_ollama_error_message(str(chunk["error"]), resp.status_code, model)
                        msg = chunk.get("message") or {}
                        content = msg.get("content", "")
                        if content:
                            yield str(content)
                        if chunk.get("done"):
                            break
        except OllamaError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Ollama stream timed out for model '{model}'."
            ) from exc
        except httpx.RequestError as exc:
            raise OllamaConnectionError(f"Ollama streaming connection failed: {exc}") from exc

    def test_model(self, model: str, timeout: float = 20.0) -> OllamaTestResult:
        """Test connectivity and basic instruction response for a local model."""
        started = time.perf_counter()
        try:
            reply = self.generate(
                model=model,
                prompt="Reply with exactly: MY CODER OK",
                timeout=timeout,
                options={"num_predict": 64, "temperature": 0.0},
                think=False,
            )
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return OllamaTestResult(
                success=True,
                model=model,
                latency_ms=elapsed_ms,
                response_preview=reply.strip()[:200],
            )
        except OllamaError as exc:
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            return OllamaTestResult(
                success=False,
                model=model,
                latency_ms=elapsed_ms,
                error_type=type(exc).__name__,
                error_message=str(exc),
            )

    @staticmethod
    def _extract_error(resp: httpx.Response) -> str:
        try:
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                return str(data["error"])
        except Exception:
            pass
        return resp.text

    @staticmethod
    def _parse_error_text(text: str) -> str:
        try:
            data = json.loads(text)
            if isinstance(data, dict) and "error" in data:
                return str(data["error"])
        except Exception:
            pass
        return text

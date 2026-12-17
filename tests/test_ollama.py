"""Unit tests for OllamaClient error handling, streaming, and ModelDiscoveryService."""

from __future__ import annotations

import json
import httpx
import pytest

from ai.model_discovery import ModelDiscoveryService
from ai.ollama_client import OllamaClient
from core.exceptions import (
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaOutOfMemoryError,
    OllamaTimeoutError,
)


def test_ollama_model_discovery_scoring_and_recommendation() -> None:
    tags_payload = {
        "models": [
            {
                "name": "nomic-embed-text:latest",
                "size": 274_000_000,
                "details": {"parameter_size": "137M", "quantization_level": "F16", "family": "nomic-bert"},
            },
            {
                "name": "llama3:70b",
                "size": 40_000_000_000,
                "details": {"parameter_size": "70B", "quantization_level": "Q4_0", "family": "llama"},
            },
            {
                "name": "qwen2.5-coder:7b",
                "size": 4_700_000_000,
                "details": {"parameter_size": "7.6B", "quantization_level": "Q4_K_M", "family": "qwen2"},
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/version":
            return httpx.Response(200, json={"version": "0.5.1"})
        if request.url.path == "/api/tags":
            return httpx.Response(200, json=tags_payload)
        return httpx.Response(404)

    client = OllamaClient(transport=httpx.MockTransport(handler))
    discovery = ModelDiscoveryService(client, vram_gb=6.0, ram_gb=16.0)
    snapshot = discovery.inspect_environment()

    assert snapshot.is_running is True
    assert snapshot.version == "0.5.1"
    assert snapshot.recommended_model == "qwen2.5-coder:7b"
    embed = next(m for m in snapshot.models if m.name == "nomic-embed-text:latest")
    assert embed.is_embedding_only is True
    large = next(m for m in snapshot.models if m.name == "llama3:70b")
    assert large.vram_fit == "too_large"


def test_ollama_error_classifications() -> None:
    def not_found_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "model 'missing:7b' not found"})

    client_nf = OllamaClient(transport=httpx.MockTransport(not_found_handler))
    with pytest.raises(OllamaModelNotFoundError):
        client_nf.generate("missing:7b", "hello")

    def oom_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "model requires more system memory (18.2 GiB) than is available"})

    client_oom = OllamaClient(transport=httpx.MockTransport(oom_handler))
    with pytest.raises(OllamaOutOfMemoryError):
        client_oom.generate("huge:32b", "hello")

    def conn_err_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused", request=request)

    client_conn = OllamaClient(transport=httpx.MockTransport(conn_err_handler))
    with pytest.raises(OllamaConnectionError):
        client_conn.list_models()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out", request=request)

    client_to = OllamaClient(transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(OllamaTimeoutError):
        client_to.generate("qwen2.5-coder:7b", "hello")


def test_ollama_streaming_chat() -> None:
    lines = [
        json.dumps({"message": {"content": "Hello "}, "done": False}),
        json.dumps({"message": {"content": "World"}, "done": True}),
    ]
    body = ("\n".join(lines) + "\n").encode("utf-8")

    def stream_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body)

    client = OllamaClient(transport=httpx.MockTransport(stream_handler))
    chunks = list(client.stream_chat("qwen2.5-coder:7b", [{"role": "user", "content": "hi"}]))
    assert "".join(chunks) == "Hello World"

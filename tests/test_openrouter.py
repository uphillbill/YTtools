# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2025 William Nichols and YTtools contributors
"""Tests for the OpenRouter provider. HTTP is mocked with httpx."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from yttools.config import load_settings
from yttools.core.llm import LLMError, OpenRouterProvider


def _openrouter(handler, *, api_key: str = "key-123") -> OpenRouterProvider:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenRouterProvider("vendor/model-x", api_key, client=client)


async def test_complete_hits_openrouter_with_headers_and_json_mode() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["title"] = request.headers.get("x-title")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 4},
            },
        )

    provider = _openrouter(handler)
    result = await provider.complete("q", response_format="json")
    assert result == "{}"
    assert captured["url"] == "https://openrouter.ai/api/v1/chat/completions"
    assert captured["auth"] == "Bearer key-123"
    assert captured["title"] == "YTtools"
    assert captured["body"]["model"] == "vendor/model-x"
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert provider.usage.input_tokens == 10
    assert provider.usage.output_tokens == 4


async def test_stream_yields_chunks() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = (
            ": OPENROUTER PROCESSING\n"
            'data: {"choices": [{"delta": {"content": "hello "}}]}\n'
            'data: {"choices": [{"delta": {"content": "world"}}]}\n'
            "data: [DONE]\n"
        )
        return httpx.Response(200, content=body.encode())

    pieces = [piece async for piece in _openrouter(handler).stream("q")]
    assert "".join(pieces) == "hello world"


async def test_embed_unsupported() -> None:
    with pytest.raises(LLMError):
        await OpenRouterProvider("m", "key").embed(["a"])


async def test_health_validates_key_then_lists_models() -> None:
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path.endswith("/key"):
            return httpx.Response(200, json={"data": {"label": "k"}})
        return httpx.Response(200, json={"data": [{"id": "z/model"}, {"id": "a/model"}]})

    health = await _openrouter(handler).health_check()
    assert health.available is True
    assert health.models == ["a/model", "z/model"]
    assert paths == ["/api/v1/key", "/api/v1/models"]


async def test_health_bad_key_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "No auth credentials found"}})

    health = await _openrouter(handler).health_check()
    assert health.available is False
    assert "401" in health.message


def test_env_var_fills_empty_key(tmp_home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "env-key")
    settings = load_settings()
    assert settings.llm.openrouter.api_key == "env-key"
    assert settings.llm.openrouter.default_model == "deepseek/deepseek-v4-flash"

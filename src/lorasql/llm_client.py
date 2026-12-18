"""Minimal client for an OpenAI-compatible /v1/chat/completions endpoint (vLLM exposes one)."""

from __future__ import annotations

import time
from dataclasses import dataclass

import httpx


class LLMError(RuntimeError):
    pass


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


def make_headers(api_key: str | None) -> dict:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _payload(model: str, messages: list[dict], max_tokens: int, temperature: float) -> dict:
    return {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}


def _parse(response: httpx.Response, started: float) -> Completion:
    if response.status_code != 200:
        raise LLMError(f"HTTP {response.status_code}: {response.text[:200]}")
    try:
        data = response.json()
        usage = data.get("usage") or {}
        return Completion(
            text=data["choices"][0]["message"]["content"] or "",
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_s=time.perf_counter() - started,
        )
    except (KeyError, IndexError, ValueError, TypeError) as exc:
        raise LLMError(f"Unexpected response shape: {response.text[:200]}") from exc


async def chat_async(client: httpx.AsyncClient, base_url: str, model: str, messages: list[dict],
                     max_tokens: int = 256, temperature: float = 0.0) -> Completion:
    started = time.perf_counter()
    try:
        response = await client.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=_payload(model, messages, max_tokens, temperature))
    except httpx.HTTPError as exc:
        raise LLMError(f"{type(exc).__name__}: {exc}") from exc
    return _parse(response, started)

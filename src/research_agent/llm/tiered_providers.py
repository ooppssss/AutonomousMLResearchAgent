"""LLM provider implementations (Ollama, OpenAI-compatible, Anthropic, OfflineMock)."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Protocol


@dataclass
class LLMResponse:
    text: str
    tokens_in: int
    tokens_out: int
    latency_s: float
    provider: str
    model: str


class LLMProvider(Protocol):
    name: str
    model: str

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> LLMResponse:
        ...


class OfflineMockProvider:
    """Deterministic offline provider for tests, demos without API keys, and CI."""

    def __init__(self, model: str = "mock-deterministic", name: str = "mock") -> None:
        self.name = name
        self.model = model

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        tokens_in = max(1, len(prompt.split()) + len(system.split()))
        text = json.dumps({"status": "ok", "summary": "offline_deterministic_response"})
        tokens_out = max(1, len(text.split()))
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=max(0.001, time.perf_counter() - t0),
            provider=self.name,
            model=self.model,
        )


class OllamaProvider:
    """Local Ollama HTTP provider."""

    def __init__(self, model: str, base_url: str = "http://localhost:11434") -> None:
        self.name = "ollama"
        self.model = model
        self.base_url = base_url.rstrip("/")

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        payload = {
            "model": self.model,
            "prompt": f"{system}\n\n{prompt}".strip() if system else prompt,
            "stream": False,
            "options": {"num_predict": max_tokens},
        }
        req = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data.get("response", "")
        tokens_in = int(data.get("prompt_eval_count") or max(1, len(prompt.split())))
        tokens_out = int(data.get("eval_count") or max(1, len(text.split())))
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=time.perf_counter() - t0,
            provider=self.name,
            model=self.model,
        )


class OpenAICompatibleProvider:
    """OpenAI-compatible /v1/chat/completions provider (vLLM, llama.cpp, hosted APIs)."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
    ) -> None:
        self.name = "openai_compatible"
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        payload = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        tokens_in = int(usage.get("prompt_tokens") or max(1, len(prompt.split())))
        tokens_out = int(usage.get("completion_tokens") or max(1, len(text.split())))
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=time.perf_counter() - t0,
            provider=self.name,
            model=self.model,
        )


class AnthropicProvider:
    """Anthropic Messages API provider."""

    def __init__(self, model: str, api_key: str | None = None) -> None:
        self.name = "anthropic"
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")

    def complete(self, prompt: str, system: str = "", max_tokens: int = 1024) -> LLMResponse:
        t0 = time.perf_counter()
        if not self.api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        payload: dict = {
            "model": self.model,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": prompt}],
        }
        if system:
            payload["system"] = system
        req = urllib.request.Request(
            "https://api.anthropic.com/v1/messages",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        text = "".join(b.get("text", "") for b in data.get("content", []) if b.get("type") == "text")
        usage = data.get("usage", {})
        tokens_in = int(usage.get("input_tokens") or max(1, len(prompt.split())))
        tokens_out = int(usage.get("output_tokens") or max(1, len(text.split())))
        return LLMResponse(
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_s=time.perf_counter() - t0,
            provider=self.name,
            model=self.model,
        )

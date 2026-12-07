"""Cost-aware tiered model router with audit logging and budget enforcement (ARCHITECTURE 8, FR-9a)."""

from __future__ import annotations

import os
from typing import Any, Literal

from research_agent.config import load_models_config
from research_agent.harness.audit import AuditLogger
from research_agent.llm.tiered_providers import (
    AnthropicProvider,
    LLMProvider,
    LLMResponse,
    OfflineMockProvider,
    OllamaProvider,
    OpenAICompatibleProvider,
)
from research_agent.models import RoutingCall

Tier = Literal["local", "light", "frontier"]


class BudgetExceededError(RuntimeError):
    """Raised when an LLM call would push cumulative cost past budget B."""


class ModelRouter:
    """Routes LLM calls by task_type -> tier, enforces budget, and logs routing_call."""

    def __init__(
        self,
        audit: AuditLogger | None = None,
        budget_usd: float = 10.0,
        routing_enabled: bool = True,
        offline: bool = False,
        models_config: dict[str, Any] | None = None,
    ) -> None:
        self.audit = audit
        self.budget_usd = budget_usd
        self.routing_enabled = routing_enabled
        self.offline = offline or os.environ.get("RESEARCH_AGENT_OFFLINE", "0") == "1"
        self.cfg = models_config if models_config is not None else load_models_config()
        self.cum_cost_usd: float = 0.0
        self.tokens_per_sec: dict[str, float] = {}
        self.providers: dict[str, LLMProvider] = self._build_providers()

    def _build_providers(self) -> dict[str, LLMProvider]:
        tiers_cfg = self.cfg.get("tiers", {})
        out: dict[str, LLMProvider] = {}
        for tier in ("local", "light", "frontier"):
            tcfg = tiers_cfg.get(tier, {})
            pname = tcfg.get("provider", "mock")
            model = tcfg.get("model", f"mock-{tier}")
            if self.offline:
                out[tier] = OfflineMockProvider(model=model, name=f"mock:{pname}")
            elif pname == "ollama":
                out[tier] = OllamaProvider(model=model, base_url=tcfg.get("base_url", "http://localhost:11434"))
            elif pname == "openai_compatible":
                out[tier] = OpenAICompatibleProvider(
                    model=model, base_url=tcfg.get("base_url", "https://api.openai.com/v1")
                )
            elif pname == "anthropic":
                if os.environ.get("ANTHROPIC_API_KEY"):
                    out[tier] = AnthropicProvider(model=model)
                else:
                    out[tier] = OfflineMockProvider(model=model, name="mock:anthropic")
            else:
                out[tier] = OfflineMockProvider(model=model, name=f"mock:{pname}")
        return out

    def benchmark_tiers(self) -> dict[str, float]:
        """Measure tokens/s per configured tier."""
        tps: dict[str, float] = {}
        for tier, prov in self.providers.items():
            try:
                resp = prov.complete("Say ok.", max_tokens=8)
                tps[tier] = round(resp.tokens_out / max(resp.latency_s, 1e-4), 2)
            except Exception:
                tps[tier] = 0.0
        self.tokens_per_sec = tps
        return tps

    def _estimate_cost(self, tier: Tier, tokens_in: int, tokens_out: int) -> float:
        prices = self.cfg.get("prices_usd_per_mtok", {}).get(tier, {"in": 0.0, "out": 0.0})
        return (tokens_in * float(prices.get("in", 0.0)) + tokens_out * float(prices.get("out", 0.0))) / 1_000_000.0

    def add_compute_cost(self, cpu_seconds: float) -> float:
        rate = float(self.cfg.get("compute_usd_per_cpu_second", 0.00002))
        usd = cpu_seconds * rate
        self.cum_cost_usd += usd
        return usd

    def select_tier(self, task_type: str) -> tuple[Tier, str | None]:
        """Resolve tier for task_type, applying fallback if local is too slow."""
        if not self.routing_enabled:
            return "frontier", None
        routing_map = self.cfg.get("routing", {})
        tier: Tier = routing_map.get(task_type, "light")
        fallback_from: str | None = None
        if tier == "local":
            min_tps = float(self.cfg.get("tiers", {}).get("local", {}).get("min_tokens_per_sec", 10))
            if self.tokens_per_sec.get("local", min_tps) < min_tps:
                fallback_from = "local"
                tier = self.cfg.get("fallback", {}).get("local", "light")
        return tier, fallback_from

    def call(
        self,
        task_type: str,
        prompt: str,
        system: str = "",
        stage: int = 1,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        """Route an LLM call, enforce budget B, and append routing_call audit record."""
        if self.cum_cost_usd >= self.budget_usd:
            raise BudgetExceededError(
                f"Cumulative cost ${self.cum_cost_usd:.4f} has reached budget ${self.budget_usd:.4f}"
            )
        tier, fallback_from = self.select_tier(task_type)
        prov = self.providers[tier]
        try:
            resp = prov.complete(prompt, system=system, max_tokens=max_tokens)
        except Exception:
            fb_tier = self.cfg.get("fallback", {}).get(tier)
            if fb_tier and fb_tier in self.providers:
                fallback_from = tier
                tier = fb_tier
                resp = self.providers[tier].complete(prompt, system=system, max_tokens=max_tokens)
            else:
                fallback_from = tier
                resp = OfflineMockProvider(model=prov.model, name=f"fallback_mock:{prov.name}").complete(
                    prompt, system=system, max_tokens=max_tokens
                )

        usd = self._estimate_cost(tier, resp.tokens_in, resp.tokens_out)
        if self.cum_cost_usd + usd > self.budget_usd:
            raise BudgetExceededError(
                f"Call cost ${usd:.4f} would exceed budget ${self.budget_usd:.4f}"
            )
        self.cum_cost_usd += usd

        rc = RoutingCall(
            task_type=task_type,
            tier=tier,
            provider=resp.provider,
            model=resp.model,
            tokens_in=resp.tokens_in,
            tokens_out=resp.tokens_out,
            usd=round(usd, 6),
            latency_s=round(resp.latency_s, 4),
            fallback_from=fallback_from,
        )
        if self.audit is not None:
            self.audit.append(
                stage=stage,
                actor="harness",
                rec_type="routing_call",
                payload=rc.model_dump(mode="json"),
            )
        return resp

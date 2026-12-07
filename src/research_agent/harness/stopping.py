"""Formal stopping rule (HARNESS_SPEC 7, FR-9b)."""

from __future__ import annotations

from dataclasses import dataclass

from research_agent.models import StopDecision


@dataclass
class StoppingState:
    delta: float
    budget_usd: float
    alpha: float = 0.5
    k: int = 2
    T_max: int = 10
    epsilon: float | None = None
    lam: float | None = None
    best_verified_metric: float = 0.0
    g_hat: float | None = None
    c_hat: float | None = None
    cum_cost: float = 0.0
    consecutive_low_gain: int = 0

    def __post_init__(self) -> None:
        if self.epsilon is None:
            self.epsilon = self.delta / 2.0
        if self.lam is None:
            self.lam = self.delta / (0.1 * max(self.budget_usd, 1e-9))
        if self.g_hat is None:
            self.g_hat = self.delta
        if self.c_hat is None:
            self.c_hat = self.budget_usd / max(1, self.T_max)

    def step(
        self,
        round_num: int,
        round_cost_usd: float,
        verified: bool,
        candidate_metric: float | None,
        gate_passed: bool,
        baseline_metric: float,
        target_metric_value: float | None = None,
        post_hoc: bool = False,
        human_abort: bool = False,
    ) -> StopDecision:
        """Evaluate stopping conditions at the end of a round in HARNESS_SPEC 7 order."""
        if human_abort:
            return StopDecision(
                round=round_num,
                stop=True,
                reason="human_abort",
                g_hat=float(self.g_hat or 0.0),
                c_hat=float(self.c_hat or 0.0),
                cum_cost=round(self.cum_cost + round_cost_usd, 6),
            )

        if verified and gate_passed and not post_hoc and candidate_metric is not None:
            g_t = max(0.0, candidate_metric - self.best_verified_metric)
            if candidate_metric > self.best_verified_metric:
                self.best_verified_metric = candidate_metric
        else:
            g_t = 0.0

        self.g_hat = self.alpha * g_t + (1.0 - self.alpha) * float(self.g_hat)
        self.c_hat = self.alpha * round_cost_usd + (1.0 - self.alpha) * float(self.c_hat)
        self.cum_cost += round_cost_usd

        if self.g_hat < float(self.epsilon):
            self.consecutive_low_gain += 1
        else:
            self.consecutive_low_gain = 0

        # Acceptance criteria on dev: gate PASS, all checks PASS, improvement >= delta, target met if given
        improvement_ok = (
            verified
            and gate_passed
            and not post_hoc
            and candidate_metric is not None
            and (candidate_metric - baseline_metric) >= self.delta
        )
        target_ok = (
            target_metric_value is None
            or (candidate_metric is not None and candidate_metric >= target_metric_value)
        )

        reason = None
        stop = False
        if improvement_ok and target_ok:
            stop, reason = True, "success"
        elif (self.cum_cost + self.c_hat) > self.budget_usd:
            stop, reason = True, "budget"
        elif self.consecutive_low_gain >= self.k:
            stop, reason = True, "diminishing_returns"
        elif round_num >= self.k and self.c_hat > 0 and (self.g_hat / self.c_hat) < float(self.lam):
            stop, reason = True, "inefficiency"
        elif round_num >= self.T_max:
            stop, reason = True, "round_limit"

        return StopDecision(
            round=round_num,
            stop=stop,
            reason=reason,
            g_hat=round(float(self.g_hat), 6),
            c_hat=round(float(self.c_hat), 6),
            cum_cost=round(float(self.cum_cost), 6),
        )

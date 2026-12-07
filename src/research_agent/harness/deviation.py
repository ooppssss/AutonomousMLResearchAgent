"""Deviation classification and post-hoc tagging (HARNESS_SPEC 4)."""

from __future__ import annotations

import uuid
from typing import Callable

from research_agent.harness.audit import AuditLogger
from research_agent.models import DeviationDecision, DeviationRequest

CLASS_A_KINDS = frozenset({"hyperparameter_range"})
CLASS_B_KINDS = frozenset({
    "drop_flagged_feature",
    "add_secondary_metric",
    "preprocessing_change",
    "add_check",
})
CLASS_C_POST_HOC_KINDS = frozenset({
    "primary_metric",
    "delta",
    "split_or_seed",
    "stopping_params",
    "permitted_models",
    "acceptance_criteria",
})
CLASS_C_BUDGET_KINDS = frozenset({"increase_budget"})
FORBIDDEN_KINDS = frozenset({"remove_or_weaken_check"})


def classify_deviation(kind: str) -> tuple[str, bool]:
    """Return (cls, post_hoc_if_approved)."""
    if kind in CLASS_A_KINDS:
        return "A", False
    if kind in CLASS_B_KINDS:
        return "B", False
    if kind in CLASS_C_POST_HOC_KINDS:
        return "C", True
    if kind in CLASS_C_BUDGET_KINDS:
        return "C", False
    if kind in FORBIDDEN_KINDS:
        return "forbidden", False
    raise ValueError(f"Unknown deviation kind: {kind}")


def request_deviation(
    req: DeviationRequest,
    mode: str,
    audit: AuditLogger | None = None,
    stage: int = 5,
    actor: str = "agent:implementer",
    human_approver: Callable[[DeviationRequest], bool] | None = None,
) -> DeviationDecision:
    """Classify and decide a deviation request per HARNESS_SPEC 4."""
    req_id = f"dev-{uuid.uuid4().hex[:8]}"
    cls, post_hoc_flag = classify_deviation(req.kind)

    if cls == "forbidden":
        dec = DeviationDecision(request_id=req_id, cls="forbidden", decision="denied", post_hoc=False)
    elif cls in ("A", "B"):
        dec = DeviationDecision(request_id=req_id, cls=cls, decision="approved", post_hoc=False)
    else:  # Class C
        if mode == "autonomous":
            dec = DeviationDecision(request_id=req_id, cls="C", decision="denied", post_hoc=False)
        elif human_approver is not None:
            approved = bool(human_approver(req))
            dec = DeviationDecision(
                request_id=req_id,
                cls="C",
                decision="approved" if approved else "denied",
                post_hoc=post_hoc_flag if approved else False,
            )
        else:
            dec = DeviationDecision(request_id=req_id, cls="C", decision="needs_human", post_hoc=False)

    if audit is not None:
        audit.append(
            stage=stage,
            actor=actor,
            rec_type="deviation",
            payload={
                "request": req.model_dump(mode="json"),
                "decision": dec.model_dump(mode="json"),
            },
        )
    return dec

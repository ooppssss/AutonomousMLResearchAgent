"""Deterministic final decision policy and test-set evaluation (HARNESS_SPEC 8, FR-13)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from research_agent.harness.audit import AuditLogger
from research_agent.harness.splits import SplitManager
from research_agent.library.metrics import compute_metric
from research_agent.models import FinalRecommendation, Metric

MODEL_COMPLEXITY_ORDER = {
    "logreg": 1,
    "random_forest": 2,
    "lightgbm": 3,
    "xgboost": 4,
    "mlp": 5,
}


@dataclass
class CandidateRecord:
    round: int
    model_id: str
    dev_metric: float
    cost_usd: float
    model_path: str
    features_used: list[str]
    verified: bool
    post_hoc: bool = False


def select_best_candidate(
    candidates: list[CandidateRecord],
    delta: float,
) -> CandidateRecord | None:
    """Rank verified non-post-hoc candidates per HARNESS_SPEC 8."""
    verified = [c for c in candidates if c.verified and not c.post_hoc]
    if not verified:
        return None
    top_metric = max(c.dev_metric for c in verified)
    within_delta = [c for c in verified if (top_metric - c.dev_metric) <= delta]
    within_delta.sort(
        key=lambda c: (
            round(c.cost_usd, 6),
            MODEL_COMPLEXITY_ORDER.get(c.model_id, 99),
            -c.dev_metric,
        )
    )
    return within_delta[0]


def make_final_decision(
    run_dir: str | Path,
    candidates: list[CandidateRecord],
    non_results: list[int],
    stop_reason: str | None,
    splits: SplitManager,
    target_column: str,
    metric: Metric,
    delta: float,
    target_metric_value: float | None,
    audit: AuditLogger,
    aborted: bool = False,
) -> FinalRecommendation:
    """Evaluate top verified candidate on private test set once and write status.json."""
    run_path = Path(run_dir)

    if aborted:
        rec = FinalRecommendation(
            status="ABORTED",
            stop_reason=stop_reason or "human_abort",
            model_path=None,
            dev_metric=None,
            test_metric=None,
            non_results=non_results,
            final_chain_hash=audit.last_hash,
        )
        audit.append(stage=8, actor="harness", rec_type="final_recommendation", payload=rec.model_dump(mode="json"))
        rec = rec.model_copy(update={"final_chain_hash": audit.last_hash})
        (run_path / "status.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        return rec

    best = select_best_candidate(candidates, delta=delta)
    if best is None:
        rec = FinalRecommendation(
            status="NO_VERIFIED_CANDIDATE",
            stop_reason=stop_reason,
            model_path=None,
            dev_metric=None,
            test_metric=None,
            non_results=non_results,
            final_chain_hash=audit.last_hash,
        )
        audit.append(stage=8, actor="harness", rec_type="final_recommendation", payload=rec.model_dump(mode="json"))
        rec = rec.model_copy(update={"final_chain_hash": audit.last_hash})
        (run_path / "status.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
        return rec

    # Single-use test set evaluation (Invariant I2)
    test_df = splits.load_test_once()
    X_test = test_df[best.features_used]
    y_test = test_df[target_column].to_numpy()
    model = joblib.load(best.model_path)
    y_prob = model.predict_proba(X_test)
    classes = getattr(model, "classes_", None)
    test_metric = compute_metric(metric, y_test, y_prob, classes=classes)

    target_ok = target_metric_value is None or test_metric >= target_metric_value
    status = "SUCCESS" if (stop_reason == "success" and target_ok) else "CRITERIA_NOT_MET"

    rec = FinalRecommendation(
        status=status,
        stop_reason=stop_reason,
        model_path=best.model_path,
        dev_metric=round(best.dev_metric, 6),
        test_metric=round(test_metric, 6),
        non_results=non_results,
        final_chain_hash=audit.last_hash,
    )
    audit.append(stage=8, actor="harness", rec_type="final_recommendation", payload=rec.model_dump(mode="json"))
    rec = rec.model_copy(update={"final_chain_hash": audit.last_hash})
    (run_path / "status.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    return rec

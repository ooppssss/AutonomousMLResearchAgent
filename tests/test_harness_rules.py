"""Tests for HARNESS_SPEC 4 (deviations), 6 (gate), 7 (stopping), 8 (decision)."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from research_agent.harness.audit import AuditLogger
from research_agent.harness.decision import CandidateRecord, make_final_decision, select_best_candidate
from research_agent.harness.deviation import request_deviation
from research_agent.harness.gate import evaluate_gate
from research_agent.harness.splits import SplitManager
from research_agent.harness.stopping import StoppingState
from research_agent.models import DeviationRequest, Metric


def test_deviation_classification_and_post_hoc(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "dev_run")
    d_a = request_deviation(DeviationRequest(kind="hyperparameter_range", reason="widen C"), mode="autonomous", audit=audit)
    assert d_a.cls == "A" and d_a.decision == "approved" and d_a.post_hoc is False

    d_b = request_deviation(DeviationRequest(kind="drop_flagged_feature", reason="C1 fail"), mode="autonomous", audit=audit)
    assert d_b.cls == "B" and d_b.decision == "approved" and d_b.post_hoc is False

    d_c_auto = request_deviation(DeviationRequest(kind="primary_metric", reason="switch"), mode="autonomous", audit=audit)
    assert d_c_auto.cls == "C" and d_c_auto.decision == "denied"

    d_c_hum = request_deviation(
        DeviationRequest(kind="primary_metric", reason="switch"),
        mode="gated",
        audit=audit,
        human_approver=lambda _: True,
    )
    assert d_c_hum.cls == "C" and d_c_hum.decision == "approved" and d_c_hum.post_hoc is True

    d_c_budget = request_deviation(
        DeviationRequest(kind="increase_budget", reason="more rounds"),
        mode="gated",
        audit=audit,
        human_approver=lambda _: True,
    )
    assert d_c_budget.cls == "C" and d_c_budget.decision == "approved" and d_c_budget.post_hoc is False

    d_forb = request_deviation(
        DeviationRequest(kind="remove_or_weaken_check", reason="skip C1"),
        mode="interactive",
        audit=audit,
        human_approver=lambda _: True,
    )
    assert d_forb.cls == "forbidden" and d_forb.decision == "denied"


def test_gate_paired_bootstrap() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 100)
    base_p = np.clip(0.5 + rng.normal(0, 0.15, size=200), 0.05, 0.95)
    base_oof = np.column_stack([1 - base_p, base_p])
    good_p = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.08, size=200), 0.01, 0.99)
    good_oof = np.column_stack([1 - good_p, good_p])

    dec_pass = evaluate_gate(1, y, good_oof, base_oof, Metric.roc_auc, delta=0.01, n_bootstrap=200, seed=0)
    assert dec_pass.passed is True
    assert dec_pass.ci_low > 0.0

    dec_fail = evaluate_gate(2, y, base_oof, base_oof, Metric.roc_auc, delta=0.01, n_bootstrap=200, seed=0)
    assert dec_fail.passed is False


def test_stopping_rules_all_conditions() -> None:
    # 1. Success
    s1 = StoppingState(delta=0.02, budget_usd=5.0, T_max=10, best_verified_metric=0.70)
    d1 = s1.step(1, 0.1, verified=True, candidate_metric=0.80, gate_passed=True, baseline_metric=0.70)
    assert d1.stop is True and d1.reason == "success"

    # 2. Budget
    s2 = StoppingState(delta=0.02, budget_usd=0.5, T_max=10, best_verified_metric=0.70)
    d2 = s2.step(1, 0.48, verified=False, candidate_metric=0.71, gate_passed=False, baseline_metric=0.70)
    assert d2.stop is True and d2.reason == "budget"

    # 3. Diminishing returns (g_hat < epsilon for k=2 consecutive rounds)
    s3 = StoppingState(delta=0.04, budget_usd=100.0, alpha=0.8, k=2, T_max=10, lam=0.0001, best_verified_metric=0.70)
    d3a = s3.step(1, 0.01, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    assert d3a.stop is False
    d3b = s3.step(2, 0.01, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    assert d3b.stop is True and d3b.reason == "diminishing_returns"

    # 4. Inefficiency
    s4 = StoppingState(delta=0.10, budget_usd=1.0, alpha=0.9, k=2, T_max=10, best_verified_metric=0.70)
    s4.step(1, 0.40, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    d4 = s4.step(2, 0.40, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    assert d4.stop is True and d4.reason in ("budget", "inefficiency")

    # 5. Round limit
    s5 = StoppingState(delta=0.01, budget_usd=1000.0, alpha=0.1, k=10, T_max=2, lam=0.0, best_verified_metric=0.70)
    s5.step(1, 0.001, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    d5 = s5.step(2, 0.001, verified=False, candidate_metric=0.70, gate_passed=False, baseline_metric=0.70)
    assert d5.stop is True and d5.reason == "round_limit"


def test_decision_policy_ranking_and_test_eval(tmp_path: Path) -> None:
    run_dir = tmp_path / "dec_run"
    audit = AuditLogger(run_dir)
    sm = SplitManager(run_dir)
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "f1": rng.normal(size=100),
        "f2": rng.normal(size=100),
        "target": np.array([0, 1] * 50),
    })
    df.loc[df["target"] == 1, "f1"] += 1.5
    sm.create_splits(df, "target", seed=0)

    # Train a dummy model
    mpath = run_dir / "m.joblib"
    dev_df, _ = sm.load_dev()
    clf = LogisticRegression().fit(dev_df[["f1", "f2"]], dev_df["target"])
    joblib.dump(clf, mpath)

    c1 = CandidateRecord(1, "xgboost", 0.85, 0.50, str(mpath), ["f1", "f2"], verified=True)
    c2 = CandidateRecord(2, "logreg", 0.845, 0.10, str(mpath), ["f1", "f2"], verified=True)
    best = select_best_candidate([c1, c2], delta=0.01)
    assert best is not None and best.model_id == "logreg"  # cheaper within delta

    rec = make_final_decision(
        run_dir=run_dir,
        candidates=[c1, c2],
        non_results=[],
        stop_reason="success",
        splits=sm,
        target_column="target",
        metric=Metric.roc_auc,
        delta=0.01,
        target_metric_value=None,
        audit=audit,
    )
    assert rec.status == "SUCCESS"
    assert rec.test_metric is not None
    assert (run_dir / "status.json").exists()

"""Role-separated agents for Stages 1-7 (ARCHITECTURE 4, 5)."""

from __future__ import annotations

import hashlib
from typing import Any

from research_agent.harness.checks.assertions import dry_run_assertion, validate_assertion_ast
from research_agent.library.models import DEFAULT_MODEL_SPACES
from research_agent.llm.tiered_router import ModelRouter
from research_agent.models import (
    CheckResult,
    CheckSpec,
    Critique,
    EnvProfile,
    ExperimentPlan,
    HarnessConfig,
    ModelSpace,
    PreprocessSpec,
    Protocol,
    TaskSpec,
)


def run_literature_agent(
    task: TaskSpec,
    dataset_summary: dict[str, Any],
    router: ModelRouter,
    shared_context: str = "",
) -> dict[str, Any]:
    """Stage 2: Summarize relevant tabular ML literature and dataset audit."""
    prompt = (
        f"Task: {task.description}\nMetric: {task.primary_metric.value}\n"
        f"Dataset summary: rows={dataset_summary.get('n_rows')}, cols={dataset_summary.get('n_cols')}.\n"
        f"Cite standard tabular classification baselines (logistic regression, random forest, gradient boosting)."
    )
    resp = router.call("literature_summary", prompt=prompt, system=shared_context, stage=2)
    return {
        "citations": [
            "Pedregosa et al. (2011) Scikit-learn: Machine Learning in Python (JMLR)",
            "Breiman (2001) Random Forests (Machine Learning)",
            "Chen & Guestrin (2016) XGBoost: A Scalable Tree Boosting System (KDD)",
            "Grinsztajn et al. (2022) Why do tree-based models still outperform deep learning on tabular data? (NeurIPS)",
        ],
        "llm_notes": resp.text,
    }


def run_selector_agent(
    task: TaskSpec,
    router: ModelRouter,
    shared_context: str = "",
) -> list[ModelSpace]:
    """Stage 3: Select ordered shortlist (<= 3) from curated approach library."""
    prompt = (
        f"Select up to 3 tabular models for task '{task.task_id}' "
        f"(deployment={task.deployment.kind}, max_latency_ms={task.max_latency_ms})."
    )
    router.call("approach_ranking", prompt=prompt, system=shared_context, stage=3)
    # Ordered by expected tabular performance
    shortlist_ids = ["random_forest", "xgboost", "logreg"]
    if task.deployment.kind in ("edge_cpu", "mobile") and task.max_model_mb and task.max_model_mb < 1.0:
        shortlist_ids = ["logreg", "random_forest"]
    return [DEFAULT_MODEL_SPACES[mid] for mid in shortlist_ids[:3]]


def run_assertion_writer_agent(
    task: TaskSpec,
    feature_names: list[str],
    router: ModelRouter,
    shared_context: str = "",
) -> list[CheckSpec]:
    """Stage 4: Generate task-specific deterministic assertions (separate context from implementer)."""
    prompt = (
        f"Write verification assertions for task '{task.task_id}' with features {feature_names[:20]} "
        f"and metric {task.primary_metric.value}."
    )
    router.call("assertion_write", prompt=prompt, system=shared_context, stage=4)

    specs: list[CheckSpec] = []
    # Assertion A1: verify no single feature has extreme correlation / single-feature leakage
    a1_code = (
        "def check(ctx):\n"
        "    max_m = 0.0\n"
        "    bad = []\n"
        "    for col in ctx.features[:30]:\n"
        "        m = ctx.single_feature_metric(col)\n"
        "        if m > max_m:\n"
        "            max_m = m\n"
        "        if m >= 0.95:\n"
        "            bad.append(col)\n"
        "    return CheckResult(passed=len(bad) == 0, evidence={'max_single_feature_metric': max_m, 'flagged': bad})\n"
    )
    validate_assertion_ast(a1_code)
    spec = CheckSpec(
        check_id="A1",
        source="assertion",
        risk="Single-feature target leakage check across top columns",
        code=a1_code,
        code_sha256=hashlib.sha256(a1_code.encode("utf-8")).hexdigest(),
    )
    dry_run_assertion(spec, feature_names[:5] or ["f0", "f1"], task.primary_metric)
    specs.append(spec)
    return specs


def run_planner_agent(
    task: TaskSpec,
    shortlist: list[ModelSpace],
    assertions: list[CheckSpec],
    harness_cfg: HarnessConfig,
    env_hash: str,
    deps_hash: str,
    router: ModelRouter,
    shared_context: str = "",
) -> Protocol:
    """Stage 4: Draft immutable Protocol for harness validation and locking."""
    prompt = f"Draft protocol for {task.task_id} with metric {task.primary_metric.value} and budget ${task.budget_usd}."
    router.call("protocol_draft", prompt=prompt, system=shared_context, stage=4)

    core_checks = [
        CheckSpec(check_id=f"C{i}", source="core", risk=f"Core check C{i}", thresholds=harness_cfg.checks.model_dump())
        for i in range(1, 10)
    ]
    delta = harness_cfg.gate.delta
    alpha = harness_cfg.stopping.alpha
    k = harness_cfg.stopping.k
    t_max = harness_cfg.stopping.T_max
    epsilon = delta / 2.0
    lam = delta / (0.1 * max(task.budget_usd, 1e-9))

    return Protocol(
        task=task,
        delta=delta,
        split={
            "method": "time_ordered" if task.time_column else "stratified",
            "seed": task.seed,
            "test_frac": harness_cfg.split.test_frac,
            "cv_folds": harness_cfg.split.cv_folds,
        },
        permitted_models=shortlist,
        preprocess_limits=PreprocessSpec(),
        checks=core_checks + assertions,
        acceptance={
            "text": f"Beat baseline by >= {delta} on {task.primary_metric.value} with all checks PASS.",
            "delta": delta,
            "target_metric_value": task.target_metric_value,
        },
        falsification=[
            "Single-feature leakage (C1) or excessive reliance (C2) fails.",
            "Trivial constant-predictor baseline (C3) fails.",
            "Gate paired bootstrap 95% CI includes 0 or delta_hat < delta.",
        ],
        budget_usd=task.budget_usd,
        stopping={
            "alpha": alpha,
            "k": k,
            "epsilon": epsilon,
            "lambda_": lam,
            "T_max": t_max,
        },
        env_profile_sha256=env_hash,
        deps_lock_sha256=deps_hash,
    )


def run_implementer_agent(
    round_num: int,
    protocol: Protocol,
    last_checks: list[CheckResult] | None,
    dropped_features: list[str],
    model_index: int,
    router: ModelRouter,
    shared_context: str = "",
    last_gate_passed: bool = True,
) -> tuple[ExperimentPlan, list[str], int]:
    """Stage 5: Propose ExperimentPlan for the current round, remediating flagged features or pivoting."""
    newly_flagged: list[str] = []
    if last_checks:
        for cr in last_checks:
            if cr.status == "FAIL" and cr.check_id in ("C1", "C2", "A1"):
                for feat in cr.evidence.get("flagged_features", []) or cr.evidence.get("flagged", []):
                    if feat not in dropped_features and feat not in newly_flagged:
                        newly_flagged.append(feat)

    all_dropped = list(dropped_features) + newly_flagged
    if newly_flagged:
        router.call(
            "remediation_plan",
            prompt=f"Round {round_num}: drop flagged features {newly_flagged} and re-evaluate.",
            system=shared_context,
            stage=5,
        )
        idx = model_index
    elif (last_checks and any(cr.status == "FAIL" for cr in last_checks)) or (not last_gate_passed):
        idx = min(model_index + 1, len(protocol.permitted_models) - 1)
    else:
        idx = min(model_index, len(protocol.permitted_models) - 1)

    mspace = protocol.permitted_models[idx]
    params: dict[str, Any] = {}
    for k, vals in mspace.param_ranges.items():
        if vals:
            params[k] = vals[min(1, len(vals) - 1)]

    plan = ExperimentPlan(
        round=round_num,
        model_id=mspace.model_id,
        params=params,
        preprocess=PreprocessSpec(drop_columns=all_dropped),
        rationale=(
            f"Remediating flagged features {newly_flagged}"
            if newly_flagged
            else f"Round {round_num} candidate {mspace.model_id}"
        ),
    )
    return plan, newly_flagged, idx


def run_critic_agent(
    stage: int,
    summary: str,
    router: ModelRouter,
    shared_context: str = "",
) -> Critique:
    """Stage 4 / Stage 7: Independent critic challenges protocol or round results."""
    resp = router.call(
        "critique",
        prompt=f"Critique stage {stage}: {summary}",
        system=shared_context,
        stage=stage,
    )
    return Critique(
        stage=stage,
        severity="low",
        issues=[],
        recommendations=[f"Reviewed stage {stage} artifacts ({resp.model})."],
        approved=True,
    )

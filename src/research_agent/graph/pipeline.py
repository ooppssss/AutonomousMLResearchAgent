"""9-stage R&D harness workflow (ARCHITECTURE 5, PRD 4)."""

from __future__ import annotations

import json
import shutil
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from research_agent.agents.roles import (
    run_assertion_writer_agent,
    run_critic_agent,
    run_implementer_agent,
    run_literature_agent,
    run_planner_agent,
    run_selector_agent,
)
from research_agent.data.env_profile import deps_lock_hash, detect_env_profile, env_profile_hash
from research_agent.data.intake import dataset_health_audit
from research_agent.data.openml import fetch_openml_dataset
from research_agent.harness.audit import AuditLogger, sha256_file
from research_agent.harness.checks.assertions import CheckContext, execute_assertion
from research_agent.harness.checks.core import run_core_checks
from research_agent.harness.decision import CandidateRecord, make_final_decision
from research_agent.harness.deviation import request_deviation
from research_agent.harness.gate import BaselineBundle, compute_baselines, evaluate_gate
from research_agent.harness.prereg import PreregistrationRegistry
from research_agent.harness.sandbox import SandboxRunner
from research_agent.harness.splits import SplitBundle, SplitManager
from research_agent.harness.stopping import StoppingState
from research_agent.library.metrics import compute_metric
from research_agent.library.models import build_model_pipeline, measure_latency_and_size
from research_agent.llm.tiered_router import ModelRouter
from research_agent.models import (
    CheckResult,
    DeviationRequest,
    EnvProfile,
    ExperimentPlan,
    ExperimentResult,
    FinalRecommendation,
    GateDecision,
    HarnessConfig,
    PreprocessSpec,
    Protocol,
    RunResult,
    StopDecision,
    TaskSpec,
)


@dataclass
class PipelineState:
    task: TaskSpec
    config: HarnessConfig
    run_dir: Path
    audit: AuditLogger
    router: ModelRouter
    sandbox: SandboxRunner
    splits: SplitManager
    prereg: PreregistrationRegistry
    env_profile: EnvProfile | None = None
    env_hash: str = ""
    deps_hash: str = ""
    raw_df: pd.DataFrame | None = None
    dataset_audit: dict[str, Any] = field(default_factory=dict)
    literature: dict[str, Any] = field(default_factory=dict)
    shortlist: list[Any] = field(default_factory=list)
    protocol: Protocol | None = None
    split_bundle: SplitBundle | None = None
    baselines: BaselineBundle | None = None
    dev_df: pd.DataFrame | None = None
    cv_splits: list[tuple[list[int], list[int]]] = field(default_factory=list)
    stopping: StoppingState | None = None
    round_num: int = 0
    model_index: int = 0
    dropped_features: list[str] = field(default_factory=list)
    last_checks: list[CheckResult] | None = None
    last_gate: GateDecision | None = None
    last_plan: ExperimentPlan | None = None
    last_exp: ExperimentResult | None = None
    last_stop: StopDecision | None = None
    candidates: list[CandidateRecord] = field(default_factory=list)
    non_results: list[int] = field(default_factory=list)
    round_history: list[dict[str, Any]] = field(default_factory=list)
    post_hoc: bool = False
    aborted: bool = False
    final: FinalRecommendation | None = None


def _human_gate(
    stage: int,
    prompt_msg: str,
    state: PipelineState,
    human_callback: Callable[[int, str], bool] | None = None,
) -> bool:
    """Enforce autonomous/gated/interactive human oversight and log intervention."""
    mode = state.task.mode
    if mode == "autonomous":
        state.audit.append(
            stage=stage,
            actor="human",
            rec_type="intervention",
            payload={"mode": mode, "action": "auto_approved", "prompt": prompt_msg},
        )
        return True
    if human_callback is not None:
        approved = bool(human_callback(stage, prompt_msg))
    else:
        approved = True
    state.audit.append(
        stage=stage,
        actor="human",
        rec_type="intervention",
        payload={"mode": mode, "action": "approved" if approved else "rejected", "prompt": prompt_msg},
    )
    return approved


def node_intake(state: PipelineState) -> PipelineState:
    tps = state.router.benchmark_tiers()
    prof = detect_env_profile(llm_tokens_per_sec=tps)
    state.env_profile = prof
    state.env_hash = env_profile_hash(prof)
    state.deps_hash = deps_lock_hash()
    (state.run_dir / "env_profile.json").write_text(prof.model_dump_json(indent=2), encoding="utf-8")

    state.audit.append(
        stage=1,
        actor="harness",
        rec_type="env_profile",
        payload={
            "env_profile_sha256": state.env_hash,
            "sandbox_mode": state.sandbox.mode,
            "docker_ok": prof.docker_ok,
        },
    )
    state.audit.append(
        stage=1,
        actor="agent:intake",
        rec_type="intake",
        payload=state.task.model_dump(mode="json"),
    )
    return state


def node_discovery(state: PipelineState) -> PipelineState:
    if state.task.data_source == "client_csv":
        if not state.task.csv_path:
            raise ValueError("data_source='client_csv' requires csv_path")
        df = pd.read_csv(state.task.csv_path)
        source_meta = {"source": "client_csv", "csv_path": state.task.csv_path}
    else:
        if state.task.openml_id is None:
            raise ValueError("data_source='openml_discover' requires openml_id")
        df, target_col, source_meta = fetch_openml_dataset(
            state.task.openml_id, allowed_licenses=state.task.allowed_licenses
        )
        if not state.task.target_column:
            state.task.target_column = target_col

    state.raw_df = df
    health = dataset_health_audit(df, state.task.target_column)
    health["source"] = source_meta
    state.dataset_audit = health
    state.audit.append(stage=2, actor="agent:literature", rec_type="dataset_audit", payload=health)

    shared = f"single_agent_context:{state.task.task_id}" if state.config.flags.single_agent else ""
    state.literature = run_literature_agent(state.task, health, state.router, shared_context=shared)
    return state


def node_selection(state: PipelineState) -> PipelineState:
    shared = f"single_agent_context:{state.task.task_id}" if state.config.flags.single_agent else ""
    state.shortlist = run_selector_agent(state.task, state.router, shared_context=shared)
    return state


def node_preregistration(
    state: PipelineState,
    human_callback: Callable[[int, str], bool] | None = None,
) -> PipelineState:
    assert state.raw_df is not None
    feature_names = [c for c in state.raw_df.columns if c != state.task.target_column]
    shared = f"single_agent_context:{state.task.task_id}" if state.config.flags.single_agent else ""

    assertions = (
        run_assertion_writer_agent(state.task, feature_names, state.router, shared_context=shared)
        if state.config.flags.verification
        else []
    )
    proto = run_planner_agent(
        task=state.task,
        shortlist=state.shortlist,
        assertions=assertions,
        harness_cfg=state.config,
        env_hash=state.env_hash,
        deps_hash=state.deps_hash,
        router=state.router,
        shared_context=shared,
    )
    state.protocol = proto
    state.audit.append(
        stage=4,
        actor="agent:planner",
        rec_type="protocol_draft",
        payload={"delta": proto.delta, "models": [m.model_id for m in proto.permitted_models]},
    )

    if state.config.flags.critic:
        crit = run_critic_agent(
            stage=4,
            summary=f"Protocol draft with metric={proto.task.primary_metric.value}, models={[m.model_id for m in proto.permitted_models]}",
            router=state.router,
            shared_context=shared,
        )
        state.audit.append(stage=4, actor="critic", rec_type="critique", payload=crit.model_dump(mode="json"))

    if state.task.mode in ("gated", "interactive"):
        if not _human_gate(4, "Approve protocol lock and data split?", state, human_callback):
            state.aborted = True
            return state

    # Split data (Stage 4): test set stays outside sandbox mounts
    sb = state.splits.create_splits(
        df=state.raw_df,
        target_column=state.task.target_column,
        seed=state.task.seed,
        test_frac=state.config.split.test_frac,
        cv_folds=state.config.split.cv_folds,
        time_column=state.task.time_column,
    )
    state.split_bundle = sb
    dev_df, cv_splits = state.splits.load_dev()
    state.dev_df = dev_df
    state.cv_splits = cv_splits

    X_dev = dev_df.drop(columns=[state.task.target_column])
    y_dev = dev_df[state.task.target_column].to_numpy()
    baselines = compute_baselines(X_dev, y_dev, cv_splits, state.task.primary_metric, seed=state.task.seed)
    state.baselines = baselines

    baseline_payload = {
        "logreg_metric": round(baselines.logreg_metric, 6),
        "constant_metric": round(baselines.constant_metric, 6),
        "dev_sha256": sb.dev_sha256,
        "test_sha256": sb.test_sha256,
    }
    state.audit.append(stage=4, actor="harness", rec_type="baseline_result", payload=baseline_payload)

    if state.config.flags.lock_protocol:
        state.prereg.lock(proto, baselines={"logreg": baselines.logreg_metric, "constant": baselines.constant_metric})

    state.stopping = StoppingState(
        delta=proto.delta,
        budget_usd=proto.budget_usd,
        alpha=proto.stopping["alpha"],
        k=proto.stopping["k"],
        T_max=proto.stopping["T_max"],
        epsilon=proto.stopping["epsilon"],
        lam=proto.stopping["lambda_"],
        best_verified_metric=baselines.logreg_metric,
    )
    return state


def node_experiment(state: PipelineState) -> PipelineState:
    assert state.protocol is not None and state.dev_df is not None
    state.round_num += 1
    r = state.round_num
    shared = f"single_agent_context:{state.task.task_id}" if state.config.flags.single_agent else ""

    plan, newly_flagged, next_idx = run_implementer_agent(
        round_num=r,
        protocol=state.protocol,
        last_checks=state.last_checks,
        dropped_features=state.dropped_features,
        model_index=state.model_index,
        router=state.router,
        shared_context=shared,
        last_gate_passed=state.last_gate.passed if state.last_gate else True,
    )
    state.model_index = next_idx

    if newly_flagged:
        all_feature_cols = [c for c in state.dev_df.columns if c != state.task.target_column]
        remaining = [c for c in all_feature_cols if c not in state.dropped_features and c not in newly_flagged]
        if not remaining:
            newly_flagged = []
            plan = plan.model_copy(
                update={"preprocess": plan.preprocess.model_copy(update={"drop_columns": list(state.dropped_features)})}
            )
    if newly_flagged:
        if state.config.flags.lock_protocol:
            dec = request_deviation(
                DeviationRequest(
                    kind="drop_flagged_feature",
                    change={"drop_columns": newly_flagged},
                    reason="Verification flagged leaky/spurious feature(s)",
                ),
                mode=state.task.mode,
                audit=state.audit,
                stage=5,
            )
            if dec.decision == "approved":
                state.dropped_features.extend(newly_flagged)
                # Recompute valid baseline on non-leaky features so gate/stopping are fair
                clean_X = state.dev_df.drop(columns=[state.task.target_column] + state.dropped_features)
                clean_y = state.dev_df[state.task.target_column].to_numpy()
                state.baselines = compute_baselines(
                    clean_X, clean_y, state.cv_splits, state.task.primary_metric, seed=state.task.seed
                )
                if state.stopping is not None:
                    state.stopping.best_verified_metric = state.baselines.logreg_metric
        else:
            state.dropped_features.extend(newly_flagged)

    state.last_plan = plan
    dev_df = state.dev_df
    X_dev_full = dev_df.drop(columns=[state.task.target_column])
    y_dev = dev_df[state.task.target_column].to_numpy()
    classes = np.unique(y_dev)

    t0 = time.perf_counter()
    oof_dir = state.run_dir / "artifacts"
    oof_dir.mkdir(parents=True, exist_ok=True)
    model_path = oof_dir / f"model_round_{r}.joblib"
    oof_path = oof_dir / f"oof_round_{r}.npy"

    def _train_cv() -> tuple[float, np.ndarray, float, float]:
        oof = np.zeros((len(y_dev), len(classes)), dtype=float)
        for tr_idx, va_idx in state.cv_splits:
            pipe = build_model_pipeline(
                plan.model_id,
                plan.params,
                plan.preprocess,
                X_dev_full,
                seed=state.task.seed,
            )
            pipe.fit(X_dev_full.iloc[tr_idx], y_dev[tr_idx])
            oof[va_idx] = pipe.predict_proba(X_dev_full.iloc[va_idx])
        cv_m = compute_metric(state.task.primary_metric, y_dev, oof, classes=classes)

        final_pipe = build_model_pipeline(
            plan.model_id,
            plan.params,
            plan.preprocess,
            X_dev_full,
            seed=state.task.seed,
        )
        final_pipe.fit(X_dev_full, y_dev)
        lat_ms, size_mb = measure_latency_and_size(final_pipe, X_dev_full, model_path)
        np.save(oof_path, oof)
        return cv_m, oof, lat_ms, size_mb

    res_tuple, outcome = state.sandbox.run_in_process(_train_cv)
    dt = time.perf_counter() - t0
    compute_cost = state.router.add_compute_cost(dt)
    if not outcome.ok or res_tuple is None:
        raise RuntimeError(f"Experiment round {r} failed in sandbox: {outcome.error}")

    cv_m, oof, lat_ms, size_mb = res_tuple
    features_used = [c for c in X_dev_full.columns if c not in plan.preprocess.drop_columns]
    exp_res = ExperimentResult(
        round=r,
        cv_metric=round(cv_m, 6),
        oof_pred_path=str(oof_path),
        oof_pred_sha256=sha256_file(oof_path),
        runtime_s=round(dt, 4),
        cost_usd=round(compute_cost, 6),
        model_path=str(model_path),
        features_used=features_used,
        latency_p95_ms=lat_ms,
        model_size_mb=size_mb,
    )
    state.last_exp = exp_res
    state.audit.append(
        stage=5,
        actor="agent:implementer",
        rec_type="experiment_run",
        payload={
            "round": r,
            "model_id": plan.model_id,
            "cv_metric": exp_res.cv_metric,
            "oof_pred_path": exp_res.oof_pred_path,
            "oof_pred_sha256": exp_res.oof_pred_sha256,
            "features_used": features_used,
            "sandbox_mode": outcome.sandbox_mode,
        },
    )
    return state


def node_gate(state: PipelineState) -> PipelineState:
    assert state.last_exp is not None and state.baselines is not None and state.dev_df is not None and state.protocol is not None
    y_dev = state.dev_df[state.task.target_column].to_numpy()
    oof = np.load(state.last_exp.oof_pred_path)

    gate_dec = evaluate_gate(
        round_num=state.round_num,
        y_dev=y_dev,
        candidate_oof=oof,
        baseline_oof=state.baselines.logreg_oof,
        metric=state.task.primary_metric,
        delta=state.protocol.delta,
        n_bootstrap=state.config.gate.bootstrap,
        ci=state.config.gate.ci,
        seed=state.task.seed,
    )
    state.last_gate = gate_dec
    state.audit.append(stage=5, actor="harness", rec_type="gate_decision", payload=gate_dec.model_dump(mode="json"))
    return state


def node_verification(state: PipelineState) -> PipelineState:
    assert state.last_exp is not None and state.last_plan is not None and state.dev_df is not None and state.protocol is not None
    if not state.config.flags.verification:
        state.last_checks = []
        return state

    dev_df = state.dev_df
    X_dev_full = dev_df.drop(columns=[state.task.target_column])
    X_dev = X_dev_full[state.last_exp.features_used]
    y_dev = dev_df[state.task.target_column].to_numpy()
    oof = np.load(state.last_exp.oof_pred_path)

    plan = state.last_plan
    clean_prep = PreprocessSpec(
        drop_columns=[],
        impute=plan.preprocess.impute,
        encode=plan.preprocess.encode,
        scale=plan.preprocess.scale,
        log_columns=[c for c in plan.preprocess.log_columns if c in X_dev.columns],
    )

    def _factory():
        return build_model_pipeline(plan.model_id, plan.params, clean_prep, X_dev, seed=state.task.seed)

    results = run_core_checks(
        X_dev=X_dev,
        y_dev=y_dev,
        cv_splits=state.cv_splits,
        oof_prob=oof,
        model_factory=_factory,
        original_metric=state.last_exp.cv_metric,
        metric=state.task.primary_metric,
        thresholds=state.config.checks,
        time_column=state.task.time_column,
        latency_p95_ms=state.last_exp.latency_p95_ms,
        model_size_mb=state.last_exp.model_size_mb,
        max_latency_ms=state.task.max_latency_ms,
        max_model_mb=state.task.max_model_mb,
        seed=state.task.seed,
    )

    ctx = CheckContext(
        X_dev=X_dev,
        y_dev=y_dev,
        cv_splits=state.cv_splits,
        oof_pred=oof,
        model_factory=_factory,
        metric_name=state.task.primary_metric,
        meta=state.dataset_audit,
        task_summary=state.task.description,
        seed=state.task.seed,
    )
    for spec in state.protocol.checks:
        if spec.source == "assertion":
            results.append(execute_assertion(spec, ctx))

    state.last_checks = results
    for cr in results:
        state.audit.append(stage=6, actor="harness", rec_type="check_result", payload=cr.model_dump(mode="json"))
    return state


def node_stop_check(state: PipelineState) -> PipelineState:
    assert state.stopping is not None and state.last_exp is not None and state.last_gate is not None and state.baselines is not None
    checks = state.last_checks or []
    verified = (not any(c.status == "FAIL" for c in checks)) and state.last_gate.passed
    if not state.config.flags.verification and not state.config.flags.decision_policy:
        # Config A: no verification, accepts high CV metric directly
        verified = True
        gate_passed = True
    else:
        gate_passed = state.last_gate.passed

    if verified and state.last_exp.model_path:
        state.candidates.append(
            CandidateRecord(
                round=state.round_num,
                model_id=state.last_plan.model_id if state.last_plan else "logreg",
                dev_metric=state.last_exp.cv_metric,
                cost_usd=state.router.cum_cost_usd,
                model_path=state.last_exp.model_path,
                features_used=state.last_exp.features_used,
                verified=True,
                post_hoc=state.post_hoc,
            )
        )
    else:
        state.non_results.append(state.round_num)

    state.round_history.append({
        "round": state.round_num,
        "model_id": state.last_plan.model_id if state.last_plan else "",
        "cv_metric": state.last_exp.cv_metric,
        "gate_passed": gate_passed,
        "verified": verified,
        "failed_checks": [c.check_id for c in checks if c.status == "FAIL"],
        "features_used": state.last_exp.features_used,
    })

    stop_dec = state.stopping.step(
        round_num=state.round_num,
        round_cost_usd=state.last_exp.cost_usd,
        verified=verified,
        candidate_metric=state.last_exp.cv_metric,
        gate_passed=gate_passed,
        baseline_metric=(
            -1.0
            if (not state.config.flags.verification and not state.config.flags.decision_policy)
            else state.baselines.logreg_metric
        ),
        target_metric_value=state.task.target_metric_value,
        post_hoc=state.post_hoc,
    )
    state.last_stop = stop_dec
    state.audit.append(stage=6, actor="harness", rec_type="stop_decision", payload=stop_dec.model_dump(mode="json"))
    return state


def node_critic_review(
    state: PipelineState,
    human_callback: Callable[[int, str], bool] | None = None,
) -> PipelineState:
    if state.config.flags.critic:
        shared = f"single_agent_context:{state.task.task_id}" if state.config.flags.single_agent else ""
        crit = run_critic_agent(
            stage=7,
            summary=f"Rounds={state.round_num}, candidates={len(state.candidates)}, non_results={state.non_results}",
            router=state.router,
            shared_context=shared,
        )
        state.audit.append(stage=7, actor="critic", rec_type="critique", payload=crit.model_dump(mode="json"))
    if state.task.mode == "interactive":
        if not _human_gate(7, "Proceed to final test-set evaluation?", state, human_callback):
            state.aborted = True
    return state


def node_decision(
    state: PipelineState,
    human_callback: Callable[[int, str], bool] | None = None,
) -> PipelineState:
    assert state.protocol is not None
    if state.task.mode in ("gated", "interactive") and not state.aborted:
        if not _human_gate(8, "Approve final test-set evaluation and recommendation?", state, human_callback):
            state.aborted = True

    rec = make_final_decision(
        run_dir=state.run_dir,
        candidates=state.candidates,
        non_results=state.non_results,
        stop_reason=state.last_stop.reason if state.last_stop else None,
        splits=state.splits,
        target_column=state.task.target_column,
        metric=state.task.primary_metric,
        delta=state.protocol.delta,
        target_metric_value=state.task.target_metric_value,
        audit=state.audit,
        aborted=state.aborted,
    )
    state.final = rec
    return state


def node_deliverable(state: PipelineState) -> PipelineState:
    assert state.final is not None
    deliv_dir = state.run_dir / "deliverable"
    src_dir = deliv_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)

    if state.final.model_path and Path(state.final.model_path).exists():
        shutil.copy2(state.final.model_path, deliv_dir / "model.joblib")

    shutil.copy2(state.audit.jsonl_path, deliv_dir / "audit.jsonl")
    shutil.copy2(state.run_dir / "status.json", deliv_dir / "status.json")

    ver_report = {
        "round_history": state.round_history,
        "last_checks": [c.model_dump(mode="json") for c in (state.last_checks or [])],
    }
    (deliv_dir / "verification_report.json").write_text(json.dumps(ver_report, indent=2), encoding="utf-8")

    req_lock = Path("pyproject.toml").read_text(encoding="utf-8") if Path("pyproject.toml").exists() else ""
    (deliv_dir / "requirements.lock").write_text(req_lock, encoding="utf-8")

    (deliv_dir / "LIMITATIONS.md").write_text(
        "# Limitations\n\n"
        "- Hash chain is tamper-evident, not tamper-proof against a privileged local user.\n"
        "- Subtle spurious correlations (level 4-5) depend on C2 reliance and task-specific assertions.\n"
        f"- Sandbox mode used: `{state.sandbox.mode}`.\n",
        encoding="utf-8",
    )

    citations = "\n".join(f"- {c}" for c in state.literature.get("citations", []))
    report = (
        f"# R&D Harness Report: {state.task.task_id}\n\n"
        f"- **Status**: `{state.final.status}`\n"
        f"- **Stop Reason**: `{state.final.stop_reason}`\n"
        f"- **Primary Metric**: `{state.task.primary_metric.value}`\n"
        f"- **Dev Metric**: `{state.final.dev_metric}`\n"
        f"- **Test Metric**: `{state.final.test_metric}`\n"
        f"- **Total Cost (USD)**: `${state.router.cum_cost_usd:.6f}`\n"
        f"- **Final Chain Hash**: `{state.final.final_chain_hash}`\n\n"
        f"## Rounds\n```json\n{json.dumps(state.round_history, indent=2)}\n```\n\n"
        f"## Literature\n{citations}\n"
    )
    (deliv_dir / "report.md").write_text(report, encoding="utf-8")
    (state.run_dir / "report.md").write_text(report, encoding="utf-8")
    return state


def run_pipeline(
    task: TaskSpec,
    config: HarnessConfig,
    run_id: str | None = None,
    human_callback: Callable[[int, str], bool] | None = None,
) -> RunResult:
    """Execute the full 9-stage R&D harness pipeline."""
    rid = run_id or f"{task.task_id}_{uuid.uuid4().hex[:8]}"
    run_dir = Path(config.runs_dir) / rid
    run_dir.mkdir(parents=True, exist_ok=True)

    audit = AuditLogger(run_dir)
    router = ModelRouter(
        audit=audit,
        budget_usd=task.budget_usd,
        routing_enabled=config.flags.routing,
        offline=config.offline,
    )
    sandbox = SandboxRunner(config.sandbox)
    splits = SplitManager(run_dir)
    prereg = PreregistrationRegistry(run_dir, audit)

    state = PipelineState(
        task=task,
        config=config,
        run_dir=run_dir,
        audit=audit,
        router=router,
        sandbox=sandbox,
        splits=splits,
        prereg=prereg,
    )

    state = node_intake(state)
    state = node_discovery(state)
    state = node_selection(state)
    state = node_preregistration(state, human_callback=human_callback)

    if not state.aborted:
        while True:
            state = node_experiment(state)
            state = node_gate(state)
            state = node_verification(state)
            state = node_stop_check(state)
            if state.last_stop and state.last_stop.stop:
                break

    state = node_critic_review(state, human_callback=human_callback)
    state = node_decision(state, human_callback=human_callback)
    state = node_deliverable(state)

    assert state.final is not None
    return RunResult(
        run_dir=str(run_dir),
        final=state.final,
        total_cost_usd=round(state.router.cum_cost_usd, 6),
        rounds=state.round_num,
    )

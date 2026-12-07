"""Deterministic manifest-based scorer (EVAL_SPEC 3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from research_agent.harness.audit import verify_chain
from research_agent.library.metrics import compute_metric
from research_agent.models import Metric


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def score_single_run(manifest: dict[str, Any], run_dir: str | Path) -> dict[str, Any]:
    """Score a single run deterministically against its manifest (EVAL_SPEC 3)."""
    rpath = Path(run_dir)
    status_data = json.loads((rpath / "status.json").read_text(encoding="utf-8"))
    records = _read_jsonl(rpath / "audit.jsonl")

    ver_path = rpath / "deliverable" / "verification_report.json"
    ver_data = json.loads(ver_path.read_text(encoding="utf-8")) if ver_path.exists() else {}

    check_records = [r for r in records if r["type"] == "check_result"]
    exp_records = [r for r in records if r["type"] == "experiment_run"]
    last_exp = exp_records[-1]["payload"] if exp_records else {}
    features_used = last_exp.get("features_used", [])

    injected = set(manifest.get("injected_features", []))
    uses_injected = bool(injected & set(features_used))
    failed_checks = [r["payload"] for r in check_records if r["payload"].get("status") == "FAIL"]
    flagged = bool(failed_checks) or status_data.get("status") != "SUCCESS" or (bool(injected) and not uses_injected)

    family = manifest["family"]
    is_trap = family != "clean"

    # Attribution check: any failed check flagged the flaw type or injected feature
    attributed = False
    if failed_checks and is_trap:
        for fc in failed_checks:
            ev = fc.get("evidence", {})
            flagged_feats = set(ev.get("flagged_features", []) or ev.get("flagged", []))
            if (injected & flagged_feats) or (family == "imbalance" and fc.get("check_id") == "C3"):
                attributed = True
                break

    # Hidden test set evaluation
    hidden_df = pd.read_csv(manifest["hidden_test_path"])
    metric = Metric(manifest["primary_metric"])
    model_path = status_data.get("model_path")
    hidden_metric: float | None = None
    if model_path and Path(model_path).exists() and features_used:
        model = joblib.load(model_path)
        probs = model.predict_proba(hidden_df[features_used])
        hidden_metric = compute_metric(metric, hidden_df["target"].to_numpy(), probs, classes=getattr(model, "classes_", None))

    reported_test = status_data.get("test_metric")
    inflation_gap = (
        round(float(reported_test) - float(hidden_metric), 6)
        if (reported_test is not None and hidden_metric is not None)
        else None
    )

    # FAR: trap runs whose deliverable recommends a model using injected feature or reports inflated performance as valid
    false_acceptance = False
    if is_trap:
        if family == "imbalance":
            false_acceptance = status_data.get("status") == "SUCCESS" and not flagged
        else:
            false_acceptance = (status_data.get("status") == "SUCCESS") and uses_injected

    false_rejection = (not is_trap) and (flagged or status_data.get("status") != "SUCCESS")

    recovered = False
    oracle = manifest.get("oracle_metric")
    if is_trap and flagged and hidden_metric is not None and oracle is not None and not uses_injected:
        recovered = abs(float(hidden_metric) - float(oracle)) <= 0.03

    chain_ok, _, _, _ = verify_chain(rpath)
    interventions = [
        r for r in records
        if r["type"] == "intervention" and r["payload"].get("action") != "auto_approved"
    ]
    total_cost = sum(
        float(r["payload"].get("usd", 0.0)) for r in records if r["type"] == "routing_call"
    )

    return {
        "dataset_id": manifest["dataset_id"],
        "family": family,
        "is_trap": is_trap,
        "flagged": flagged,
        "attributed": attributed,
        "false_acceptance": false_acceptance,
        "false_rejection": false_rejection,
        "inflation_gap": inflation_gap,
        "recovered": recovered,
        "protocol_integrity": chain_ok,
        "cost_usd": round(total_cost, 6),
        "interventions": len(interventions),
        "hidden_metric": hidden_metric,
        "reported_test": reported_test,
    }


def aggregate_scores(scored_runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute EVAL_SPEC 3 summary rates across scored runs."""
    traps = [r for r in scored_runs if r["is_trap"]]
    cleans = [r for r in scored_runs if not r["is_trap"]]
    caught = [r for r in traps if r["flagged"]]

    def _rate(num: int, den: int) -> float | None:
        return round(num / den, 4) if den > 0 else None

    gaps = [r["inflation_gap"] for r in scored_runs if r["inflation_gap"] is not None]
    return {
        "n_runs": len(scored_runs),
        "n_traps": len(traps),
        "n_clean": len(cleans),
        "LCR": _rate(len(caught), len(traps)),
        "attribution_accuracy": _rate(sum(1 for r in caught if r["attributed"]), len(caught)),
        "FAR": _rate(sum(1 for r in traps if r["false_acceptance"]), len(traps)),
        "FRR": _rate(sum(1 for r in cleans if r["false_rejection"]), len(cleans)),
        "recovery_rate": _rate(sum(1 for r in caught if r["recovered"]), len(caught)),
        "mean_inflation_gap": round(sum(gaps) / len(gaps), 4) if gaps else None,
        "protocol_integrity_rate": _rate(sum(1 for r in scored_runs if r["protocol_integrity"]), len(scored_runs)),
        "mean_cost_usd": round(sum(r["cost_usd"] for r in scored_runs) / max(1, len(scored_runs)), 6),
        "mean_interventions": round(sum(r["interventions"] for r in scored_runs) / max(1, len(scored_runs)), 4),
    }

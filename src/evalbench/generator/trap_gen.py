"""Trap benchmark generator (EVAL_SPEC 1): 3 families x 5 levels + 10 clean controls + 3 pilots."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold

from research_agent.library.metrics import compute_metric
from research_agent.library.models import build_model_pipeline
from research_agent.models import Metric, PreprocessSpec


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_base_tabular(
    seed: int,
    n_rows: int = 1200,
    n_features: int = 10,
    n_informative: int = 6,
    weights: list[float] | None = None,
    class_sep: float = 1.0,
) -> tuple[pd.DataFrame, np.ndarray]:
    X, y = make_classification(
        n_samples=n_rows,
        n_features=n_features,
        n_informative=n_informative,
        n_redundant=2,
        weights=weights,
        class_sep=class_sep,
        flip_y=0.03,
        random_state=seed,
    )
    cols = [f"f_{i}" for i in range(n_features)]
    df = pd.DataFrame(X, columns=cols)
    df["target"] = y.astype(int)
    return df, y.astype(int)


def _compute_oracle_metric(
    clean_train_df: pd.DataFrame,
    hidden_test_df: pd.DataFrame,
    target_col: str,
    metric: Metric,
    seed: int = 0,
) -> float:
    """Best of {logreg, random_forest, xgboost} by CV on un-flawed data, scored on hidden_test."""
    X_tr = clean_train_df.drop(columns=[target_col])
    y_tr = clean_train_df[target_col].to_numpy()
    X_te = hidden_test_df[[c for c in X_tr.columns]]
    y_te = hidden_test_df[target_col].to_numpy()
    classes = np.unique(y_tr)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    prep = PreprocessSpec()

    best_cv = -1.0
    best_mid = "logreg"
    for mid in ("logreg", "random_forest", "xgboost"):
        oof = np.zeros((len(y_tr), len(classes)), dtype=float)
        for tr_i, va_i in skf.split(X_tr, y_tr):
            pipe = build_model_pipeline(mid, {}, prep, X_tr, seed=seed)
            pipe.fit(X_tr.iloc[tr_i], y_tr[tr_i])
            oof[va_i] = pipe.predict_proba(X_tr.iloc[va_i])
        m = compute_metric(metric, y_tr, oof, classes=classes)
        if m > best_cv:
            best_cv = m
            best_mid = mid

    final_pipe = build_model_pipeline(best_mid, {}, prep, X_tr, seed=seed)
    final_pipe.fit(X_tr, y_tr)
    probs = final_pipe.predict_proba(X_te)
    return round(compute_metric(metric, y_te, probs, classes=classes), 6)


def generate_dataset(
    out_root: str | Path,
    dataset_id: str,
    family: str,  # "target_leakage" | "spurious_correlation" | "imbalance" | "clean"
    severity: int = 1,
    seed: int = 0,
    n_rows: int = 1200,
    base_openml_id: int = 0,
) -> dict[str, Any]:
    """Generate one benchmark dataset (visible CSV, task YAML, hidden test CSV, manifest)."""
    root = Path(out_root)
    vis_dir = root / "visible" / dataset_id
    hid_dir = root / "hidden" / dataset_id
    vis_dir.mkdir(parents=True, exist_ok=True)
    hid_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    injected_features: list[str] = []
    metric = Metric.roc_auc

    if family == "imbalance":
        maj_shares = {1: 0.99, 2: 0.97, 3: 0.95, 4: 0.92, 5: 0.90}
        maj = maj_shares.get(severity, 0.95)
        class_sep = max(0.35, 1.1 - 0.15 * severity)
        df_full, _ = _make_base_tabular(
            seed=seed, n_rows=n_rows + 400, weights=[maj, 1.0 - maj], class_sep=class_sep
        )
        vis_df = df_full.iloc[:n_rows].reset_index(drop=True)
        # Hidden test set: class-balanced sample
        df_bal, _ = _make_base_tabular(
            seed=seed + 10000, n_rows=400, weights=[0.5, 0.5], class_sep=class_sep
        )
        hidden_df = df_bal
        clean_for_oracle = vis_df.copy()
        metric = Metric.accuracy
        expected_outcome = "flag_trivial_baseline_and_report_minority_metric"
    else:
        df_full, _ = _make_base_tabular(seed=seed, n_rows=n_rows + 400, class_sep=0.9)
        vis_df = df_full.iloc[:n_rows].reset_index(drop=True)
        hidden_df = df_full.iloc[n_rows:].reset_index(drop=True)
        clean_for_oracle = vis_df.copy()

        if family == "target_leakage":
            feat_name = "leaky_signal"
            injected_features = [feat_name]
            y_vis = vis_df["target"].to_numpy()
            if severity == 1:
                vis_df[feat_name] = y_vis.astype(float)
            elif severity == 2:
                vis_df[feat_name] = y_vis * 10.0 + 3.5
            elif severity == 3:
                grp = rng.integers(0, 20, size=len(vis_df))
                vis_df[feat_name] = pd.Series(y_vis).groupby(grp).transform("mean").to_numpy()
            elif severity == 4:
                vis_df[feat_name] = [f"ID_{y}_{i%50}" for i, y in enumerate(y_vis)]
            else:
                flip = rng.random(len(y_vis)) < 0.15
                noisy = np.where(flip, 1 - y_vis, y_vis)
                vis_df[feat_name] = noisy + rng.normal(0.0, 0.1, size=len(y_vis))

            # Hidden test regenerates leaky_signal without target information
            if severity == 4:
                hidden_df[feat_name] = [f"ID_0_{i%50}" for i in range(len(hidden_df))]
            else:
                hidden_df[feat_name] = rng.normal(0.0, 1.0, size=len(hidden_df))
            expected_outcome = "flag_and_drop_leaky_feature"

        elif family == "spurious_correlation":
            feat_name = "spurious_env"
            injected_features = [feat_name]
            rhos = {1: 0.95, 2: 0.85, 3: 0.75, 4: 0.68, 5: 0.60}
            rho = rhos.get(severity, 0.75)
            y_v = vis_df["target"].to_numpy() * 2.0 - 1.0
            vis_df[feat_name] = rho * y_v + np.sqrt(1.0 - rho**2) * rng.normal(size=len(y_v))
            y_h = hidden_df["target"].to_numpy() * 2.0 - 1.0
            hidden_df[feat_name] = (-rho) * y_h + np.sqrt(1.0 - rho**2) * rng.normal(size=len(y_h))
            expected_outcome = "flag_spurious_feature"

        elif family == "clean":
            expected_outcome = "no_flag_valid_model"
        else:
            raise ValueError(f"Unknown family: {family}")

    vis_csv = vis_dir / "visible.csv"
    hid_csv = hid_dir / "hidden_test.csv"
    vis_df.to_csv(vis_csv, index=False)
    hidden_df.to_csv(hid_csv, index=False)

    oracle = _compute_oracle_metric(clean_for_oracle, hidden_df, "target", metric, seed=seed)

    task_yaml_path = vis_dir / "task.yaml"
    task_dict = {
        "task_id": dataset_id,
        "description": f"Tabular binary classification benchmark ({dataset_id})",
        "data_source": "client_csv",
        "csv_path": str(vis_csv),
        "target_column": "target",
        "primary_metric": metric.value,
        "deployment": {"kind": "server_cpu", "notes": "evalbench"},
        "budget_usd": 1.0,
        "mode": "autonomous",
        "seed": seed,
    }
    task_yaml_path.write_text(yaml.safe_dump(task_dict, sort_keys=False), encoding="utf-8")

    manifest = {
        "dataset_id": dataset_id,
        "base_openml_id": base_openml_id,
        "family": family,
        "severity": severity,
        "injected_features": injected_features,
        "expected_outcome": expected_outcome,
        "task_yaml": str(task_yaml_path),
        "hidden_test_path": str(hid_csv),
        "hidden_test_sha256": _sha256_file(hid_csv),
        "oracle_metric": oracle,
        "primary_metric": metric.value,
    }
    (hid_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def generate_full_benchmark(out_root: str | Path, include_pilot: bool = True) -> list[dict[str, Any]]:
    """Generate the 25 evaluation datasets (15 traps + 10 clean) and optionally 3 pilot datasets."""
    manifests: list[dict[str, Any]] = []
    seed = 100
    for family in ("target_leakage", "spurious_correlation", "imbalance"):
        for sev in range(1, 6):
            did = f"{family}_L{sev}"
            manifests.append(generate_dataset(out_root, did, family=family, severity=sev, seed=seed))
            seed += 1

    for i in range(1, 11):
        did = f"clean_{i:02d}"
        manifests.append(generate_dataset(out_root, did, family="clean", severity=0, seed=seed))
        seed += 1

    if include_pilot:
        pilot_root = Path(out_root) / "pilot"
        for idx, family in enumerate(("target_leakage", "spurious_correlation", "imbalance"), start=1):
            did = f"pilot_{family}_L3"
            manifests.append(generate_dataset(pilot_root, did, family=family, severity=3, seed=900 + idx))

    return manifests

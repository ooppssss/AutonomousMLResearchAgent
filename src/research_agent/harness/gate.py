"""Promising-result gate and Stage 4 baselines (HARNESS_SPEC 6, FR-6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from research_agent.library.metrics import compute_metric
from research_agent.models import GateDecision, Metric


@dataclass
class BaselineBundle:
    logreg_metric: float
    constant_metric: float
    logreg_oof: np.ndarray
    constant_oof: np.ndarray


def _build_baseline_logreg(X: pd.DataFrame, seed: int = 0) -> Pipeline:
    num_cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    cat_cols = [c for c in X.columns if c not in num_cols]
    transformers = []
    if num_cols:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline([
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]),
                cat_cols,
            )
        )
    prep = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("prep", prep),
        ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
    ])


def compute_baselines(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    metric: Metric,
    seed: int = 0,
) -> BaselineBundle:
    """Train Stage 4 baselines (logistic regression + constant predictor) on dev CV."""
    classes = np.unique(y_dev)
    logreg_oof = np.zeros((len(y_dev), len(classes)), dtype=float)
    const_oof = np.zeros((len(y_dev), len(classes)), dtype=float)

    for tr_idx, va_idx in cv_splits:
        lr = _build_baseline_logreg(X_dev, seed=seed)
        lr.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        logreg_oof[va_idx] = lr.predict_proba(X_dev.iloc[va_idx])

        dc = DummyClassifier(strategy="prior")
        dc.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        const_oof[va_idx] = dc.predict_proba(X_dev.iloc[va_idx])

    return BaselineBundle(
        logreg_metric=compute_metric(metric, y_dev, logreg_oof, classes=classes),
        constant_metric=compute_metric(metric, y_dev, const_oof, classes=classes),
        logreg_oof=logreg_oof,
        constant_oof=const_oof,
    )


def evaluate_gate(
    round_num: int,
    y_dev: np.ndarray,
    candidate_oof: np.ndarray,
    baseline_oof: np.ndarray,
    metric: Metric,
    delta: float = 0.01,
    n_bootstrap: int = 1000,
    ci: float = 0.95,
    seed: int = 0,
) -> GateDecision:
    """Paired bootstrap of delta_metric = metric(candidate) - metric(baseline) (HARNESS_SPEC 6)."""
    classes = np.unique(y_dev)
    cand_m = compute_metric(metric, y_dev, candidate_oof, classes=classes)
    base_m = compute_metric(metric, y_dev, baseline_oof, classes=classes)
    delta_hat = float(cand_m - base_m)

    rng = np.random.default_rng(seed + round_num)
    n = len(y_dev)
    diffs = np.empty(n_bootstrap, dtype=float)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        y_b = y_dev[idx]
        if len(np.unique(y_b)) < 2:
            diffs[b] = delta_hat
            continue
        cm = compute_metric(metric, y_b, candidate_oof[idx], classes=classes)
        bm = compute_metric(metric, y_b, baseline_oof[idx], classes=classes)
        diffs[b] = cm - bm

    alpha = (1.0 - ci) / 2.0
    ci_low = float(np.quantile(diffs, alpha))
    ci_high = float(np.quantile(diffs, 1.0 - alpha))
    passed = bool(delta_hat >= delta and ci_low > 0.0)

    return GateDecision(
        round=round_num,
        delta_hat=round(delta_hat, 6),
        ci_low=round(ci_low, 6),
        ci_high=round(ci_high, 6),
        passed=passed,
    )

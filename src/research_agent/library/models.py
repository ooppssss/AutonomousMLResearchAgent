"""Curated parametrized approach library (PRD 2, ARCHITECTURE 5, TASKS M0/M2)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from research_agent.library.preprocessing import build_preprocessor
from research_agent.models import ModelSpace, PreprocessSpec

DEFAULT_MODEL_SPACES: dict[str, ModelSpace] = {
    "logreg": ModelSpace(
        model_id="logreg",
        param_ranges={"C": [0.01, 0.1, 1.0, 10.0]},
        n_trials=4,
    ),
    "random_forest": ModelSpace(
        model_id="random_forest",
        param_ranges={"n_estimators": [50, 100, 200], "max_depth": [4, 8, 12]},
        n_trials=6,
    ),
    "xgboost": ModelSpace(
        model_id="xgboost",
        param_ranges={"n_estimators": [50, 100, 200], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        n_trials=6,
    ),
    "lightgbm": ModelSpace(
        model_id="lightgbm",
        param_ranges={"n_estimators": [50, 100, 200], "max_depth": [3, 6], "learning_rate": [0.05, 0.1]},
        n_trials=6,
    ),
    "mlp": ModelSpace(
        model_id="mlp",
        param_ranges={"hidden_layer_sizes": [(64,), (128, 64)], "alpha": [0.0001, 0.001]},
        n_trials=4,
    ),
}


def build_estimator(model_id: str, params: dict[str, Any], seed: int = 0) -> Any:
    """Instantiate an estimator from the curated library with fixed seed."""
    p = dict(params)
    if model_id == "logreg":
        return LogisticRegression(
            C=float(p.get("C", 1.0)),
            max_iter=int(p.get("max_iter", 1000)),
            random_state=seed,
        )
    if model_id == "random_forest":
        return RandomForestClassifier(
            n_estimators=int(p.get("n_estimators", 100)),
            max_depth=p.get("max_depth", 8),
            random_state=seed,
            n_jobs=1,
        )
    if model_id == "xgboost":
        try:
            from xgboost import XGBClassifier  # type: ignore

            return XGBClassifier(
                n_estimators=int(p.get("n_estimators", 100)),
                max_depth=int(p.get("max_depth", 4)),
                learning_rate=float(p.get("learning_rate", 0.1)),
                random_state=seed,
                n_jobs=1,
                eval_metric="logloss",
            )
        except ImportError:
            return HistGradientBoostingClassifier(
                max_iter=int(p.get("n_estimators", 100)),
                max_depth=int(p.get("max_depth", 4)),
                learning_rate=float(p.get("learning_rate", 0.1)),
                random_state=seed,
            )
    if model_id == "lightgbm":
        try:
            from lightgbm import LGBMClassifier  # type: ignore

            return LGBMClassifier(
                n_estimators=int(p.get("n_estimators", 100)),
                max_depth=int(p.get("max_depth", 4)),
                learning_rate=float(p.get("learning_rate", 0.1)),
                random_state=seed,
                n_jobs=1,
                verbose=-1,
            )
        except ImportError:
            return HistGradientBoostingClassifier(
                max_iter=int(p.get("n_estimators", 100)),
                max_depth=int(p.get("max_depth", 4)),
                learning_rate=float(p.get("learning_rate", 0.1)),
                random_state=seed,
            )
    if model_id == "mlp":
        hidden = tuple(p.get("hidden_layer_sizes", (64,)))
        return MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=float(p.get("alpha", 0.0001)),
            max_iter=int(p.get("max_iter", 300)),
            random_state=seed,
        )
    raise ValueError(f"Unknown model_id '{model_id}'. Expected one of {list(DEFAULT_MODEL_SPACES)}")


def build_model_pipeline(
    model_id: str,
    params: dict[str, Any],
    preprocess: PreprocessSpec,
    X_sample: pd.DataFrame,
    seed: int = 0,
) -> Pipeline:
    """Build full declarative preprocessing + estimator Pipeline."""
    prep = build_preprocessor(X_sample, preprocess)
    est = build_estimator(model_id, params, seed=seed)
    return Pipeline([("prep", prep), ("clf", est)])


def measure_latency_and_size(
    fitted_pipeline: Pipeline,
    X_sample: pd.DataFrame,
    model_path: Path,
    warmup: int = 100,
    n_iters: int = 1000,
) -> tuple[float, float]:
    """Measure p95 single-row prediction latency (ms) and serialized model size (MB) (ARCHITECTURE 7)."""
    joblib.dump(fitted_pipeline, model_path)
    size_mb = model_path.stat().st_size / (1024.0 * 1024.0)

    row = X_sample.iloc[[0]]
    for _ in range(min(warmup, 20)):
        fitted_pipeline.predict_proba(row)

    # Run n_iters (capped at 200 if a single predict_proba is >2ms to stay snappy)
    times_ms: list[float] = []
    for i in range(n_iters):
        t0 = time.perf_counter()
        fitted_pipeline.predict_proba(row)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        times_ms.append(dt_ms)
        if i >= 100 and np.mean(times_ms) > 2.0:
            break

    p95_ms = float(np.percentile(times_ms, 95))
    return round(p95_ms, 4), round(size_mb, 6)

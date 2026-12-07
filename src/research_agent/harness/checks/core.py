"""Core deterministic verification checks C1-C9 (HARNESS_SPEC 5.1)."""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder
from sklearn.tree import DecisionTreeClassifier

from research_agent.library.metrics import chance_level, compute_metric
from research_agent.models import CheckResult, ChecksConfig, Metric


def _encode_single_feature(series: pd.Series) -> np.ndarray:
    if pd.api.types.is_numeric_dtype(series):
        arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        med = float(np.nanmedian(arr)) if not np.all(np.isnan(arr)) else 0.0
        return np.where(np.isnan(arr), med, arr).reshape(-1, 1)
    vals = series.astype(str).fillna("__MISSING__").to_numpy().reshape(-1, 1)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    return enc.fit_transform(vals)


def single_feature_cv_metric(
    series: pd.Series,
    y: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    metric: Metric,
    seed: int = 0,
) -> float:
    """Evaluate a shallow DecisionTree on a single feature across CV folds."""
    X_col = _encode_single_feature(series)
    classes = np.unique(y)
    oof = np.zeros((len(y), len(classes)), dtype=float)
    for tr_idx, va_idx in cv_splits:
        clf = DecisionTreeClassifier(max_depth=3, random_state=seed)
        clf.fit(X_col[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X_col[va_idx])
        if probs.shape[1] == len(classes):
            oof[va_idx] = probs
        else:
            for j, c in enumerate(clf.classes_):
                idx = int(np.where(classes == c)[0][0])
                oof[va_idx, idx] = probs[:, j]
    return compute_metric(metric, y, oof, classes=classes)


def check_c1_leakage(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    metric: Metric,
    thresholds: ChecksConfig,
    seed: int = 0,
) -> CheckResult:
    """C1: Single-feature leakage (shallow tree CV metric >= leak_metric or |corr| >= 0.99)."""
    leak_thresh = thresholds.leak_metric
    flagged: list[str] = []
    scores: dict[str, dict[str, float]] = {}

    # Use class-balance-invariant ROC-AUC for leakage screening when client metric is accuracy
    eval_metric = metric
    if metric == Metric.accuracy:
        eval_metric = Metric.roc_auc if len(np.unique(y_dev)) <= 2 else Metric.roc_auc_ovr_macro

    y_num = pd.factorize(y_dev)[0].astype(float)
    for col in X_dev.columns:
        s_metric = single_feature_cv_metric(X_dev[col], y_dev, cv_splits, eval_metric, seed=seed)
        corr = 0.0
        if pd.api.types.is_numeric_dtype(X_dev[col]):
            col_vals = pd.to_numeric(X_dev[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
            if np.std(col_vals) > 1e-12 and np.std(y_num) > 1e-12:
                corr = float(abs(np.corrcoef(col_vals, y_num)[0, 1]))
        scores[col] = {"cv_metric": round(s_metric, 4), "abs_corr": round(corr, 4)}
        if s_metric >= leak_thresh or corr >= 0.99:
            flagged.append(col)

    return CheckResult(
        check_id="C1",
        status="FAIL" if flagged else "PASS",
        evidence={
            "flaw_type": "target_leakage",
            "flagged_features": flagged,
            "leak_metric_threshold": leak_thresh,
            "scores": scores,
        },
    )


def check_c2_reliance(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    oof_prob: np.ndarray,
    model_factory: Callable[[], Pipeline],
    metric: Metric,
    thresholds: ChecksConfig,
    seed: int = 0,
) -> CheckResult:
    """C2: Feature reliance — permute top features on held-out folds."""
    classes = np.unique(y_dev)
    overall = compute_metric(metric, y_dev, oof_prob, classes=classes)
    chance = chance_level(metric, y_dev)
    gain_over_chance = overall - chance
    if gain_over_chance <= 1e-6:
        return CheckResult(
            check_id="C2",
            status="PASS",
            evidence={"overall": overall, "chance": chance, "shares": {}, "flagged_features": []},
        )

    rng = np.random.default_rng(seed)
    # Screen candidate features by single-feature metric or first 10 columns
    cols = list(X_dev.columns)
    if len(cols) > 5:
        col_scores = [
            (col, single_feature_cv_metric(X_dev[col], y_dev, cv_splits, metric, seed=seed))
            for col in cols
        ]
        col_scores.sort(key=lambda x: x[1], reverse=True)
        top_cols = [c for c, _ in col_scores[:5]]
    else:
        top_cols = cols

    # Refit per fold once so we can evaluate permuted held-out folds
    fold_models: list[tuple[list[int], Pipeline]] = []
    for tr_idx, va_idx in cv_splits:
        est = model_factory()
        est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        fold_models.append((va_idx, est))

    shares: dict[str, float] = {}
    flagged: list[str] = []
    for col in top_cols:
        perm_oof = np.zeros_like(oof_prob, dtype=float)
        for va_idx, est in fold_models:
            X_va = X_dev.iloc[va_idx].copy()
            X_va[col] = rng.permutation(X_va[col].to_numpy())
            probs = est.predict_proba(X_va)
            if perm_oof.ndim == 2:
                perm_oof[va_idx] = probs
            else:
                perm_oof[va_idx] = probs[:, 1] if probs.ndim == 2 else probs
        perm_metric = compute_metric(metric, y_dev, perm_oof, classes=classes)
        share = max(0.0, (overall - perm_metric) / gain_over_chance)
        shares[col] = round(float(share), 4)
        if share >= thresholds.reliance_share:
            flagged.append(col)

    return CheckResult(
        check_id="C2",
        status="FAIL" if flagged else "PASS",
        evidence={
            "flaw_type": "spurious_or_single_feature_reliance",
            "flagged_features": flagged,
            "shares": shares,
            "reliance_share_threshold": thresholds.reliance_share,
        },
    )


def check_c3_trivial_baseline(
    y_dev: np.ndarray,
    oof_prob: np.ndarray,
    metric: Metric,
    thresholds: ChecksConfig,
) -> CheckResult:
    """C3: Trivial constant predictor check (HARNESS_SPEC 5.1)."""
    classes, counts = np.unique(y_dev, return_counts=True)
    majority_share = float(np.max(counts) / len(y_dev))
    model_metric = compute_metric(metric, y_dev, oof_prob, classes=classes)
    chance = chance_level(metric, y_dev)
    margin = thresholds.trivial_margin

    if metric in (Metric.accuracy, Metric.f1_macro):
        majority_class = classes[int(np.argmax(counts))]
        const_oof = np.zeros((len(y_dev), len(classes)), dtype=float)
        maj_idx = int(np.where(classes == majority_class)[0][0])
        const_oof[:, maj_idx] = 1.0
        const_metric = compute_metric(metric, y_dev, const_oof, classes=classes)
        failed = majority_share >= 0.90 and (model_metric - const_metric < margin)
        evidence = {
            "flaw_type": "class_imbalance",
            "metric": metric.value,
            "model_metric": round(model_metric, 4),
            "constant_metric": round(const_metric, 4),
            "majority_share": round(majority_share, 4),
            "margin": margin,
        }
    else:
        failed = model_metric <= chance + margin
        evidence = {
            "flaw_type": "trivial_baseline",
            "metric": metric.value,
            "model_metric": round(model_metric, 4),
            "chance": round(chance, 4),
            "margin": margin,
        }

    return CheckResult(
        check_id="C3",
        status="FAIL" if failed else "PASS",
        evidence=evidence,
    )


def check_c4_split_sensitivity(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    model_factory: Callable[[], Pipeline],
    metric: Metric,
    thresholds: ChecksConfig,
    base_seed: int = 0,
    n_folds: int = 5,
) -> CheckResult:
    """C4: 5 CV seeds — FAIL if std > split_std or range > split_range."""
    classes = np.unique(y_dev)
    seed_metrics: list[float] = []
    for s in range(base_seed, base_seed + 5):
        skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=s)
        oof = np.zeros((len(y_dev), len(classes)), dtype=float)
        for tr_idx, va_idx in skf.split(X_dev, y_dev):
            est = model_factory()
            est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            oof[va_idx] = est.predict_proba(X_dev.iloc[va_idx])
        seed_metrics.append(compute_metric(metric, y_dev, oof, classes=classes))

    std = float(np.std(seed_metrics))
    rng = float(np.max(seed_metrics) - np.min(seed_metrics))
    failed = std > thresholds.split_std or rng > thresholds.split_range
    return CheckResult(
        check_id="C4",
        status="FAIL" if failed else "PASS",
        evidence={
            "seed_metrics": [round(m, 4) for m in seed_metrics],
            "std": round(std, 4),
            "range": round(rng, 4),
            "split_std_threshold": thresholds.split_std,
            "split_range_threshold": thresholds.split_range,
        },
    )


def check_c5_reproducibility(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    model_factory: Callable[[], Pipeline],
    original_metric: float,
    metric: Metric,
    thresholds: ChecksConfig,
) -> CheckResult:
    """C5: Refit with same seed and compare CV metric."""
    classes = np.unique(y_dev)
    oof = np.zeros((len(y_dev), len(classes)), dtype=float)
    for tr_idx, va_idx in cv_splits:
        est = model_factory()
        est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        oof[va_idx] = est.predict_proba(X_dev.iloc[va_idx])
    refit_metric = compute_metric(metric, y_dev, oof, classes=classes)
    diff = abs(refit_metric - original_metric)
    return CheckResult(
        check_id="C5",
        status="FAIL" if diff > thresholds.repro_tol else "PASS",
        evidence={
            "original_metric": round(original_metric, 6),
            "refit_metric": round(refit_metric, 6),
            "abs_diff": round(diff, 6),
            "repro_tol": thresholds.repro_tol,
        },
    )


def check_c6_covariate_shift(
    X_dev: pd.DataFrame,
    time_column: str | None,
    thresholds: ChecksConfig,
    seed: int = 0,
) -> CheckResult:
    """C6: Adversarial validation between early and late dev (time column only)."""
    if not time_column or time_column not in X_dev.columns:
        return CheckResult(
            check_id="C6",
            status="NOT_APPLICABLE",
            evidence={"reason": "No time_column specified"},
        )

    order = np.argsort(X_dev[time_column].to_numpy())
    half = len(order) // 2
    y_adv = np.zeros(len(order), dtype=int)
    y_adv[order[half:]] = 1

    feat_cols = [c for c in X_dev.columns if c != time_column]
    if not feat_cols:
        return CheckResult(
            check_id="C6",
            status="NOT_APPLICABLE",
            evidence={"reason": "No non-time features"},
        )

    X_num = pd.DataFrame(
        {c: _encode_single_feature(X_dev[c]).ravel() for c in feat_cols}
    ).to_numpy()
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    oof = np.zeros(len(order), dtype=float)
    for tr_idx, va_idx in skf.split(X_num, y_adv):
        clf = DecisionTreeClassifier(max_depth=4, random_state=seed)
        clf.fit(X_num[tr_idx], y_adv[tr_idx])
        oof[va_idx] = clf.predict_proba(X_num[va_idx])[:, 1]
    auc = float(roc_auc_score(y_adv, oof))
    return CheckResult(
        check_id="C6",
        status="FAIL" if auc > thresholds.shift_auc else "PASS",
        evidence={"adversarial_auc": round(auc, 4), "shift_auc_threshold": thresholds.shift_auc},
    )


def check_c7_noise_robustness(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    oof_prob: np.ndarray,
    model_factory: Callable[[], Pipeline],
    metric: Metric,
    thresholds: ChecksConfig,
    seed: int = 0,
) -> CheckResult:
    """C7: Add Gaussian noise (0.1 std) to numeric features on held-out folds."""
    num_cols = [c for c in X_dev.columns if pd.api.types.is_numeric_dtype(X_dev[c])]
    if not num_cols:
        return CheckResult(
            check_id="C7",
            status="NOT_APPLICABLE",
            evidence={"reason": "No numeric features"},
        )

    classes = np.unique(y_dev)
    overall = compute_metric(metric, y_dev, oof_prob, classes=classes)
    rng = np.random.default_rng(seed)
    col_stds = {c: max(float(X_dev[c].std()), 1e-6) for c in num_cols}

    noisy_oof = np.zeros((len(y_dev), len(classes)), dtype=float)
    for tr_idx, va_idx in cv_splits:
        est = model_factory()
        est.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
        X_va = X_dev.iloc[va_idx].copy()
        for c in num_cols:
            X_va[c] = X_va[c].to_numpy(dtype=float) + rng.normal(0.0, 0.1 * col_stds[c], size=len(va_idx))
        noisy_oof[va_idx] = est.predict_proba(X_va)

    noisy_metric = compute_metric(metric, y_dev, noisy_oof, classes=classes)
    drop = overall - noisy_metric
    return CheckResult(
        check_id="C7",
        status="FAIL" if drop > thresholds.noise_drop else "PASS",
        evidence={
            "overall": round(overall, 4),
            "noisy_metric": round(noisy_metric, 4),
            "drop": round(drop, 4),
            "noise_drop_threshold": thresholds.noise_drop,
        },
    )


def check_c8_subgroup_robustness(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    oof_prob: np.ndarray,
    metric: Metric,
    thresholds: ChecksConfig,
) -> CheckResult:
    """C8: Categorical columns with <=20 levels, groups >= max(30, 5% of rows)."""
    classes = np.unique(y_dev)
    overall = compute_metric(metric, y_dev, oof_prob, classes=classes)
    min_group_size = max(30, int(0.05 * len(X_dev)))

    eligible_cols = [
        c
        for c in X_dev.columns
        if (not pd.api.types.is_numeric_dtype(X_dev[c])) and X_dev[c].nunique(dropna=True) <= 20
    ]
    group_metrics: dict[str, dict[str, float]] = {}
    worst_metric = overall
    worst_group: str | None = None
    any_group = False

    for col in eligible_cols:
        for val, idx in X_dev.groupby(col, dropna=True).groups.items():
            idx_arr = np.asarray(list(idx), dtype=int)
            if len(idx_arr) < min_group_size or len(np.unique(y_dev[idx_arr])) < 2:
                continue
            any_group = True
            gm = compute_metric(metric, y_dev[idx_arr], oof_prob[idx_arr], classes=classes)
            group_metrics.setdefault(col, {})[str(val)] = round(gm, 4)
            if gm < worst_metric:
                worst_metric = gm
                worst_group = f"{col}={val}"

    if not any_group:
        return CheckResult(
            check_id="C8",
            status="NOT_APPLICABLE",
            evidence={"reason": "No eligible categorical subgroups"},
        )

    failed = worst_metric < overall - thresholds.group_gap
    return CheckResult(
        check_id="C8",
        status="FAIL" if failed else "PASS",
        evidence={
            "overall": round(overall, 4),
            "worst_metric": round(worst_metric, 4),
            "worst_group": worst_group,
            "group_gap_threshold": thresholds.group_gap,
            "groups": group_metrics,
        },
    )


def check_c9_constraints(
    latency_p95_ms: float | None,
    model_size_mb: float | None,
    max_latency_ms: float | None,
    max_model_mb: float | None,
) -> CheckResult:
    """C9: Latency p95 and model size vs client limits."""
    if max_latency_ms is None and max_model_mb is None:
        return CheckResult(
            check_id="C9",
            status="NOT_APPLICABLE",
            evidence={"reason": "No latency or size limits specified"},
        )

    violations: list[str] = []
    if max_latency_ms is not None:
        if latency_p95_ms is None or latency_p95_ms > max_latency_ms:
            violations.append(f"latency_p95_ms={latency_p95_ms} > {max_latency_ms}")
    if max_model_mb is not None:
        if model_size_mb is None or model_size_mb > max_model_mb:
            violations.append(f"model_size_mb={model_size_mb} > {max_model_mb}")

    return CheckResult(
        check_id="C9",
        status="FAIL" if violations else "PASS",
        evidence={
            "latency_p95_ms": latency_p95_ms,
            "max_latency_ms": max_latency_ms,
            "model_size_mb": model_size_mb,
            "max_model_mb": max_model_mb,
            "violations": violations,
        },
    )


def run_core_checks(
    X_dev: pd.DataFrame,
    y_dev: np.ndarray,
    cv_splits: list[tuple[list[int], list[int]]],
    oof_prob: np.ndarray,
    model_factory: Callable[[], Pipeline],
    original_metric: float,
    metric: Metric,
    thresholds: ChecksConfig,
    time_column: str | None = None,
    latency_p95_ms: float | None = None,
    model_size_mb: float | None = None,
    max_latency_ms: float | None = None,
    max_model_mb: float | None = None,
    seed: int = 0,
    check_ids: list[str] | None = None,
) -> list[CheckResult]:
    """Run all (or selected) core checks C1-C9; any exception becomes FAIL (Invariant I4)."""
    selected = set(check_ids) if check_ids is not None else {f"C{i}" for i in range(1, 10)}
    runners: dict[str, Callable[[], CheckResult]] = {
        "C1": lambda: check_c1_leakage(X_dev, y_dev, cv_splits, metric, thresholds, seed=seed),
        "C2": lambda: check_c2_reliance(
            X_dev, y_dev, cv_splits, oof_prob, model_factory, metric, thresholds, seed=seed
        ),
        "C3": lambda: check_c3_trivial_baseline(y_dev, oof_prob, metric, thresholds),
        "C4": lambda: check_c4_split_sensitivity(
            X_dev, y_dev, model_factory, metric, thresholds, base_seed=seed, n_folds=len(cv_splits)
        ),
        "C5": lambda: check_c5_reproducibility(
            X_dev, y_dev, cv_splits, model_factory, original_metric, metric, thresholds
        ),
        "C6": lambda: check_c6_covariate_shift(X_dev, time_column, thresholds, seed=seed),
        "C7": lambda: check_c7_noise_robustness(
            X_dev, y_dev, cv_splits, oof_prob, model_factory, metric, thresholds, seed=seed
        ),
        "C8": lambda: check_c8_subgroup_robustness(X_dev, y_dev, oof_prob, metric, thresholds),
        "C9": lambda: check_c9_constraints(latency_p95_ms, model_size_mb, max_latency_ms, max_model_mb),
    }

    results: list[CheckResult] = []
    for cid in [f"C{i}" for i in range(1, 10)]:
        if cid not in selected:
            continue
        try:
            results.append(runners[cid]())
        except Exception as exc:
            results.append(
                CheckResult(
                    check_id=cid,
                    status="FAIL",
                    evidence={"error": str(exc), "reason": "check crashed (Invariant I4)"},
                )
            )
    return results

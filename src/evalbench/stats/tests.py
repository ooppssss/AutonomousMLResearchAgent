"""Statistical tests per EVAL_SPEC 4: Wilson CI, exact McNemar, Wilcoxon, paired bootstrap."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.stats import binomtest, wilcoxon


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float, float]:
    """Return (rate, low, high) Wilson 95% confidence interval."""
    if total == 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z**2) / total
    center = (p + (z**2) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * total)) / total)) / denom
    return round(p, 4), round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_mcnemar_test(a_outcomes: Sequence[bool], b_outcomes: Sequence[bool]) -> float:
    """Exact two-sided McNemar test p-value on paired binary outcomes."""
    n01 = sum(1 for a, b in zip(a_outcomes, b_outcomes) if (not a) and b)
    n10 = sum(1 for a, b in zip(a_outcomes, b_outcomes) if a and (not b))
    n = n01 + n10
    if n == 0:
        return 1.0
    return float(binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided").pvalue)


def wilcoxon_paired_test(a_vals: Sequence[float], b_vals: Sequence[float]) -> float:
    """Wilcoxon signed-rank test p-value for paired continuous values (e.g. inflation gap)."""
    diffs = np.asarray(a_vals, dtype=float) - np.asarray(b_vals, dtype=float)
    if np.allclose(diffs, 0.0):
        return 1.0
    res = wilcoxon(diffs, zero_method="wilcox")
    return float(res.pvalue)


def paired_bootstrap_diff(
    a_vals: Sequence[float],
    b_vals: Sequence[float],
    n_boot: int = 2000,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Paired bootstrap of mean(a - b), returning (mean_diff, ci_low, ci_high)."""
    a_arr = np.asarray(a_vals, dtype=float)
    b_arr = np.asarray(b_vals, dtype=float)
    diffs = a_arr - b_arr
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(diffs[idx]))
    return (
        round(float(np.mean(diffs)), 6),
        round(float(np.quantile(means, 0.025)), 6),
        round(float(np.quantile(means, 0.975)), 6),
    )

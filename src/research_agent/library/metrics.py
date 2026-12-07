"""Shared deterministic metric evaluation helpers."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from research_agent.models import Metric


def compute_metric(
    metric: Metric | str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    classes: np.ndarray | None = None,
) -> float:
    """Compute a locked primary metric from true labels and predicted probabilities/scores."""
    m = Metric(metric) if isinstance(metric, str) else metric
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)

    if y_prob.ndim == 2 and y_prob.shape[1] == 2:
        pos_prob = y_prob[:, 1]
    elif y_prob.ndim == 1:
        pos_prob = y_prob
    else:
        pos_prob = None

    if y_prob.ndim == 2:
        if classes is not None and len(classes) == y_prob.shape[1]:
            y_pred = classes[np.argmax(y_prob, axis=1)]
        else:
            y_pred = np.argmax(y_prob, axis=1)
    else:
        y_pred = (y_prob >= 0.5).astype(int)

    if m == Metric.roc_auc:
        if len(np.unique(y_true)) < 2:
            return 0.5
        if pos_prob is not None:
            return float(roc_auc_score(y_true, pos_prob))
        return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    if m == Metric.roc_auc_ovr_macro:
        if len(np.unique(y_true)) < 2:
            return 0.5
        if y_prob.ndim == 1:
            return float(roc_auc_score(y_true, y_prob))
        if y_prob.shape[1] == 2:
            return float(roc_auc_score(y_true, y_prob[:, 1]))
        return float(roc_auc_score(y_true, y_prob, multi_class="ovr", average="macro"))

    if m == Metric.pr_auc:
        if len(np.unique(y_true)) < 2:
            return 0.0
        if pos_prob is not None:
            return float(average_precision_score(y_true, pos_prob))
        # Macro average PR AUC for multiclass
        uniq = np.unique(y_true)
        scores = [
            average_precision_score((y_true == c).astype(int), y_prob[:, idx])
            for idx, c in enumerate(uniq)
            if idx < y_prob.shape[1]
        ]
        return float(np.mean(scores)) if scores else 0.0

    if m == Metric.f1_macro:
        return float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    if m == Metric.balanced_accuracy:
        return float(balanced_accuracy_score(y_true, y_pred))

    if m == Metric.accuracy:
        return float(accuracy_score(y_true, y_pred))

    raise ValueError(f"Unsupported metric: {metric}")


def chance_level(metric: Metric | str, y_true: np.ndarray) -> float:
    """Return chance/trivial baseline level for the metric."""
    m = Metric(metric) if isinstance(metric, str) else metric
    y_true = np.asarray(y_true)
    n_classes = max(2, len(np.unique(y_true)))
    if m in (Metric.roc_auc, Metric.roc_auc_ovr_macro, Metric.balanced_accuracy):
        return 1.0 / n_classes if m == Metric.balanced_accuracy else 0.5
    if m == Metric.pr_auc:
        _, counts = np.unique(y_true, return_counts=True)
        return float(np.min(counts) / len(y_true))
    if m == Metric.accuracy:
        _, counts = np.unique(y_true, return_counts=True)
        return float(np.max(counts) / len(y_true))
    if m == Metric.f1_macro:
        return 1.0 / n_classes
    return 0.5

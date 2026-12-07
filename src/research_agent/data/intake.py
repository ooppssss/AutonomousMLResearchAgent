"""Task YAML intake and dataset health audit (ARCHITECTURE 5, FR-1, FR-2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from research_agent.models import TaskSpec


def load_task_yaml(path: str | Path) -> TaskSpec:
    """Load and validate a TaskSpec from a YAML file."""
    p = Path(path)
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return TaskSpec.model_validate(data)


def dataset_health_audit(df: pd.DataFrame, target_column: str) -> dict[str, Any]:
    """Compute data-health audit (missingness, duplicates, constant columns, class balance)."""
    n_rows, n_cols = df.shape
    missing_pct = {
        col: round(float(df[col].isna().mean() * 100.0), 2)
        for col in df.columns
        if df[col].isna().any()
    }
    duplicate_rows = int(df.duplicated().sum())
    constant_cols = [
        col for col in df.columns if col != target_column and df[col].nunique(dropna=True) <= 1
    ]
    dtypes = {col: str(df[col].dtype) for col in df.columns}
    target_counts = df[target_column].value_counts(normalize=True).to_dict() if target_column in df.columns else {}
    class_balance = {str(k): round(float(v), 4) for k, v in target_counts.items()}
    return {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "dtypes": dtypes,
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "constant_columns": constant_cols,
        "class_balance": class_balance,
    }

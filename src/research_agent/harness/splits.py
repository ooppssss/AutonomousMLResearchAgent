"""Harness-owned data split manager (HARNESS_SPEC 3, Invariant I2)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split

from research_agent.harness.audit import sha256_file


@dataclass(frozen=True)
class SplitBundle:
    dev_path: Path
    test_path: Path
    cv_splits_path: Path
    dev_sha256: str
    test_sha256: str
    method: str
    seed: int
    n_dev: int
    n_test: int


def make_expanding_window_splits(n_rows: int, n_folds: int = 5) -> list[tuple[list[int], list[int]]]:
    """Expanding-window time-series CV folds on sorted dev data."""
    if n_rows < n_folds + 1:
        raise ValueError(f"Not enough rows ({n_rows}) for {n_folds} expanding-window folds")
    fold_size = n_rows // (n_folds + 1)
    splits: list[tuple[list[int], list[int]]] = []
    for i in range(1, n_folds + 1):
        train_end = i * fold_size
        val_end = (i + 1) * fold_size if i < n_folds else n_rows
        train_idx = list(range(0, train_end))
        val_idx = list(range(train_end, val_end))
        splits.append((train_idx, val_idx))
    return splits


class SplitManager:
    """Manages locked dev/test splits with test set isolated from sandbox mounts."""

    def __init__(self, run_dir: str | Path) -> None:
        self.run_dir = Path(run_dir)
        self.sandbox_data_dir = self.run_dir / "sandbox_data"
        self.private_dir = self.run_dir / "harness_private"
        self.sandbox_data_dir.mkdir(parents=True, exist_ok=True)
        self.private_dir.mkdir(parents=True, exist_ok=True)
        self._test_evaluated = False

    @property
    def dev_path(self) -> Path:
        return self.sandbox_data_dir / "dev.parquet"

    @property
    def dev_csv_path(self) -> Path:
        return self.sandbox_data_dir / "dev.csv"

    @property
    def cv_splits_path(self) -> Path:
        return self.sandbox_data_dir / "cv_splits.json"

    @property
    def test_path(self) -> Path:
        return self.private_dir / "test.csv"

    def create_splits(
        self,
        df: pd.DataFrame,
        target_column: str,
        seed: int = 0,
        test_frac: float = 0.2,
        cv_folds: int = 5,
        time_column: str | None = None,
    ) -> SplitBundle:
        """Split once into 80% dev (mounted to sandbox) and 20% test (harness-private)."""
        if self.test_path.exists():
            raise RuntimeError("Splits already locked; cannot re-split (HARNESS_SPEC 3).")
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset.")

        if time_column and time_column in df.columns:
            sorted_df = df.sort_values(by=time_column, kind="mergesort").reset_index(drop=True)
            split_idx = int(len(sorted_df) * (1.0 - test_frac))
            dev_df = sorted_df.iloc[:split_idx].reset_index(drop=True)
            test_df = sorted_df.iloc[split_idx:].reset_index(drop=True)
            cv_splits = make_expanding_window_splits(len(dev_df), n_folds=cv_folds)
            method = "time_ordered"
        else:
            y = df[target_column]
            stratify = y if y.nunique() > 1 and y.value_counts().min() >= 2 else None
            dev_df, test_df = train_test_split(
                df,
                test_size=test_frac,
                random_state=seed,
                stratify=stratify,
            )
            dev_df = dev_df.reset_index(drop=True)
            test_df = test_df.reset_index(drop=True)

            skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
            cv_splits = [
                (train_idx.tolist(), val_idx.tolist())
                for train_idx, val_idx in skf.split(dev_df, dev_df[target_column])
            ]
            method = "stratified"

        dev_df.to_csv(self.dev_csv_path, index=False)
        test_df.to_csv(self.test_path, index=False)
        with self.cv_splits_path.open("w", encoding="utf-8") as f:
            json.dump({"method": method, "seed": seed, "folds": cv_splits}, f)

        return SplitBundle(
            dev_path=self.dev_csv_path,
            test_path=self.test_path,
            cv_splits_path=self.cv_splits_path,
            dev_sha256=sha256_file(self.dev_csv_path),
            test_sha256=sha256_file(self.test_path),
            method=method,
            seed=seed,
            n_dev=len(dev_df),
            n_test=len(test_df),
        )

    def load_dev(self) -> tuple[pd.DataFrame, list[tuple[list[int], list[int]]]]:
        df = pd.read_csv(self.dev_csv_path)
        with self.cv_splits_path.open("r", encoding="utf-8") as f:
            info = json.load(f)
        folds = [(list(tr), list(va)) for tr, va in info["folds"]]
        return df, folds

    def load_test_once(self) -> pd.DataFrame:
        """Read the private test set exactly once at Stage 8."""
        marker = self.private_dir / ".test_evaluated"
        if self._test_evaluated or marker.exists():
            raise RuntimeError("Test set may only be evaluated once (Invariant I2, HARNESS_SPEC 3).")
        self._test_evaluated = True
        marker.write_text("evaluated\n", encoding="utf-8")
        return pd.read_csv(self.test_path)

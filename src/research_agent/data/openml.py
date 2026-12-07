"""OpenML dataset discovery with license allowlist enforcement (ARCHITECTURE 5, FR-2)."""

from __future__ import annotations

from typing import Any

import pandas as pd


class LicenseRejectedError(ValueError):
    """Raised when an OpenML dataset license is not on the allowlist."""


def fetch_openml_dataset(
    openml_id: int,
    allowed_licenses: list[str] | None = None,
) -> tuple[pd.DataFrame, str, dict[str, Any]]:
    """Fetch a dataset from OpenML and verify its license against allowed_licenses."""
    allow = {lic.lower() for lic in (allowed_licenses or ["CC0", "CC-BY", "public-domain"])}
    try:
        import openml  # type: ignore

        ds = openml.datasets.get_dataset(openml_id, download_data=True)
        lic = (getattr(ds, "licence", None) or "unknown").strip()
        if lic.lower() not in allow and not any(a in lic.lower() for a in allow):
            raise LicenseRejectedError(
                f"OpenML dataset {openml_id} has license '{lic}', not in {sorted(allow)}"
            )
        X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
        df = X.copy()
        target_col = ds.default_target_attribute or "target"
        df[target_col] = y
        meta = {"openml_id": openml_id, "name": ds.name, "license": lic, "target_column": target_col}
        return df, target_col, meta
    except ImportError as exc:
        raise RuntimeError(
            "openml package is not installed; install with `pip install research-agent[openml]` or use client_csv."
        ) from exc

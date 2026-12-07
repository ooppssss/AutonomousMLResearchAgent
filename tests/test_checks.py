"""Tests for HARNESS_SPEC 5: core checks C1-C9 and LLM assertion AST + dry run."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from research_agent.harness.checks.assertions import (
    AssertionValidationError,
    dry_run_assertion,
    validate_assertion_ast,
)
from research_agent.harness.checks.core import (
    check_c1_leakage,
    check_c3_trivial_baseline,
    check_c6_covariate_shift,
    check_c9_constraints,
)
from research_agent.models import CheckSpec, ChecksConfig, Metric


def test_c1_catches_leakage() -> None:
    rng = np.random.default_rng(0)
    y = np.array([0, 1] * 100)
    X = pd.DataFrame({
        "clean": rng.normal(size=200),
        "leaky": y.astype(float),
    })
    splits = [(tr.tolist(), va.tolist()) for tr, va in StratifiedKFold(n_splits=5).split(X, y)]
    res = check_c1_leakage(X, y, splits, Metric.roc_auc, ChecksConfig(), seed=0)
    assert res.status == "FAIL"
    assert "leaky" in res.evidence["flagged_features"]


def test_c3_catches_trivial_majority_on_accuracy() -> None:
    y = np.array([0] * 190 + [1] * 10)  # 95% majority
    oof = np.zeros((200, 2), dtype=float)
    oof[:, 0] = 1.0  # constant majority predictor
    res = check_c3_trivial_baseline(y, oof, Metric.accuracy, ChecksConfig())
    assert res.status == "FAIL"


def test_c6_and_c9_not_applicable_and_fail() -> None:
    X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    c6 = check_c6_covariate_shift(X, time_column=None, thresholds=ChecksConfig())
    assert c6.status == "NOT_APPLICABLE"

    c9_na = check_c9_constraints(None, None, None, None)
    assert c9_na.status == "NOT_APPLICABLE"

    c9_fail = check_c9_constraints(15.0, 2.0, max_latency_ms=10.0, max_model_mb=5.0)
    assert c9_fail.status == "FAIL"


def test_assertion_ast_validation_and_dry_run() -> None:
    bad_codes = [
        "import os\ndef check(ctx): return CheckResult(passed=True)",
        "def check(ctx):\n    open('x', 'w')\n    return CheckResult(passed=True)",
        "def check(ctx):\n    x = ctx.__class__\n    return CheckResult(passed=True)",
    ]
    for code in bad_codes:
        with pytest.raises(AssertionValidationError):
            validate_assertion_ast(code)

    good_code = (
        "import numpy as np\n"
        "def check(ctx):\n"
        "    m = ctx.single_feature_metric(ctx.features[0])\n"
        "    return CheckResult(passed=m < 0.95, evidence={'m': m})\n"
    )
    validate_assertion_ast(good_code)
    spec = CheckSpec(check_id="A1", source="assertion", risk="leak", code=good_code)
    res = dry_run_assertion(spec, ["f0", "f1"], Metric.roc_auc)
    assert res.status in ("PASS", "FAIL")

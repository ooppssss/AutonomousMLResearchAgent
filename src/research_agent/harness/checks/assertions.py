"""LLM-written assertion AST validator, CheckContext, and dry-run harness (HARNESS_SPEC 5.2)."""

from __future__ import annotations

import ast
import math
import statistics
from typing import Any, Callable

import numpy as np
import pandas as pd
import scipy.stats
import sklearn.metrics
import sklearn.model_selection

from research_agent.harness.checks.core import single_feature_cv_metric
from research_agent.library.metrics import compute_metric
from research_agent.models import CheckResult, CheckSpec, Metric

ALLOWED_IMPORTS = frozenset({
    "numpy",
    "pandas",
    "math",
    "statistics",
    "scipy.stats",
    "sklearn.metrics",
    "sklearn.model_selection",
})

FORBIDDEN_MODULES = frozenset({
    "os",
    "sys",
    "subprocess",
    "socket",
    "pathlib",
    "pickle",
    "ctypes",
    "shutil",
})

FORBIDDEN_NAMES = frozenset({
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "globals",
    "locals",
})


class AssertionValidationError(ValueError):
    """Raised when an LLM-written assertion fails AST validation or dry run."""


def validate_assertion_ast(code: str) -> None:
    """Validate assertion Python code per HARNESS_SPEC 5.2."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise AssertionValidationError(f"Syntax error in assertion: {exc}") from exc

    has_check_fn = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "check":
            has_check_fn = True

        elif isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                top = mod.split(".")[0]
                if top in FORBIDDEN_MODULES or mod in FORBIDDEN_MODULES:
                    raise AssertionValidationError(f"Forbidden import: {mod}")
                if mod not in ALLOWED_IMPORTS:
                    raise AssertionValidationError(f"Disallowed import: {mod}")

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            top = mod.split(".")[0]
            if top in FORBIDDEN_MODULES or mod in FORBIDDEN_MODULES:
                raise AssertionValidationError(f"Forbidden import-from: {mod}")
            if mod not in ALLOWED_IMPORTS:
                raise AssertionValidationError(f"Disallowed import-from: {mod}")

        elif isinstance(node, ast.Name):
            if node.id in FORBIDDEN_NAMES:
                raise AssertionValidationError(f"Forbidden name: {node.id}")

        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                raise AssertionValidationError(f"Forbidden dunder attribute: {node.attr}")

    if not has_check_fn:
        raise AssertionValidationError("Assertion must define `def check(ctx):`")


class CheckContext:
    """Read-only context exposed to LLM-written assertions (HARNESS_SPEC 5.2)."""

    def __init__(
        self,
        X_dev: pd.DataFrame,
        y_dev: np.ndarray,
        cv_splits: list[tuple[list[int], list[int]]],
        oof_pred: np.ndarray,
        model_factory: Callable[[], Any],
        metric_name: Metric,
        meta: dict[str, Any],
        task_summary: str,
        seed: int = 0,
    ) -> None:
        self._X_dev = X_dev.copy(deep=True)
        self._y_dev = np.array(y_dev, copy=True)
        self.cv_splits = [(list(tr), list(va)) for tr, va in cv_splits]
        self.oof_pred = np.array(oof_pred, copy=True)
        self.model_factory = model_factory
        self._metric = metric_name
        self.features = list(X_dev.columns)
        self.meta = dict(meta)
        self.task = task_summary
        self._seed = seed

    @property
    def X_dev(self) -> pd.DataFrame:
        return self._X_dev.copy(deep=True)

    @property
    def y_dev(self) -> np.ndarray:
        return np.array(self._y_dev, copy=True)

    def metric(self, y: np.ndarray, pred: np.ndarray) -> float:
        return compute_metric(self._metric, np.asarray(y), np.asarray(pred))

    def single_feature_metric(self, col: str) -> float:
        if col not in self._X_dev.columns:
            raise KeyError(f"Unknown feature: {col}")
        return single_feature_cv_metric(
            self._X_dev[col], self._y_dev, self.cv_splits, self._metric, seed=self._seed
        )

    def permutation_drop(self, col: str) -> float:
        if col not in self._X_dev.columns:
            raise KeyError(f"Unknown feature: {col}")
        rng = np.random.default_rng(self._seed)
        classes = np.unique(self._y_dev)
        base_m = compute_metric(self._metric, self._y_dev, self.oof_pred, classes=classes)
        perm_oof = np.zeros_like(self.oof_pred, dtype=float)
        for tr_idx, va_idx in self.cv_splits:
            est = self.model_factory()
            est.fit(self._X_dev.iloc[tr_idx], self._y_dev[tr_idx])
            X_va = self._X_dev.iloc[va_idx].copy()
            X_va[col] = rng.permutation(X_va[col].to_numpy())
            perm_oof[va_idx] = est.predict_proba(X_va)
        perm_m = compute_metric(self._metric, self._y_dev, perm_oof, classes=classes)
        return float(base_m - perm_m)


class _AssertionResultShim:
    """Accepts CheckResult(passed=..., evidence=...) or CheckResult(check_id=..., status=..., evidence=...)."""

    def __init__(
        self,
        check_id: str = "assertion",
        status: str | None = None,
        passed: bool | None = None,
        evidence: dict[str, Any] | None = None,
    ) -> None:
        if status is not None:
            self.status = status
        elif passed is not None:
            self.status = "PASS" if passed else "FAIL"
        else:
            raise ValueError("CheckResult requires status or passed")
        self.check_id = check_id
        self.evidence = evidence or {}


def execute_assertion(spec: CheckSpec, ctx: CheckContext) -> CheckResult:
    """Execute a validated assertion in a restricted namespace; any crash is FAIL."""
    if not spec.code:
        return CheckResult(check_id=spec.check_id, status="FAIL", evidence={"error": "Missing assertion code"})
    try:
        validate_assertion_ast(spec.code)

        def _safe_import(name: str, globals_: Any = None, locals_: Any = None, fromlist: Any = (), level: int = 0) -> Any:
            if name not in ALLOWED_IMPORTS:
                raise ImportError(f"Import '{name}' is not allowed in assertions")
            return __import__(name, globals_, locals_, fromlist, level)

        safe_builtins = {
            "__import__": _safe_import,
            "abs": abs,
            "all": all,
            "any": any,
            "bool": bool,
            "dict": dict,
            "enumerate": enumerate,
            "float": float,
            "int": int,
            "len": len,
            "list": list,
            "max": max,
            "min": min,
            "range": range,
            "round": round,
            "set": set,
            "sorted": sorted,
            "str": str,
            "sum": sum,
            "tuple": tuple,
            "zip": zip,
        }
        ns: dict[str, Any] = {
            "__builtins__": safe_builtins,
            "CheckResult": _AssertionResultShim,
            "np": np,
            "numpy": np,
            "pd": pd,
            "pandas": pd,
            "math": math,
            "statistics": statistics,
            "scipy": scipy,
            "sklearn": sklearn,
        }
        exec(compile(spec.code, f"<{spec.check_id}>", "exec"), ns, ns)
        raw = ns["check"](ctx)
        if isinstance(raw, CheckResult):
            return CheckResult(check_id=spec.check_id, status=raw.status, evidence=raw.evidence)
        if isinstance(raw, _AssertionResultShim):
            return CheckResult(check_id=spec.check_id, status=raw.status, evidence=raw.evidence)
        raise TypeError(f"Assertion returned invalid type: {type(raw)}")
    except Exception as exc:
        return CheckResult(
            check_id=spec.check_id,
            status="FAIL",
            evidence={"error": str(exc)},
        )


def dry_run_assertion(spec: CheckSpec, feature_names: list[str], metric: Metric) -> CheckResult:
    """Dry run an assertion on a synthetic fixture (HARNESS_SPEC 5.2)."""
    validate_assertion_ast(spec.code or "")
    n = 60
    rng = np.random.default_rng(0)
    data = {col: rng.normal(size=n) for col in feature_names}
    X_syn = pd.DataFrame(data)
    y_syn = np.array([0, 1] * (n // 2))
    oof_syn = np.column_stack([1 - y_syn * 0.6 - 0.2, y_syn * 0.6 + 0.2])
    cv = [(list(range(0, 40)), list(range(40, 60)))]

    from sklearn.linear_model import LogisticRegression

    ctx = CheckContext(
        X_dev=X_syn,
        y_dev=y_syn,
        cv_splits=cv,
        oof_pred=oof_syn,
        model_factory=lambda: LogisticRegression(max_iter=200),
        metric_name=metric,
        meta={"synthetic_dry_run": True},
        task_summary="dry_run",
        seed=0,
    )
    res = execute_assertion(spec, ctx)
    if res.evidence.get("error"):
        raise AssertionValidationError(f"Dry run failed for {spec.check_id}: {res.evidence['error']}")
    return res

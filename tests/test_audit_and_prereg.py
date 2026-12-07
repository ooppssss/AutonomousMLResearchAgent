"""Tests for HARNESS_SPEC 1 (audit), 2 (preregistration), and 3 (splits)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research_agent.harness.audit import AuditLogger, rebuild_index, verify_chain
from research_agent.harness.prereg import PreregistrationRegistry, ProtocolLockError
from research_agent.harness.splits import SplitManager
from research_agent.models import CheckSpec, Deployment, Metric, ModelSpace, PreprocessSpec, Protocol, TaskSpec


def test_audit_chain_and_tamper_detection(tmp_path: Path) -> None:
    audit = AuditLogger(tmp_path / "run1")
    audit.append(1, "harness", "env_profile", {"os": "Windows"})
    audit.append(1, "agent:intake", "intake", {"task_id": "t1"})
    audit.append(4, "harness", "protocol_lock", {"delta": 0.01})

    ok, errors, count, last_hash = verify_chain(tmp_path / "run1")
    assert ok is True
    assert errors == []
    assert count == 3
    assert len(last_hash) == 64

    # Tamper 1 byte in audit.jsonl -> verify_chain must fail
    raw = (tmp_path / "run1" / "audit.jsonl").read_bytes()
    tampered = raw[:-3] + (b"Z" if raw[-3:-2] != b"Z" else b"Q") + raw[-2:]
    (tmp_path / "run1" / "audit.jsonl").write_bytes(tampered)

    ok2, errors2, _, _ = verify_chain(tmp_path / "run1")
    assert ok2 is False
    assert len(errors2) >= 1


def test_audit_rebuild_index(tmp_path: Path) -> None:
    run_dir = tmp_path / "run2"
    audit = AuditLogger(run_dir)
    audit.append(1, "harness", "env_profile", {"cpu": 4})
    audit.append(2, "agent:literature", "dataset_audit", {"rows": 100})

    # Corrupt SQLite index
    with sqlite3.connect(run_dir / "audit.db") as conn:
        conn.execute("DELETE FROM audit_records WHERE seq = 1")
    ok, _, _, _ = verify_chain(run_dir)
    assert ok is False

    # Rebuild from JSONL
    rebuilt = rebuild_index(run_dir)
    assert rebuilt == 2
    ok2, errors2, _, _ = verify_chain(run_dir)
    assert ok2 is True
    assert errors2 == []


def test_preregistration_immutable_lock(tmp_path: Path) -> None:
    run_dir = tmp_path / "run3"
    audit = AuditLogger(run_dir)
    reg = PreregistrationRegistry(run_dir, audit)

    task = TaskSpec(
        task_id="t1",
        description="test",
        data_source="client_csv",
        csv_path="dummy.csv",
        target_column="target",
        primary_metric=Metric.roc_auc,
        deployment=Deployment(kind="server_cpu"),
        budget_usd=5.0,
    )
    proto = Protocol(
        task=task,
        delta=0.01,
        split={"method": "stratified", "seed": 0, "test_frac": 0.2, "cv_folds": 5},
        permitted_models=[ModelSpace(model_id="logreg", param_ranges={"C": [1.0]})],
        preprocess_limits=PreprocessSpec(),
        checks=[CheckSpec(check_id="C1", source="core", risk="leak")],
        acceptance={"delta": 0.01},
        falsification=["C1 fails"],
        budget_usd=5.0,
        stopping={"alpha": 0.5, "k": 2, "epsilon": 0.005, "lambda_": 0.02, "T_max": 10},
        env_profile_sha256="a" * 64,
        deps_lock_sha256="b" * 64,
    )
    h = reg.lock(proto, baselines={"logreg": 0.75, "constant": 0.5})
    assert len(h) == 64
    assert reg.is_locked is True

    with pytest.raises(ProtocolLockError):
        reg.lock(proto, baselines={"logreg": 0.80})
    with pytest.raises(ProtocolLockError):
        reg.reject_mutation("agent:implementer", "change delta")


def test_splits_isolation_and_single_test_eval(tmp_path: Path) -> None:
    df = pd.DataFrame({
        "f1": np.arange(100, dtype=float),
        "f2": np.random.default_rng(0).normal(size=100),
        "target": [0, 1] * 50,
    })
    sm = SplitManager(tmp_path / "run4")
    bundle = sm.create_splits(df, target_column="target", seed=0, test_frac=0.2, cv_folds=5)
    assert bundle.n_dev == 80
    assert bundle.n_test == 20
    assert sm.sandbox_data_dir in bundle.dev_path.parents
    assert sm.private_dir in bundle.test_path.parents

    dev_df, folds = sm.load_dev()
    assert len(dev_df) == 80
    assert len(folds) == 5

    test_df = sm.load_test_once()
    assert len(test_df) == 20
    with pytest.raises(RuntimeError):
        sm.load_test_once()

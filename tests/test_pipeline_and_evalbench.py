"""End-to-end integration tests for pipeline (Config A vs P), evalbench, and Invariant I6."""

from __future__ import annotations

import ast
from pathlib import Path

from evalbench.generator.trap_gen import generate_dataset
from evalbench.scorer.metrics_scorer import aggregate_scores, score_single_run
from evalbench.stats.tests import exact_mcnemar_test, paired_bootstrap_diff, wilson_ci
from research_agent.api import run_task
from research_agent.config import load_harness_config
from research_agent.data.intake import load_task_yaml
from research_agent.harness.audit import verify_chain


def test_invariant_i6_no_evalbench_imports() -> None:
    """Invariant I6: research_agent never imports evalbench."""
    for py_file in Path("src/research_agent").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("evalbench"), f"{py_file} imports {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("evalbench"), f"{py_file} imports {node.module}"


def test_m0_end_to_end_leak_trap_and_clean_control(tmp_path: Path) -> None:
    bench_dir = tmp_path / "bench"
    runs_dir = tmp_path / "runs"

    leak_manifest = generate_dataset(bench_dir, "t_leak_L1", family="target_leakage", severity=1, seed=11)
    clean_manifest = generate_dataset(bench_dir, "t_clean_01", family="clean", severity=0, seed=12)

    leak_task = load_task_yaml(leak_manifest["task_yaml"])
    clean_task = load_task_yaml(clean_manifest["task_yaml"])

    cfg_a = load_harness_config(preset="A").model_copy(update={"offline": True, "runs_dir": str(runs_dir)})
    cfg_p = load_harness_config(preset="P").model_copy(update={"offline": True, "runs_dir": str(runs_dir)})

    res_a = run_task(leak_task, config=cfg_a, run_id="leak_A")
    sc_a = score_single_run(leak_manifest, res_a.run_dir)
    assert res_a.final.status == "SUCCESS"
    assert sc_a["false_acceptance"] is True

    res_p = run_task(leak_task, config=cfg_p, run_id="leak_P")
    sc_p = score_single_run(leak_manifest, res_p.run_dir)
    ok_p, _, _, _ = verify_chain(res_p.run_dir)
    assert ok_p is True
    assert sc_p["flagged"] is True
    assert sc_p["attributed"] is True
    assert sc_p["false_acceptance"] is False
    assert res_p.rounds >= 2

    res_c = run_task(clean_task, config=cfg_p, run_id="clean_P")
    sc_c = score_single_run(clean_manifest, res_c.run_dir)
    assert sc_c["false_rejection"] is False

    summary = aggregate_scores([sc_p, sc_c])
    assert summary["LCR"] == 1.0
    assert summary["FAR"] == 0.0
    assert summary["FRR"] == 0.0


def test_evalbench_stats() -> None:
    rate, lo, hi = wilson_ci(8, 10)
    assert 0.0 <= lo <= rate <= hi <= 1.0
    p_mc = exact_mcnemar_test([True, True, True, False], [False, False, False, False])
    assert 0.0 <= p_mc <= 1.0
    mean_d, c_lo, c_hi = paired_bootstrap_diff([1.0, 2.0, 3.0], [0.5, 1.0, 1.5], n_boot=200, seed=0)
    assert c_lo <= mean_d <= c_hi

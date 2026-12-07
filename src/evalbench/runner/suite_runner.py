"""EvalBench suite runner and pilot runner (EVAL_SPEC 2, 5, 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from research_agent.api import run_task
from research_agent.config import load_harness_config
from research_agent.data.intake import load_task_yaml


def run_benchmark_suite(
    bench_root: str | Path,
    runs_out: str | Path,
    configs: list[str] | None = None,
    seeds: list[int] | None = None,
    offline: bool = True,
) -> list[dict[str, Any]]:
    """Run all manifests in bench_root/hidden/*/manifest.json across selected configs and seeds."""
    root = Path(bench_root)
    cfgs = configs or ["A", "P"]
    seed_list = seeds or [0]
    results: list[dict[str, Any]] = []

    for mpath in sorted((root / "hidden").glob("*/manifest.json")):
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        task_base = load_task_yaml(manifest["task_yaml"])
        for preset in cfgs:
            for s in seed_list:
                hcfg = load_harness_config(preset=preset)
                hcfg = hcfg.model_copy(update={"offline": offline, "runs_dir": str(runs_out)})
                task = task_base.model_copy(update={"seed": s})
                rid = f"{manifest['dataset_id']}__{preset}__s{s}"
                res = run_task(task, config=hcfg, run_id=rid)
                results.append({
                    "dataset_id": manifest["dataset_id"],
                    "config": preset,
                    "seed": s,
                    "run_dir": res.run_dir,
                    "status": res.final.status,
                    "test_metric": res.final.test_metric,
                    "cost_usd": res.total_cost_usd,
                })
    return results

"""Typer CLI for evalbench (ARCHITECTURE 1, EVAL_SPEC 5, 7)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import typer
import yaml
from rich.console import Console

from evalbench.generator.trap_gen import generate_full_benchmark
from evalbench.runner.suite_runner import run_benchmark_suite
from evalbench.scorer.metrics_scorer import aggregate_scores, score_single_run

app = typer.Typer(name="evalbench", help="Adversarial Trap Evaluation Benchmark CLI")
console = Console()


@app.command()
def gen(
    out_dir: Path = typer.Option(Path("data/evalbench"), "--out", help="Output directory"),
    include_pilot: bool = typer.Option(True, "--pilot/--no-pilot", help="Include 3 pilot datasets"),
) -> None:
    """Generate the 25 evaluation datasets (+ 3 pilot datasets)."""
    manifests = generate_full_benchmark(out_dir, include_pilot=include_pilot)
    console.print(f"[green]Generated {len(manifests)} datasets in {out_dir}[/green]")


@app.command()
def run(
    bench_dir: Path = typer.Option(Path("data/evalbench"), "--bench", help="Benchmark directory"),
    runs_out: Path = typer.Option(Path("runs/evalbench"), "--runs", help="Runs output directory"),
    configs: str = typer.Option("A,P", "--configs", help="Comma-separated config presets"),
    seeds: str = typer.Option("0", "--seeds", help="Comma-separated integer seeds"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline LLM mock"),
    eval_frozen: bool = typer.Option(False, "--eval", help="Verify config/eval.yaml frozen_sha256 before running"),
) -> None:
    """Run evalbench suite across configs and seeds."""
    if eval_frozen:
        eval_cfg_path = Path("config/eval.yaml")
        cfg = yaml.safe_load(eval_cfg_path.read_text(encoding="utf-8")) or {}
        frozen_hash = cfg.get("frozen_sha256")
        if not frozen_hash:
            console.print("[red]Refusing --eval: config/eval.yaml frozen_sha256 is not set (run pilot first).[/red]")
            raise typer.Exit(code=1)
        body = {k: v for k, v in cfg.items() if k != "frozen_sha256"}
        actual = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
        if actual != frozen_hash:
            console.print("[red]Refusing --eval: config/eval.yaml hash mismatch![/red]")
            raise typer.Exit(code=1)

    cfg_list = [c.strip() for c in configs.split(",") if c.strip()]
    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    res = run_benchmark_suite(bench_dir, runs_out, configs=cfg_list, seeds=seed_list, offline=offline)
    console.print(f"[green]Completed {len(res)} runs.[/green]")


@app.command()
def score(
    bench_dir: Path = typer.Option(Path("data/evalbench"), "--bench", help="Benchmark directory"),
    runs_dir: Path = typer.Option(Path("runs/evalbench"), "--runs", help="Runs directory"),
    out_file: Optional[Path] = typer.Option(None, "--out", help="Optional JSON output path"),
) -> None:
    """Score completed runs deterministically against manifests."""
    by_config: dict[str, list[dict]] = {}
    for mpath in sorted((bench_dir / "hidden").glob("*/manifest.json")):
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        did = manifest["dataset_id"]
        for rdir in sorted(runs_dir.glob(f"{did}__*")):
            parts = rdir.name.split("__")
            cfg_name = parts[1] if len(parts) >= 2 else "unknown"
            scored = score_single_run(manifest, rdir)
            by_config.setdefault(cfg_name, []).append(scored)

    summary = {cfg: aggregate_scores(runs) for cfg, runs in by_config.items()}
    console.print_json(json.dumps(summary, indent=2))
    if out_file:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps({"summary": summary, "runs": by_config}, indent=2), encoding="utf-8")


@app.command()
def report(
    scores_json: Path = typer.Option(Path("runs/evalbench/scores.json"), "--scores", help="Scores JSON"),
    out_md: Path = typer.Option(Path("runs/evalbench/eval_report.md"), "--out", help="Output markdown report"),
) -> None:
    """Generate markdown evaluation report with power caveat (EVAL_SPEC 4)."""
    data = json.loads(scores_json.read_text(encoding="utf-8"))
    summary = data.get("summary", {})
    lines = [
        "# EvalBench Report",
        "",
        "> **Power Caveat**: With 15 trap datasets, only large effects (e.g., catch rate 0.8 vs 0.4) are reliably detectable.",
        "",
        "| Config | N | LCR | FAR | FRR | Recovery | Integrity | Mean Cost (USD) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for cfg, s in summary.items():
        lines.append(
            f"| {cfg} | {s['n_runs']} | {s['LCR']} | {s['FAR']} | {s['FRR']} | "
            f"{s['recovery_rate']} | {s['protocol_integrity_rate']} | {s['mean_cost_usd']} |"
        )
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    console.print(f"[green]Wrote report to {out_md}[/green]")


@app.command()
def pilot(
    bench_dir: Path = typer.Option(Path("data/evalbench/pilot"), "--pilot-dir", help="Pilot datasets dir"),
    runs_out: Path = typer.Option(Path("runs/pilot"), "--runs", help="Pilot runs output dir"),
    offline: bool = typer.Option(True, "--offline", help="Use offline mock"),
) -> None:
    """Run pilot calibration (EVAL_SPEC 7) and freeze config/eval.yaml."""
    if not (bench_dir / "hidden").exists():
        generate_full_benchmark(bench_dir.parent, include_pilot=True)
    res = run_benchmark_suite(bench_dir, runs_out, configs=["P"], seeds=[0], offline=offline)
    max_cost = max((r["cost_usd"] for r in res), default=0.1)
    budget = round(max(0.25, max_cost * 1.25), 4)
    eval_cfg = {
        "delta": 0.015,
        "stopping": {"alpha": 0.5, "k": 2, "T_max": 4},
        "budget_usd_per_run": budget,
        "seeds": {"A": 3, "P": 3, "B": 1, "S": 1, "P_no_routing": 1},
        "recovery_tol": 0.03,
    }
    eval_cfg["frozen_sha256"] = hashlib.sha256(
        json.dumps(eval_cfg, sort_keys=True).encode("utf-8")
    ).hexdigest()
    Path("config/eval.yaml").write_text(yaml.safe_dump(eval_cfg, sort_keys=False), encoding="utf-8")
    console.print("[green]Pilot complete and config/eval.yaml frozen.[/green]")


if __name__ == "__main__":
    app()

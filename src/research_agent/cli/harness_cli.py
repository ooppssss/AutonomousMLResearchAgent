"""Typer CLI for research-agent (ARCHITECTURE 1, HARNESS_SPEC 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from research_agent.api import run_task
from research_agent.config import load_harness_config
from research_agent.data.env_profile import detect_env_profile
from research_agent.data.intake import load_task_yaml
from research_agent.harness.audit import rebuild_index as do_rebuild_index
from research_agent.harness.audit import verify_chain as do_verify_chain

app = typer.Typer(name="research-agent", help="Task-Driven R&D Harness CLI")
console = Console()


@app.command()
def run(
    task: Path = typer.Option(..., "--task", "-t", exists=True, help="Path to task YAML file"),
    config: str = typer.Option("P", "--config", "-c", help="Config preset: A, B, P, S, P-no-routing"),
    harness_yaml: Optional[Path] = typer.Option(None, "--harness-yaml", help="Optional harness.yaml path"),
    offline: bool = typer.Option(False, "--offline", help="Use deterministic offline LLM mock"),
    runs_dir: str = typer.Option("runs", "--runs-dir", help="Output runs directory"),
    run_id: Optional[str] = typer.Option(None, "--run-id", help="Optional explicit run ID"),
) -> None:
    """Run the 9-stage R&D harness on a task YAML."""
    task_spec = load_task_yaml(task)
    cfg = load_harness_config(path=harness_yaml, preset=config)
    cfg = cfg.model_copy(update={"offline": offline, "runs_dir": runs_dir})

    def _interactive_prompt(stage: int, msg: str) -> bool:
        return typer.confirm(f"[Stage {stage}] {msg}", default=True)

    cb = _interactive_prompt if task_spec.mode in ("gated", "interactive") else None
    result = run_task(task_spec, config=cfg, run_id=run_id, human_callback=cb)
    console.print(f"[bold green]Run complete:[/bold green] {result.run_dir}")
    console.print(f"Status: [bold]{result.final.status}[/bold] | Stop: {result.final.stop_reason}")
    console.print(f"Dev metric: {result.final.dev_metric} | Test metric: {result.final.test_metric}")
    console.print(f"Total cost: ${result.total_cost_usd:.6f} | Rounds: {result.rounds}")
    console.print(f"Final chain hash: {result.final.final_chain_hash}")


@app.command("verify-chain")
def verify_chain_cmd(
    run_dir: Path = typer.Argument(..., help="Path to run directory (e.g. runs/<id>)"),
) -> None:
    """Verify SHA-256 hash chain and SQLite index for a run."""
    ok, errors, count, final_hash = do_verify_chain(run_dir)
    if ok:
        console.print(f"[bold green]PASS[/bold green]: {count} records verified. Final hash: {final_hash}")
        raise typer.Exit(code=0)
    console.print(f"[bold red]FAIL[/bold red]: {len(errors)} error(s) found:")
    for err in errors:
        console.print(f"  - {err}")
    raise typer.Exit(code=1)


@app.command("rebuild-index")
def rebuild_index_cmd(
    run_dir: Path = typer.Argument(..., help="Path to run directory (e.g. runs/<id>)"),
) -> None:
    """Rebuild audit.db SQLite index from audit.jsonl."""
    count = do_rebuild_index(run_dir)
    console.print(f"Rebuilt SQLite index with {count} records in {run_dir / 'audit.db'}")


@app.command("env-profile")
def env_profile_cmd() -> None:
    """Print auto-detected environment profile."""
    prof = detect_env_profile()
    console.print_json(prof.model_dump_json(indent=2))


if __name__ == "__main__":
    app()

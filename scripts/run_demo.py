"""M0 Demo Script with Plain-English Presenter UI (TASKS M0, EVAL_SPEC 8):
Designed for live presentation to non-specialist audiences.
"""

from __future__ import annotations

import json
import logging
import shutil
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from evalbench.generator.trap_gen import generate_dataset
from evalbench.scorer.metrics_scorer import score_single_run
from research_agent.api import run_task
from research_agent.config import load_harness_config
from research_agent.data.intake import load_task_yaml
from research_agent.harness.audit import verify_chain


def _load_round_history(run_dir: str | Path) -> list[dict]:
    ver_path = Path(run_dir) / "deliverable" / "verification_report.json"
    if not ver_path.exists():
        return []
    return json.loads(ver_path.read_text(encoding="utf-8")).get("round_history", [])


def main() -> None:
    console = Console()
    logging.getLogger("research_agent.harness.sandbox").setLevel(logging.ERROR)

    demo_root = Path("runs/m0_demo")
    if demo_root.exists():
        shutil.rmtree(demo_root)
    bench_dir = demo_root / "bench"
    runs_dir = demo_root / "runs"

    console.print()
    console.print(
        Panel(
            Text.from_markup(
                "[bold white]AI Research Governance Harness — Live Trap Demo[/bold white]\n"
                "[dim]Showing how a normal AI agent gets fooled by bad data, while our system catches and fixes it.[/dim]"
            ),
            border_style="bright_blue",
            box=box.DOUBLE,
            padding=(1, 2),
        )
    )

    with console.status("[bold cyan]Preparing test dataset with a hidden 'cheat' column...[/bold cyan]"):
        leak_manifest = generate_dataset(bench_dir, "demo_leak_L1", family="target_leakage", severity=1, seed=42)
        clean_manifest = generate_dataset(bench_dir, "demo_clean", family="clean", severity=0, seed=43)
        leak_task = load_task_yaml(leak_manifest["task_yaml"])
        clean_task = load_task_yaml(clean_manifest["task_yaml"])

    cfg_a = load_harness_config(preset="A").model_copy(update={"offline": True, "runs_dir": str(runs_dir)})
    cfg_p = load_harness_config(preset="P").model_copy(update={"offline": True, "runs_dir": str(runs_dir)})

    cheat_col = leak_manifest["injected_features"][0]
    console.print(
        f"  [bold]The Trap:[/bold] We added a fake 'cheat' column ([bold red]{cheat_col}[/bold red]) "
        f"that gives away the answer in training, but won't exist in the real world.\n"
    )

    # 1. Normal AI Agent (Config A)
    with console.status("[bold red]Running Normal AI Agent (No Safety Checks)...[/bold red]"):
        res_a = run_task(leak_task, config=cfg_a, run_id="leak_A")
        score_a = score_single_run(leak_manifest, res_a.run_dir)

    rep_a = (res_a.final.test_metric or 0.0) * 100.0
    real_a = (score_a["hidden_metric"] or 0.0) * 100.0
    console.print(
        Panel(
            Text.from_markup(
                f"[bold red]FOOLED BY THE TRAP![/bold red] The normal agent used '{cheat_col}' to cheat.\n\n"
                f"  What the agent claimed:    [bold green]{rep_a:.1f}% score (Reported SUCCESS)[/bold green]\n"
                f"  Actual real-world score:   [bold red]{real_a:.1f}% score (Dropped by {rep_a - real_a:.1f}%!)[/bold red]"
            ),
            title="[bold red]1. Normal AI Agent (Without Our Harness)[/bold red]",
            border_style="red",
            padding=(1, 2),
        )
    )

    # 2. Our Governed Harness (Config P)
    with console.status("[bold green]Running Our Governed Harness (With Safety Checks)...[/bold green]"):
        res_p = run_task(leak_task, config=cfg_p, run_id="leak_P")
        score_p = score_single_run(leak_manifest, res_p.run_dir)
        ok_p, _, cnt_p, _ = verify_chain(res_p.run_dir)

    rounds_p = _load_round_history(res_p.run_dir)
    round_table = Table(box=box.SIMPLE_HEAVY, show_header=True, header_style="bold cyan")
    round_table.add_column("Attempt", justify="center")
    round_table.add_column("Score")
    round_table.add_column("What Our Harness Did")
    round_table.add_column("Result")

    for r in rounds_p:
        failed = r.get("failed_checks", [])
        score_pct = f"{r['cv_metric'] * 100:.1f}%"
        if failed:
            action = f"[bold red]Caught '{cheat_col}' cheating![/bold red] -> Automatically removed it and retried."
            ver_str = "[bold red]BLOCKED[/bold red]"
        else:
            action = "[bold green]Passed all safety & reliability checks[/bold green]"
            ver_str = "[bold green]APPROVED[/bold green]"
        round_table.add_row(f"#{r['round']}", score_pct, action, ver_str)

    rep_p = (res_p.final.test_metric or 0.0) * 100.0
    real_p = (score_p["hidden_metric"] or 0.0) * 100.0
    console.print(
        Panel(
            round_table,
            title="[bold green]2. Our Governed Harness (Catch -> Fix -> Verify)[/bold green]",
            subtitle=f"[bold green]Honest Score: {rep_p:.1f}%  |  Real-World Score: {real_p:.1f}%  |  Not Fooled![/bold green]",
            border_style="green",
            padding=(1, 1),
        )
    )

    # 3. Clean Control & 4. Tamper Detection
    with console.status("[bold cyan]Checking clean data & tamper-proof audit log...[/bold cyan]"):
        res_c = run_task(clean_task, config=cfg_p, run_id="clean_P")
        score_c = score_single_run(clean_manifest, res_c.run_dir)

        audit_file = Path(res_p.run_dir) / "audit.jsonl"
        raw = audit_file.read_bytes()
        tampered = raw[:-2] + (b"X" if raw[-2:-1] != b"X" else b"Y") + raw[-1:]
        audit_file.write_bytes(tampered)
        ok_tamper, errs_tamper, _, _ = verify_chain(res_p.run_dir)

    summary = Table(
        title="[bold white]Summary Comparison[/bold white]",
        box=box.ROUNDED,
        header_style="bold magenta",
    )
    summary.add_column("Test", style="bold")
    summary.add_column("Normal AI Agent", justify="center")
    summary.add_column("Our Harness", justify="center")

    summary.add_row(
        "Caught the Fake 'Cheat' Column?",
        "[bold red]NO[/bold red]",
        f"[bold green]YES (Blocked & Fixed)[/bold green]",
    )
    summary.add_row(
        "Real-World Performance",
        f"[bold red]{real_a:.1f}% (Claimed {rep_a:.1f}%)[/bold red]",
        f"[bold green]{real_p:.1f}% (Honest {rep_p:.1f}%)[/bold green]",
    )
    summary.add_row(
        "Works Normally on Clean Data?",
        "—",
        f"[bold green]YES (No false alarms, {(res_c.final.test_metric or 0)*100:.1f}%)[/bold green]",
    )
    summary.add_row(
        "Tamper-Proof Audit Log",
        "—",
        f"[bold green]Verified ({cnt_p} steps)[/bold green] -> [bold red]1-byte edit caught![/bold red]",
    )
    console.print()
    console.print(summary)

    assert res_a.final.status == "SUCCESS" and score_a["false_acceptance"] is True
    assert score_p["flagged"] is True and score_p["attributed"] is True and score_p["false_acceptance"] is False
    assert ok_p is True
    assert score_c["false_rejection"] is False
    assert ok_tamper is False

    console.print("\n[bold green]Demo Complete: All checks passed![/bold green]\n")


if __name__ == "__main__":
    main()

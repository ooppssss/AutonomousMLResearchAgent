"""Public API for research_agent (ARCHITECTURE 1)."""

from __future__ import annotations

from typing import Callable

from research_agent.config import load_harness_config
from research_agent.graph.pipeline import run_pipeline
from research_agent.models import HarnessConfig, RunResult, TaskSpec


def run_task(
    task: TaskSpec,
    config: HarnessConfig | None = None,
    run_id: str | None = None,
    human_callback: Callable[[int, str], bool] | None = None,
) -> RunResult:
    """Run a task end-to-end through the 9-stage R&D harness."""
    cfg = config or load_harness_config()
    return run_pipeline(task=task, config=cfg, run_id=run_id, human_callback=human_callback)

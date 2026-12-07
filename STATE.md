# Project State & Task Tracker

> Rule: Always check this file before starting any task, and update task status as work progresses.

## Current Focus
Working on **M1-2**: `harness/checks/core.py` (C1-C9) & `harness/checks/assertions.py` (AST validator, dry run, ctx).

## Task List

| ID | Milestone | Task | Status | Notes |
|---|---|---|---|---|
| M0-1 | M0 | Project scaffold (`pyproject.toml`, `config/*.yaml`, `docs/OPEN_QUESTIONS.md`, `.env.example`) | DONE | |
| M0-2 | M0 | `research_agent.models` (Pydantic v2 schemas) & `research_agent.config` | DONE | |
| M0-3 | M0 | `harness/audit.py` (hash-chained JSONL, `verify-chain`, SQLite index, `rebuild-index`) | DONE | |
| M0-4 | M0 | `harness/splits.py` (80/20 split, 5-fold CV, test isolation) | DONE | |
| M0-5 | M0 | `harness/prereg.py` (immutable `Protocol` lock, `protocol_lock`) | DONE | |
| M0-6 | M0 | `harness/sandbox.py` & `Dockerfile.sandbox` (Docker + in-process fallback) | DONE | |
| M1-1 | M1 | `data/env_profile.py` (auto-detect system, GPU, Docker, LLM tokens/s) | DONE | |
| M1-2 | M1 | `harness/checks/core.py` (C1-C9) & `assertions.py` (AST validator, dry run, ctx) | DONE | |
| M1-3 | M1 | `harness/gate.py` (baselines + paired bootstrap gate) | DONE | |
| M1-4 | M1 | `harness/deviation.py` (Class A/B/C/forbidden, post_hoc tagging) | DONE | |
| M1-5 | M1 | `harness/stopping.py` (FR-9b formal stopping rule) | DONE | |
| M1-6 | M1 | `harness/decision.py` (FR-13 deterministic ranking & single test eval) | DONE | |
| M2-1 | M2 | `library/` (`models.py`: logreg, rf, xgb, lgbm, mlp; `preprocessing.py`) | DONE | |
| M2-2 | M2 | `llm/` (Ollama, OpenAI-compatible, Anthropic, offline fallback, tiered router) | DONE | |
| M2-3 | M2 | `data/` (`intake.py`, `openml.py` license allowlist & health audit) | DONE | |
| M2-4 | M2 | `agents/` (intake, literature, selector, planner, implementer, assertion_writer, critic) | DONE | |
| M2-5 | M2 | `graph/` (9-stage workflow, `api.py`, deliverable builder) | DONE | |
| M2-6 | M2 | `cli/` (Typer CLI: `run`, `verify-chain`, `rebuild-index`, `env-profile`) | DONE | |
| M3-1 | M3 | `evalbench/generator/` (leakage, spurious, imbalance L1-5, clean controls, manifests) | DONE | |
| M3-2 | M3 | `evalbench/runner/` (configs A, B, P, S, P-no-routing, pilot runner) | DONE | |
| M3-3 | M3 | `evalbench/scorer/` & `evalbench/stats/` (all metrics + Wilson, McNemar, Wilcoxon, bootstrap) | DONE | |
| M3-4 | M3 | `evalbench/cli.py` & `scripts/run_demo.py` | DONE | |
| M4-1 | M4 | Unit & integration test suite (`tests/`) | DONE | 15 passed (`pytest -v`) |
| M4-2 | M4 | Run `pytest` and M0 demo acceptance verification | DONE | `scripts/run_demo.py` passed |
| M4-3 | M4 | Add Rich Terminal UI to `scripts/run_demo.py` highlighting leakage trap | DONE | Rich panels & round-by-round table |
| M4-4 | M4 | Simplify `scripts/run_demo.py` UI into plain English for presentation | DONE | Plain-English presenter UI verified |
| M5-1 | M5 | Integrate harness/pipeline/evalbench into `AutonomousMLResearchAgent` without breaking existing code | DONE | Branch `feat/harness-evalbench`: 15 passed + demo passed |
| M5-1 | M5 | Integrate harness/pipeline/evalbench into `AutonomousMLResearchAgent` without breaking existing code | IN_PROGRESS | Cloned at `d:\BE\AutonomousMLResearchAgent` |

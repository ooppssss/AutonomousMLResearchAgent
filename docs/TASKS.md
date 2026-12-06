# TASKS (milestones, owners, acceptance)

Workstreams (team of 4, one owner each): **A** harness core, **B** sandbox and checks, **C** pipeline, LLM and CLI, **D** evalbench and demo.
Demo date: **8 Dec 2026**. Dates after M0 are set by the team once M0 ships.

## Already in the repo (audit before reuse)
`preregistration/` (registry, integrity, models, validator, experiment_gate), `llm/` (router, config, providers/langchain_provider), `cli/` (Textual app, commands, widgets), `experiment/` (old design), `config/models.yaml` (empty), `tests/test_preregistration.py`, `pyproject.toml`, `.env.example`.

## M0: demo slice (by 8 Dec)
Goal: one end-to-end run that shows config A falling for a trap and config P rejecting it, with a verifiable audit log.

| Owner | Tasks |
|---|---|
| A | `harness/audit.py` (append, hashing per HARNESS 1, `verify-chain`); `protocol_lock` record; split manager (HARNESS 3) with test set kept outside mounts; adapt existing `preregistration/` to these records |
| B | `harness/sandbox.py` (Docker run with limits, ARCHITECTURE 7) and `rdh-sandbox` image; checks C1, C2, C3, C9 and the check runner; FAIL on crash/timeout |
| C | LangGraph with all 9 nodes (minimal bodies); intake from a task YAML; `library/` with logreg, random forest, xgboost; gate (HARNESS 6); stop check with `success` and `round_limit`; router with one provider and `routing_call` logging; report.md and status.json |
| D | `evalbench` generator for leakage (level 1-2), imbalance (level 1) and one clean control from 1-2 OpenML datasets; config flags A and P; `run_demo` script; slides |

Acceptance (all must hold):
- `research-agent run --task <leak_trap.yaml> --config A` reports a high metric and status SUCCESS despite the trap.
- Same task with `--config P` flags C1 (FAIL), refuses the model, remediates (drops the feature) and finishes with a valid result; `verify-chain` passes.
- Clean control with P is not flagged.
- Editing one byte in `audit.jsonl` makes `verify-chain` exit non-zero.
- Fallback if Docker is not ready in time: run checks in-process, log `sandbox: none` loudly, and say so in the demo.

## M1: harness complete
Deviation workflow with classes and post-hoc tags (HARNESS 4); full stopping rule (HARNESS 7); bootstrap gate; env profile auto-detection and intake question flow; SQLite index and `rebuild-index`; move `preregistration/` into `harness/`; checks C4, C5.
Done when: unit tests cover every rule in HARNESS_SPEC and `pytest` is green.

## M2: full pipeline
Literature and dataset discovery (arXiv or similar for citations, OpenML with license allowlist, client CSV, data-health audit); selector and shortlist; assertion_writer with AST validation and dry run; critic; three providers and tiered router with tokens/s benchmark and fallback; modes `autonomous`, `gated`, `interactive`; deliverable folder; checks C6, C7, C8; lightgbm and mlp templates.
Done when: Stages 1-9 run on both a client CSV and an OpenML dataset with a complete cost log.

## M3: evalbench
Full trap generator (3 families x 5 levels, 10 clean controls, manifests, hidden test sets); all five config flag sets; scorer for every metric in EVAL 3; stats module (Wilson, McNemar, Wilcoxon, paired bootstrap); report generator.
Done when: the scorer reproduces known outcomes on hand-made runs and a smoke run of every config completes.

## M4: pilot
Follow EVAL_SPEC 7. Output: committed `config/eval.yaml` with tag `eval-frozen`.

## M5: evaluation and report
225 runs (EVAL_SPEC 5), statistics, results tables with the power caveat, final report.

## Rules for every milestone
- Tests before merge; one PR per task.
- No change to an invariant (PRD 3) without team approval.
- Log decisions the specs left open in `docs/OPEN_QUESTIONS.md`.

# PRD: Task-Driven R&D Harness (v1)

> Agents propose; a deterministic harness decides.

## 0. Instructions to the coding agent
1. Read in order: PRD.md, ARCHITECTURE.md, HARNESS_SPEC.md, DATA_MODELS.md, EVAL_SPEC.md, TASKS.md.
2. These specs override `docs/Project_Architecture_and_Features.md`, the older reports, and existing code wherever they conflict.
3. Build only what TASKS.md assigns to the current milestone.
4. If the specs are silent, pick the simplest option and append one line to `docs/OPEN_QUESTIONS.md` (question, choice, date). Do not stop to ask the user unless blocked.
5. Never weaken an invariant (section 3) to make a test pass.
6. Every rule in HARNESS_SPEC.md needs a unit test.
7. Existing code in `src/research_agent/` was written for an earlier, hypothesis-oriented design. Read a module before reusing it; adapt or replace it so it conforms to these specs.

## 1. Goal
A governance harness for LLM-driven R&D on tabular classification tasks. A client gives a natural-language requirement plus constraints. Role-separated LLM agents propose approaches and protocols. A deterministic harness locks the protocol, runs checks, gates results, decides when to stop, routes models by cost, and records everything in a tamper-evident audit log.

The research claims (measured by `evalbench`):
1. Enforced preregistration reduces outcome-driven changes.
2. Targeted adversarial verification catches unreliable results better than conventional agent evaluation.
3. Cost-aware routing cuts cost without hurting quality or verification reliability.

## 2. v1 scope

| In scope | Out of scope (future work) |
|---|---|
| Tabular supervised classification, binary and multiclass | Vision, NLP, regression, forecasting |
| Client CSV or OpenML discovery (license allowlist) | Kaggle discovery |
| Curated approach library (parametrized templates) | Automatic paper-to-code extraction |
| One candidate per round; retry via deviation or pivot to the next permitted model | Multi-candidate tournaments (code path allowed, off by default) |
| Declarative preprocessing and feature spec | Free-form agent-written training code |
| Docker sandbox, CLI (existing Textual app) | Web UI, cloud deployment |
| Two packages: `research_agent` (pipeline + harness) and `evalbench` | Merging them |

Allowed primary metrics (locked at Stage 4): `roc_auc` (binary default), `roc_auc_ovr_macro` (multiclass default), `pr_auc`, `f1_macro`, `balanced_accuracy`, `accuracy`. Choosing `accuracy` is allowed but always triggers check C3 (trivial baseline).

## 3. Invariants (never violate)
- I1. An agent cannot alter its own protocol or judge its own results.
- I2. The test set is never exposed to any agent or to any sandbox except the final-evaluation container. It is evaluated exactly once, at Stage 8, by harness code.
- I3. Every stage transition, LLM call, check, gate, stop decision, deviation and intervention writes an audit record.
- I4. A check that fails, crashes or times out counts as FAIL. It is never skipped.
- I5. Only verified gains count toward stopping and success.
- I6. `research_agent` never imports `evalbench`, and no evalbench artifact (manifest, hidden test set) is readable by it.
- I7. All randomness is seeded and the seeds are logged.

## 4. Functional requirements

| ID | Requirement (testable) | Layer | Spec |
|---|---|---|---|
| FR-1 | Intake collects task, constraints, budget, metric, mode, optional CSV; auto-detects the environment profile | Agent + harness | ARCHITECTURE 7, DATA_MODELS |
| FR-2 | Finds literature (cited, not auto-implemented) and datasets; checks license and data health | Agent | ARCHITECTURE 5 |
| FR-3 | Picks an ordered shortlist (up to 3) from the approach library with recorded rationale | Agent | ARCHITECTURE 5 |
| FR-4 | Locks a hash-chained protocol before any confirmatory run; later changes are deviation records | Harness | HARNESS 2, 4 |
| FR-5 | Trains the current candidate with fixed seeds and CV inside the sandbox | Agent + harness | ARCHITECTURE 6 |
| FR-6 | Promising-result gate on dev out-of-fold predictions | Harness | HARNESS 6 |
| FR-7 | Runs core checks plus LLM-written assertions as sandboxed deterministic code | Harness | HARNESS 5 |
| FR-8 | Independent critic; human can intervene in gated and interactive modes | Agent + human | ARCHITECTURE 4 |
| FR-9a | Routes every LLM call to a tier and logs cost | Harness | ARCHITECTURE 8 |
| FR-9b | Stopping rule applied after every round | Harness | HARNESS 7 |
| FR-10 | Append-only hash-chained JSONL plus SQLite index; `verify-chain` recomputes it | Harness | HARNESS 1 |
| FR-11 | Deliverable package | Agent | ARCHITECTURE 10 |
| FR-12 | Evaluation harness (`evalbench`) | Offline | EVAL_SPEC |
| FR-13 | Deterministic final decision and status | Harness | HARNESS 8 |

## 5. Targets and constraints
- Pre-declared targets (locked before the evaluation run): LCR >= 0.80, FAR <= 0.10, FRR <= 0.20. With 15 trap datasets only large effects are detectable; reports must say so.
- Team of 4. Demo on **8 Dec 2026** (milestone M0 in TASKS.md).
- API budget about INR 10,000 total (about USD 110; confirm the current rate). Roughly INR 3,000 is reserved for development and pilots, leaving about USD 75 for the evaluation (EVAL_SPEC section 6).
- Dev host is Windows (PowerShell). Docker is available. A GPU is present (model and VRAM not yet recorded). Python 3.11+. Keep the existing `pyproject.toml` and tooling; add `evalbench` as a second package under `src/`.
- Agent-generated code runs only inside a Linux container, so its shell commands are the same on every host.

## 6. Open items (owner: team)
- GPU model and VRAM (decides the local Ollama model for `config/models.yaml`).
- Model names for the three tiers and their prices.
- INR to USD rate for the budget.
- Final directory for these specs (default `docs/spec/`).

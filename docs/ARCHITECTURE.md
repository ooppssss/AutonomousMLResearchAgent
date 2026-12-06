# ARCHITECTURE

## 1. Packages and the import rule
| Package | Contains | May import |
|---|---|---|
| `research_agent` | Pipeline (LangGraph), agents, harness, router, CLI | itself, third-party libs |
| `evalbench` | Trap generator, manifests, hidden test sets, scorer, stats, runner | `research_agent` public API/CLI only |

`research_agent` must never import or read anything from `evalbench`. Public API: `research_agent.api.run_task(task: TaskSpec, config: HarnessConfig) -> RunResult`. CLI entry points: `research-agent run|verify-chain|rebuild-index|env-profile` and `evalbench gen|run|score|report|pilot`.

## 2. Repository layout (target)
```
config/            models.yaml  harness.yaml  eval.yaml
docs/spec/         these files
src/research_agent/
  api.py
  cli/             (existing Textual app, commands, widgets)
  graph/           LangGraph state + nodes (one module per stage)
  agents/          intake, literature, selector, planner, implementer, assertion_writer, critic
  harness/         audit.py prereg.py splits.py deviation.py gate.py stopping.py decision.py sandbox.py
    checks/        core.py (C1..C9)  assertions.py (AST validation, ctx)
  data/            intake.py openml.py env_profile.py
  library/         models.py (approach templates)  preprocessing.py (declarative spec)
  llm/             (existing router/providers, extended)
  preregistration/ (existing; see section 9)
src/evalbench/     generator/ manifests/ runner/ scorer/ stats/ cli.py
tests/
```

## 3. Threat model
- The LLM agent is untrusted. The human operator is trusted.
- Agents are LLM calls that return Pydantic objects. They have no file handles to the registry, audit log, split files or test set. Their only side effects go through the agent tool API (section 6).
- The hash chain is tamper-evident, not tamper-proof: it detects edits after the fact, it does not prevent a root user from rewriting the whole file. State this in the report.
- Agent-influenced code (LLM-written assertions, templates with LLM-chosen parameters) executes only in the Docker sandbox (section 7).

## 4. Agent roles and independence
Roles are separated by context, not by count. Separate LLM contexts are mandatory wherever noted.

| Role | Stage | Output | Rule |
|---|---|---|---|
| intake | 1 | `TaskSpec` | Parses client text; asks only what cannot be auto-detected |
| literature | 2 | cited papers and dataset candidates | Network allowed (harness process) |
| selector | 3 | ordered shortlist (<= 3) from library | |
| planner | 4 | `Protocol` draft | |
| implementer | 5 | `ExperimentPlan` per round | Never sees test data |
| assertion_writer | 4 | `CheckSpec` list | Separate context from implementer |
| critic | 4, 7 | `Critique` (severity, issues) | Separate context; advisory, logged; cannot override the harness |
| human | any (interactive) | approve, reject, redirect | Written as `intervention` records |

With config S (single agent), all roles share one context; everything else is identical.

## 5. Pipeline (LangGraph)
```
intake -> discovery -> selection -> preregistration -> [ experiment -> gate -> verification -> stop_check ]* -> critic_review -> decision -> deliverable
                                                         ^______________ continue ________________|
```
| Stage | Node | Harness action |
|---|---|---|
| 1 | intake | Build `EnvProfile`; validate `TaskSpec` |
| 2 | discovery | License allowlist (CC0, CC-BY, public domain) for OpenML; client CSV always wins; data-health audit (missingness, duplicates, constant columns) |
| 3 | selection | Shortlist must come from the approach library |
| 4 | preregistration | Draft -> critic -> harness validation (schema, allowed metric, assertion AST check and dry run) -> human approval if gated -> split data -> train baseline -> lock (`protocol_lock`) |
| 5 | experiment, gate | Run plan in sandbox (CV on dev set); apply gate |
| 6 | verification | Run core checks and locked assertions in sandbox |
| 5-6 | stop_check | Apply stopping rule; log `stop_decision` |
| 7 | critic_review | Critic reads protocol, round history, check results (never test data) |
| 8 | decision | Evaluate frozen final model on test set once; set status |
| 9 | deliverable | Assemble package; print final chain hash |

Literature is used to justify and select from the library and to set hyperparameter search spaces. Papers are cited in the report, not auto-implemented.

A round is one candidate: the implementer proposes an `ExperimentPlan` (model from `permitted_models`, hyperparameter ranges inside locked ranges, declarative preprocessing). If it fails the gate or verification, the next round remediates (see deviation classes) or pivots to the next model in `permitted_models`.

## 6. Agent tool API (the only way agents affect state)
| Tool | Who | Effect |
|---|---|---|
| `submit_protocol(Protocol)` | planner | Stage 4 only; validated, then locked by the harness |
| `run_experiment(ExperimentPlan)` | implementer | Runs in sandbox; returns dev CV metrics and check summaries, never test data |
| `request_deviation(DeviationRequest)` | any | Harness classifies and decides (HARNESS 4) |
| `get_task()`, `get_env_profile()`, `get_dataset_summary()`, `get_protocol()`, `get_round_history()` | any | Read-only. Dataset summary has schema, dtypes, missingness, class balance, no test rows |

## 7. Sandbox contract and environment profile
Docker image `rdh-sandbox` (python 3.11-slim; numpy, pandas, scikit-learn, xgboost, lightgbm, scipy, joblib).
- `--network none`, read-only root filesystem, tmpfs `/tmp`, non-root user.
- `--cpus`, `--memory`, `--pids-limit` from `harness.yaml`; wall-clock timeouts: experiment 600 s, check 60 s, assertion dry run 10 s.
- Dev data mounted read-only at `/data`; writable `/out` with a size cap. The test split is mounted only in the final-evaluation container, together with the frozen model.
- Timeout, OOM or non-zero exit is reported to the harness as FAIL.
- Latency and size (for C9) are measured here: single-thread CPU, p95 over 1000 single-row predictions after 100 warm-ups; size is the serialized model file.

Environment profile (`env_profile.json`): the harness auto-detects OS, shell, Python version, CPU and RAM, GPU and VRAM (`nvidia-smi`), Docker availability and tokens/s of each configured LLM tier. Intake asks the client only for the deployment target (kind, latency, size limits). The profile is hashed into the protocol lock and injected into every agent prompt.

## 8. Model router
Providers (`llm/providers/`): `OllamaProvider`, `OpenAICompatibleProvider` (vLLM, llama.cpp server, hosted cheap APIs), `AnthropicProvider`; the existing LangChain provider may back them. Tier to provider mapping is in `config/models.yaml`.

| Task type | Tier |
|---|---|
| JSON parsing and repair, log summaries, report formatting | local |
| Literature summarizing, dataset audit narration, approach ranking | light |
| Protocol drafting, assertion writing, remediation planning, critique | frontier |

- Startup benchmark measures tokens/s per tier. If local is below `min_tokens_per_sec`, calls fall back to the next tier up; the fallback is logged.
- Every call writes a `routing_call` record (tier, model, tokens in/out, USD, latency).
- The router refuses a call that would push cumulative cost past budget `B` (stop rule 4).
- Cost = token cost from the price table in config + sandbox CPU-seconds times a fixed rate in config.

## 9. Existing code map (audit before reuse)
| Existing | Plan |
|---|---|
| `preregistration/{registry,integrity,models,validator,experiment_gate}.py` | Keep in place for M0. Align to HARNESS 1-3; move into `harness/` in M1 |
| `llm/{router,config,models}.py`, `providers/langchain_provider.py` | Extend to the three providers and tiers; load `config/models.yaml` (currently empty) |
| `cli/` (Textual app, commands, widgets) | Keep; add `run`, `verify-chain`, `env-profile` commands and the three modes |
| `experiment/{generator,runner,specification}.py` | Written for the old design. Replace with `library/` plus sandbox runner |
| `tests/test_preregistration.py` | Keep; extend |

## 10. Modes, ablation flags, deliverable
Modes (per run): `autonomous` (required for evaluation; human gates auto-approve and are logged as such), `gated` (pauses at Stage 4 and Stage 8), `interactive` (pause or redirect at any stage).

Config flags in `harness.yaml`; the audit log is always on:
| Flag | A | B | P | S | P-no-routing |
|---|---|---|---|---|---|
| `lock_protocol` | off | on | on | on | on |
| `verification` | off | off | on | on | on |
| `critic` | off | off | on | on | on |
| `decision_policy` | off | off | on | on | on |
| `routing` | off | off | on | on | off |
| `single_agent` | off | off | off | on | off |

Test-set handling (harness-owned split, evaluated once) is identical in every config, so only the listed features differ.

Deliverable (`runs/<id>/deliverable/`): `report.md`, `model.joblib`, `src/`, `requirements.lock`, `verification_report.json`, `audit.jsonl`, `status.json` (status, stop reason, final chain hash), `LIMITATIONS.md`.

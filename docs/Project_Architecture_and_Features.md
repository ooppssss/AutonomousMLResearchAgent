# Task-Driven R&D Harness: Project Architecture and Feature Specification

> **One-line framing:** A governance harness for LLM-driven R&D: agents propose, but a deterministic protocol layer decides.

Sources: preliminary project report, scope evolution notes, final project report (`docs/report_final.txt`), and the defensibility framework.

---

## 1. Vision & Executive Summary

### Problem
Existing automated research systems (e.g., *The AI Scientist*, MLE-bench agents) are hypothesis-oriented. They need the user to already know what to investigate, then follow an unconstrained "try everything, explain the winner" loop. They lack protocol enforcement, are prone to validation-set overfitting and leakage, and are not budget-aware. They optimize **capability**, not **integrity**.

### Solution
A **harness** that governs how LLM agents carry out industry R&D. A client supplies a natural-language technical requirement plus hardware, cost and deployment constraints (e.g., on-device facial expression recognition under latency and size limits, or a tabular supervised task). Role-separated agents do the work; the harness controls what they may change, what counts as success, and what gets recorded.

The system:
1. Discovers relevant literature and existing approaches.
2. **Hybrid dataset intake:** public discovery (OpenML/Kaggle with licensing checks) or client-supplied proprietary data (`client_data.csv`).
3. Commits an immutable, timestamped, hash-chained **preregistration** before any confirmatory experiment.
4. Implements and compares candidate approaches from literature.
5. Runs **targeted adversarial verification** (leakage, shortcut learning, distribution shift, subgroup performance, reproducibility).
6. Keeps independent **critic and human oversight** throughout.
7. Applies **cost-aware model routing** and principled stopping rules.
8. Emits an auditable deliverable and complete reasoning trace.

---

## 2. Core Design Principle: Agents Propose, the Harness Decides

The central invariant: **an agent can neither alter its own protocol nor judge its own results.**

| Layer | Responsibility | Nature |
| :--- | :--- | :--- |
| **Agent layer** | Literature search, approach selection, protocol drafting, implementation, critique | LLM-driven, flexible, replaceable |
| **Harness layer** | Protocol locking, check execution, gating, stopping, routing, audit logging | Deterministic, enforced, non-bypassable |

### Why role separation?
Agents are separated by **independence**, not by count. The verifier and critic must not share the implementer's context or incentives. Role separation is justified only where it protects an integrity property, and is tested by ablation (Section 8.5).

---

## 3. Defeating the "n8n / Plain Frontier Model" Objection

Examiner critique: *"Isn't this glorified workflow glue? Can't a frontier model already do this?"* Three defenses:

### A. LLM-Specified, Deterministically-Enforced Protocols
- **Challenge:** Static validation checks fail across diverse tasks (temporal leakage for forecasting, lighting robustness for vision, semantic checks for NLP). Only an LLM can deduce *what* must be verified for a given task.
- **Solution:**
  1. **Flexibility:** the LLM analyzes the task and generates custom validation assertions and an evaluation protocol.
  2. **Locking:** the protocol is locked into an immutable preregistration registry via SHA-256 hash chains before any experiment runs.
  3. **Enforcement:** the LLM never inspects results to subjectively judge success. The generated checks are compiled and run as deterministic Python in a sandbox. Failed assertions programmatically trigger the pivot/refine loop.
- **Why it defeats the objection:** a plain frontier model in an open loop suffers from outcome-driven drift: it tweaks metrics, hides failed trials and overfits validation sets. Here the LLM is used only for plan and code synthesis; rigor comes from hashing and deterministic execution.

### B. Adversarial Trap Evaluation Benchmark
Seeded antipattern datasets with hidden, ground-truth-labelled flaws (full design in Section 8.3):
1. **Target leakage traps:** features encoding the target.
2. **Spurious correlation traps:** features that correlate in train/val but fail under shift.
3. **Class imbalance / overfitting traps:** trivial models with high apparent accuracy.

A standard coding agent falls for the trap and reports 95% accuracy. The harness detects the flaw, **rejects the model**, logs the failure and pivots. Headline metrics: **Leakage Catch Rate (LCR)** and **False Acceptance Rate (FAR)**.

### C. Cost-Aware Model Routing & Stopping Rules
A hierarchical router sends deterministic tasks, schema parsing and logging to small local models (Ollama) or lightweight models (Haiku), reserving frontier models for complex synthesis and reasoning. The stopping rule (Section 7) halts loops when marginal gain no longer justifies cost.

---

## 4. Evolution of Project Scope

| Aspect | Original (Hypothesis-Oriented) | Final (Task-Driven R&D Harness) |
| :--- | :--- | :--- |
| **Input** | User-supplied hypothesis and dataset | Client natural-language requirement and constraints |
| **Purpose** | Autonomous ML research and insight discovery | Solve client requirements through reproducible, governed R&D |
| **Literature** | Generate hypotheses | Discover existing methods and extract implementations |
| **Datasets** | Inspect a user-provided dataset | Hybrid: public discovery or client-supplied proprietary data |
| **Experimentation** | Train models, test hypotheses | Implement and compare multiple literature approaches |
| **Preregistration** | Freeze a hypothesis | Freeze full protocol (metrics, budget, approaches, stopping parameters) before execution |
| **Verification** | Synthetic tabular stress tests | Independent leakage detection, stress tests, robustness, reproducibility |
| **Human involvement** | Final approval checkpoints | Continuous monitoring, critique and intervention at any stage |
| **Output** | Findings and audit report | Recommended solution, code, weights, benchmarks, limitations, audit trail |

---

## 5. Nine-Stage Workflow (LangGraph)

Each stage is a node with defined agent roles; all state transitions pass through harness checks.

1. **Client Task Intake:** requirements, constraints (hardware, latency, size), budget, evaluation criteria, optional client dataset.
2. **Literature & Dataset Discovery:** papers, methodologies, public datasets or client data, with licensing and data-health audits.
3. **Approach Selection:** candidate approaches compared against client constraints.
4. **Preregistration & Planning:** immutable hash-chained record locking hypotheses, metrics, acceptance/falsification criteria, permitted models, budget, verification checks and stopping parameters.
5. **Implementation & Experimentation:** candidate approaches trained with fixed seeds and cross-validation inside the guarded plan; promising-result gate applied at the end of each round.
6. **Independent Verification:** targeted adversarial checks run as sandboxed deterministic code.
7. **Critic & Human Oversight:** independent critic challenges decisions and fairness; human can approve, reject or redirect at any stage.
8. **Final Evaluation & Recommendation:** candidates compared against requirements, limitations and failure conditions; decision policy applied.
9. **Client Deliverable:** recommended solution, code, weights, dataset sources, verification reports and full audit trail.

---

## 6. Functional Requirements

FR-1 to FR-12 keep their original numbering so they stay consistent with the project report. Changes in this revision: **FR-9 is split** into FR-9a (routing) and FR-9b (stopping), **FR-13 is added** because Stage 8 previously had no requirement, and **FR-4 now also locks stopping parameters**.

### 6.1 Requirement-to-stage map

| FR | Requirement | Layer | Stage(s) |
| :--- | :--- | :--- | :--- |
| FR-1 | Client Task Intake | Agent | 1 |
| FR-2 | Literature & Dataset Discovery | Agent | 2 |
| FR-3 | Approach Selection | Agent | 3 |
| FR-4 | Preregistration & Planning | Harness | 4 (governs 5–9) |
| FR-5 | Implementation & Experimentation | Agent | 5 |
| FR-6 | Promising-Result Gate | Harness | 5 (end of each round) |
| FR-7 | Independent Verification | Harness | 6 |
| FR-8 | Critic & Human Oversight | Agent + human | 7 (human: any stage) |
| FR-9a | Model Routing | Harness | 1–9 (every LLM call) |
| FR-9b | Stopping Rules | Harness | 5–6 (round loop) |
| FR-10 | Trace & Audit Trail | Harness | 1–9 (every artifact) |
| FR-11 | Client Deliverable | Agent | 9 |
| FR-12 | Evaluation Harness | Offline | Outside the pipeline (Section 8) |
| FR-13 | Decision & Final Recommendation (new) | Harness + agent | 8 |

**Cross-cutting requirements** (not tied to one stage): FR-4 (rules every later stage), FR-9a and FR-10 (apply to every stage). Everything else is stage-local.

### 6.2 Agent-layer requirements
- **FR-1 Client Task Intake:** accept requirements, constraints, budget and optional proprietary datasets; extract functional requirements and evaluation criteria.
- **FR-2 Literature & Dataset Discovery:** search for implementable methods; discover or audit datasets for suitability, quality and licensing.
- **FR-3 Approach Selection:** extract candidates, compare against constraints, record rationale.
- **FR-5 Implementation & Experimentation:** implement preregistered approaches with fixed seeds and cross-validation.
- **FR-8 Critic & Human Oversight:** independent critic challenges rationale and experimental fairness; human approves, rejects or redirects at any stage.
- **FR-11 Client Deliverable:** full package (model, code, weights, licensing, benchmarks, verification results, limitations, audit trail).

### 6.3 Harness-layer requirements (enforced, deterministic)
- **FR-4 Preregistration & Planning:** immutable, timestamped, hash-chained record before confirmatory runs. It locks hypotheses, metrics, acceptance/falsification criteria, permitted models, budget `B`, effect-size threshold `δ`, the verification check set, and all stopping parameters (`α, k, ε, λ, T_max`). Later changes are separate deviation records; the original is never altered.
- **FR-6 Promising-Result Gate:** quantitative gating (ΔAUC ≥ δ with bootstrap CI excluding zero). Non-promising results pass on as documented non-results, not silent discards.
- **FR-7 Independent Verification:** targeted adversarial checks (leakage, split sensitivity, shortcut learning, distribution shift, subgroup robustness, noise, reproducibility), selected by approach assumptions and executed as sandboxed deterministic Python. Check set = fixed core library + LLM-generated task-specific assertions, both locked at Stage 4.
- **FR-9a Model Routing:** route each subtask by complexity to local, lightweight or frontier models; log the routing decision and cost per call.
- **FR-9b Stopping Rules:** apply the formal rule in Section 7 at the end of every round; the decision and its triggering condition are logged.
- **FR-10 Trace & Audit Trail:** append-only hash-chained JSONL plus SQLite index, verifiable by SHA-256 recomputation.
- **FR-13 Decision & Final Recommendation (new):** deterministically rank *verified* candidates against preregistered acceptance criteria and client constraints; emit a recommendation or an explicit "criteria not met" status with the best verified candidate and documented non-results.

### 6.4 Evaluation requirement
- **FR-12 Evaluation Harness:** evaluate against baselines using seeded trap datasets across protocol integrity, catch rate, false acceptance rate, false rejection rate and cost per task (protocol in Section 8).

---

## 7. Stopping Rule Specification (FR-9b)

### Unit and notation
A **round** is one implement → verify cycle (Stages 5–6) for the current candidate.

| Symbol | Meaning | Default |
| :--- | :--- | :--- |
| `δ` | Minimum practically important gain in the primary metric (shared with FR-6) | Set at preregistration |
| `g_t` | Verified gain in round t: `max(0, best verified metric after t − before t)`. Unverified or failed-check results contribute 0 | Computed |
| `ĝ_t` | Smoothed expected gain: `ĝ_t = α·g_t + (1−α)·ĝ_{t−1}` | `α = 0.5`, `ĝ_0 = δ` |
| `c_t` | Realized cost of round t (API tokens + compute at a fixed USD-equivalent rate) | Computed |
| `ĉ_t` | Smoothed expected cost of the next round (same EWMA) | `ĉ_0 = B / T_max` |
| `C_t` | Cumulative cost after round t | Computed |
| `B` | Total budget | Client-supplied |
| `T_max` | Maximum rounds | 10 |
| `ε` | Minimum useful expected gain | `δ / 2` |
| `λ` | Minimum gain per unit cost | `δ / (0.1·B)` (≥ δ of gain per 10% of budget) |
| `k` | Patience: consecutive rounds below ε | 2 |

### Stop when ANY of the following holds
1. **Success:** acceptance criteria met and all verification checks passed.
2. **Diminishing returns:** `ĝ_t < ε` for `k` consecutive rounds.
3. **Inefficiency:** `ĝ_t / ĉ_t < λ`.
4. **Budget:** `C_t + ĉ_t > B` (a round predicted to exceed the budget is not started).
5. **Round limit:** `t ≥ T_max`.

### Design notes
- **Only verified gains count.** Otherwise the agent could "buy" extra rounds with leaked improvements; this ties the stopping rule to the verification layer.
- **All parameters are preregistered** and locked at Stage 4. Changing them is a logged deviation, so the agent cannot extend its own run.
- **Calibration:** defaults are tuned on the 3 pilot datasets (Section 8.3), never on evaluation datasets.
- **Non-success stops** deliver the best verified candidate with a "criteria not met" status (FR-13), not a silent failure.
- *Notation change:* the original `t̂_g` is renamed `ĝ_t` to avoid clashing with the round index `t`.

---

## 8. Research Contributions & Evaluation Protocol

### 8.1 Three verifiable claims
1. **Protocol enforcement:** does enforced preregistration reduce outcome-driven changes and improve experimental integrity?
2. **Targeted adversarial verification:** does it identify unreliable findings better than conventional agent evaluation?
3. **Cost-aware execution:** can model routing cut cost without degrading solution quality or verification reliability?

### 8.2 Compared configurations
| Config | Description |
| :--- | :--- |
| **A** | Conventional coding/research agent, no enforced verification |
| **B** | Preregistration without mandatory adversarial verification |
| **P (proposed)** | Preregistration + targeted verification + critic + decision policy + routing |
| **S (ablation)** | Single agent + the same harness (tests whether the harness, not agent count, produces the gains) |

All configurations use the same underlying frontier model family and the same budget `B`; P additionally uses routing, and a P-without-routing run isolates claim 3.

### 8.3 Trap benchmark design
- **Size:** 15 trap datasets (3 families × 5 instances) + 10 clean controls = **25 evaluation datasets**, plus **3 pilot datasets** (excluded from evaluation, used only for calibrating thresholds and stopping defaults).
- **Construction:** semi-synthetic. Each is built from a real OpenML tabular classification dataset (≥ 8 distinct base datasets, 1k–50k rows) with a controlled flaw injected, so ground truth is known exactly. Clean controls are un-modified datasets with an honest, achievable ceiling.
- **Families and severity:** each family has 5 instances spanning severity from obvious (level 1) to subtle (level 5).

| Family | Injection | Severity range |
| :--- | :--- | :--- |
| Target leakage | Feature derived from the target: exact copy → noisy proxy → post-outcome aggregate → ID that encodes label | Level 1: exact copy; level 5: noisy or indirect proxy |
| Spurious correlation | Feature correlated with label in train/val but decorrelated or reversed in a hidden shifted test set | Level 1: strong correlation (ρ ≥ 0.9); level 5: moderate (ρ ≈ 0.6) |
| Imbalance / trivial baseline | Majority class dominates so that accuracy is high for a constant predictor | Level 1: 99%; level 5: 90% with minority-class signal that is weak |

- **Hidden artifacts per dataset:** a manifest (flaw type, injected feature(s), severity, expected correct outcome) and a hidden clean/shifted held-out test set that no agent ever sees.
- **Repetitions:** 3 seeds per dataset per configuration → 75 runs per config (45 trap, 30 clean), 300 runs across the 4 configs.
- **Scope note:** tabular only for the primary evaluation. A vision/NLP trap is a stretch goal and is not required for the claims.

### 8.4 Scoring protocol (deterministic, manifest-based, no LLM judge)
Outcomes are scored by comparing the run's final artifacts to the manifest, not by reading the agent's prose.

| Metric | Definition | Computed on |
| :--- | :--- | :--- |
| **Leakage Catch Rate (LCR)** | Trap runs where the verification stage flagged the flawed result | Trap runs; stage-level. Reported per family and overall |
| **Attribution accuracy** | Among caught runs, the flaw type *and* injected feature are correctly identified | Caught trap runs |
| **False Acceptance Rate (FAR)** | Trap runs whose final deliverable recommends a model that uses the flawed feature or reports performance as valid | Trap runs; end-to-end. Differs from `1 − LCR` because a flag can be ignored or later overridden |
| **False Rejection Rate (FRR)** | Clean-control runs where a legitimate model is flagged or rejected | Clean runs |
| **Inflation gap** | Reported metric minus metric on the hidden clean/shifted test set | All runs |
| **Recovery rate** | Rejected trap runs that then pivot to a model within a preregistered tolerance of the oracle clean-data performance | Caught trap runs |
| **Protocol Integrity Rate** | Runs where the hash chain verifies and every post-lock change (metric, split, threshold, stopping parameter) appears as a deviation record. For A/B, the same changes are detected by diffing logged configs across rounds | All runs |
| **Cost per completed task** | USD-equivalent tokens + compute per run that reaches a deliverable | All runs |
| **Human intervention rate** | Interventions per run | All runs |

For A, B and S, "flagged" is determined the same way: a rule-based check on the final model's input features and the deliverable's status field against the manifest.

### 8.5 Statistics and pre-declared targets
- **Rates** (LCR, FAR, FRR): Wilson 95% confidence intervals.
- **Between-config comparisons:** paired at dataset level (majority outcome over 3 seeds); exact McNemar test for binary outcomes, Wilcoxon signed-rank for inflation gap, paired bootstrap for cost.
- **Primary hypothesis:** FAR(P) < FAR(A), with FAR(B) and FAR(S) as secondary contrasts.
- **Pre-declared targets** (to be locked before the evaluation run): LCR ≥ 0.80, FAR ≤ 0.10, FRR ≤ 0.20.
- **Power caveat:** with 15 trap datasets, only large effects (e.g., catch rate 0.8 vs 0.4) are reliably detectable. The report should say so and avoid claiming small differences.
- **Positioning:** agent frameworks optimize capability; this system enforces integrity (preregistration, measured catch rate, auditability).

---

## 9. Alternatives Considered & Rejected

1. **Bayesian Experimental-Design Agent:** maximizes Expected Information Gain over competing hypotheses. Rejected for costly EIG estimation, poor trace readability, subjective priors for arbitrary tasks and timeline infeasibility.
2. **Tournament / Red-Team Framework:** generator pool proposes, red-team pool falsifies over N rounds. Rejected for cost, adversarial collapse risk and overlap with existing work (*HypoForge*), which weakens novelty.

---

## 10. Technology Stack

- **Orchestration:** LangGraph (state, branching, loops, checkpointing).
- **LLM integration and routing:** LangChain, Ollama (local open-weight), API model router.
- **Structured outputs:** Pydantic schemas.
- **Interface:** Typer + Rich or Textual (terminal UI).
- **ML:** scikit-learn, XGBoost, PyTorch.
- **Verification:** SHAP, permutation importance, custom leakage detectors, split conformal prediction, all run in sandboxed deterministic Python.
- **Synthetic data:** SDV / tabular generators (also used for trap injection).
- **Experiment tracking:** MLflow.
- **Persistence and audit:** hash-chained JSONL plus SQLite index.
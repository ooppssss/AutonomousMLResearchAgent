# Task-Driven R&D Agent: Comprehensive Project Architecture and Feature Specification

This document synthesizes the project scope, architecture, core features, and workflow design based on the preliminary project report, scope evolution notes, and final project report (`docs/report_final.txt`).

---

## 1. Project Vision & Executive Summary

The project has evolved from a generic hypothesis-oriented autonomous ML research agent into a specialized **Task-Driven R&D Agent**. 

### The Core Problem Addressed
Existing automated research systems (such as *The AI Scientist* or MLE-bench agents) are hypothesis-oriented: they require the user to already know what to investigate and supply a dataset, following an unconstrained "try everything, explain the winner" linear routine. Furthermore, they lack protocol enforcement, are prone to validation-set overfitting/leakage, and lack budget awareness.

### The Solution: Task-Driven R&D Agent
An industry client provides a high-level natural-language technical requirement along with hardware, cost, and deployment constraints (e.g., building an on-device Facial Expression Recognition model under strict latency and size limits, or solving tabular supervised learning tasks). 

The system autonomously:
1. Discovers relevant literature and existing approaches.
2. Discovers, evaluates, and selects suitable datasets and checks licensing.
3. Commits to an immutable, timestamped, hash-chained experimental protocol (**Preregistration**) before any confirmatory experiment runs.
4. Implements and compares candidate solutions from literature.
5. Performs **targeted adversarial verification** (leakage, shortcut learning, distribution shift, subgroup performance, reproducibility).
6. Maintains continuous **critic and human oversight** throughout the workflow.
7. Executes cost-aware task management via **specialized model routing** and principled stopping rules.
8. Emits a complete, auditable client deliverable and reasoning trace.

---

## 2. Evolution of Project Scope

| Aspect | Original Direction (Hypothesis-Oriented) | Final Direction (Task-Driven R&D Agent) |
| :--- | :--- | :--- |
| **Input** | User-supplied research hypothesis & dataset | Client-provided natural language technical requirement & constraints |
| **Primary Purpose** | Conduct autonomous ML research & discover insights | Solve industry client technical requirements through reproducible R&D |
| **Literature** | Generate research hypotheses | Discover existing papers, methods, and extract implementations |
| **Datasets** | Inspect a user-provided dataset | Discover, evaluate, and select suitable public datasets (with licensing checks) |
| **Experimentation** | Train models & test hypotheses | Implement multiple approaches from literature and compare them |
| **Preregistration** | Freeze a generated hypothesis | Freeze the complete experimental protocol (metrics, budget, approaches) before execution |
| **Verification** | Synthetic tabular data stress-testing | Independent leakage detection, targeted stress tests, robustness, and reproducibility |
| **Human Involvement** | Approval checkpoints at final stages | Continuous monitoring, critique, and intervention at any critical stage |
| **Output** | Research findings & audit report | Recommended solution, executable code, model weights, benchmarks, limitations, and audit trail |

---

## 3. The Nine-Stage Workflow

The system operates through a structured 9-stage pipeline managed by LangGraph:

1. **Client Task Intake**: Accepts requirements, constraints (hardware, latency, model size), cost budget, and evaluation criteria.
2. **Literature & Dataset Discovery**: Searches papers, extracts methodologies, discovers public datasets, and verifies licensing/access restrictions.
3. **Approach Selection**: Identifies candidate approaches from literature and compares their suitability against client constraints.
4. **Preregistration & Planning**: Commits an immutable, hash-chained runtime record locking hypotheses, primary/secondary metrics, acceptance/falsification criteria, permitted models, and budget.
5. **Implementation & Experimentation**: Implements and trains candidate approaches using fixed seeds and cross-validation within the guarded plan.
6. **Independent Verification**: Applies targeted adversarial checks (data leakage, split sensitivity, shortcut learning, distribution shift, subgroup evaluation, noise, and reproducibility).
7. **Critic & Human Oversight**: Independent critic challenges decisions, experimental fairness, and conclusions; human reviewer can approve, reject, or redirect at *any* stage.
8. **Final Evaluation & Recommendation**: Compares candidate solutions against requirements, evaluating performance vs constraints, limitations, and failure conditions.
9. **Client Deliverable**: Outputs the recommended solution, executable code, weights, dataset sources, verification reports, and complete audit trail.

---

## 4. Functional & System Requirements (FR-1 to FR-12)

- **FR-1 (Client Task Intake)**: Accept technical requirements and constraints; extract functional requirements, performance expectations, hardware/cost constraints, and evaluation criteria.
- **FR-2 (Literature & Dataset Discovery)**: Search literature for implementable methods; discover public datasets; evaluate suitability, quality, and licensing; flag restricted datasets.
- **FR-3 (Approach Selection)**: Extract candidate approaches; compare against client constraints; record selection rationale.
- **FR-4 (Preregistration & Planning)**: Commit an immutable, timestamped, hash-chained preregistration record before confirmatory runs. Subsequent changes are recorded as separate deviation records; original plan remains unaltered.
- **FR-5 (Implementation & Experimentation)**: Implement pre-registered candidate approaches; execute experiments using fixed seeds and cross-validation.
- **FR-6 (Promising-Result Gate)**: Quantitative gating using effect size thresholds (e.g., $\Delta\text{AUC} \ge \delta$ with bootstrap CI excluding zero); unpromising results pass to decision agent as documented non-results.
- **FR-7 (Independent Verification)**: Select and apply targeted adversarial checks based on approach assumptions (leakage, split sensitivity, shortcut learning, distribution shift, subgroup robustness, noise, reproducibility).
- **FR-8 (Critic & Human Oversight)**: Independent critic challenges rationale and experimental fairness; human reviewer approves, rejects, or redirects at any stage.
- **FR-9 (Cost-Aware Task Execution & Model Routing)**: Route subtasks to specialized or open-weight models based on complexity; apply a stopping rule halting iteration when marginal gain falls below cost-justified thresholds ($\hat{t}_g < \varepsilon \lor \hat{t}_g/\hat{c}_t < \hat{\lambda} \lor C_t \ge B \lor t \ge T_{\max}$).
- **FR-10 (Trace & Audit Trail)**: Log every artifact as append-only, hash-chained JSONL records with a SQLite index, verifiable via SHA-256 recomputation.
- **FR-11 (Client Deliverable)**: Generate the complete client package (recommended model, code, weights, dataset licensing, benchmark comparisons, verification results, known limitations, audit trail).
- **FR-12 (Evaluation Harness)**: Evaluate system performance against baselines on benchmark tasks with known failure conditions across protocol integrity, verification catch-rate, false acceptance rate, and cost per task.

---

## 5. Alternative Approaches Considered & Rejected

1. **Bayesian Experimental-Design Agent (Approach A)**: Uses a posterior over competing hypotheses to maximize Expected Information Gain (EIG). *Rejected due to:* high computational cost of EIG estimation, poor human readability of traces, subjective priors for arbitrary tasks, and timeline infeasibility.
2. **Tournament / Red-Team Framework (Approach B)**: Generator pool proposes candidate solutions; red-team pool falsifies them over $N$ rounds. *Rejected due to:* high cost, susceptibility to adversarial collapse, and overlap with existing literature (*HypoForge*), making novelty hard to claim.

---

## 6. Research Contributions & Evaluation Methodology

The project's academic contribution centers on three verifiable claims:
1. **Experimental Protocol Enforcement**: Does enforced preregistration reduce outcome-driven changes and improve the integrity of agent-executed experiments?
2. **Targeted Adversarial Verification**: Can targeted verification identify unreliable or misleading findings more effectively than conventional agent evaluation?
3. **Cost-Aware Task Execution**: Can specialized model routing reduce the cost of completing R&D tasks without degrading solution quality or verification reliability?

### Comparative Evaluation Framework
The system is evaluated against three configurations:
- **Baseline A**: Conventional AI coding/research agent without enforced verification.
- **Baseline B**: Agent with preregistration but without mandatory adversarial verification.
- **Proposed System**: Preregistration + targeted verification + critic + decision policies + model routing.

Evaluated across metrics: Task success rate, leakage detection rate, false acceptance rate, robustness, reproducibility, protocol integrity, cost per completed task, and human intervention rate.

---

## 7. Technology Stack & Deployment Architecture

- **Workflow Orchestration**: LangGraph (state management, branching, loops, checkpointing).
- **LLM Integration & Routing**: LangChain, Ollama (local open-weight models), API model router.
- **Structured Outputs**: Pydantic models for strict schema validation.
- **CLI / TUI**: Typer + Rich or Textual (Codex-like terminal interface).
- **ML Experimentation & Training**: Scikit-learn, XGBoost, PyTorch (Python scientific stack).
- **Explainability & Verification**: SHAP, permutation importance, custom statistical leakage detectors, split conformal prediction.
- **Synthetic Data Generation**: SDV (Synthetic Data Vault) / tabular generators.
- **Experiment Tracking**: MLflow (storing runs, parameters, metrics, and artifacts).
- **Persistence & Audit Log**: JSON/JSONL hash-chained files + SQLite index.

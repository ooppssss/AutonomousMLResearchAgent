# AutonomousMLResearchAgent — Task-Driven R&D Harness

> **Core Idea:** Agents propose; a deterministic protocol layer decides.

This project governs LLM-driven ML research using immutable preregistration, deterministic adversarial verification checks (data leakage, spurious correlations, trivial baselines, reproducibility), cost-aware model routing, and a tamper-evident SHA-256 hash-chained audit log.

---

## Step-by-Step Guide to Run the Demo

### 1. Prerequisites
- Python **3.11+**
- Git
- *(Optional)* Docker Desktop (if unavailable, the harness automatically falls back to in-process execution and logs `sandbox: none`)

### 2. Clone & Switch to the Branch
```bash
git clone https://github.com/ooppssss/AutonomousMLResearchAgent.git
cd AutonomousMLResearchAgent
git checkout harshit
```

### 3. Create a Virtual Environment & Install
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 4. Run the Live Trap Demo
```bash
python scripts/run_demo.py
```

**What this demo shows (offline, ~15 seconds):**
1. **Generates a 1,200-row binary classification dataset** with an injected `"cheat"` column (`leaky_signal`) that leaks the target in training but becomes random noise in the real-world test set, plus a clean control dataset.
2. **Normal AI Agent (Config A — No Safety Checks):** Uses `leaky_signal` to cheat, claims **100.0% (`SUCCESS`)**, and drops to **74.8%** on the real-world test set.
3. **Our Governed Harness (Config P):**
   - **Attempt #1:** Catches `leaky_signal` cheating (**BLOCKED**), logs a Class B deviation (`drop_flagged_feature`), removes `leaky_signal`, and retries.
   - **Attempt #2:** Passes all safety & reliability checks (**APPROVED**) with an honest **93.2%** score (**94.6%** real-world score).
4. **Clean Control:** Runs on clean data with zero false alarms (**97.6%**).
5. **Tamper-Proof Audit Log:** Verifies the 43-step SHA-256 hash chain, then edits 1 byte in `audit.jsonl` and shows tampering is immediately detected.

---

## Optional: Run Tests & Full Benchmark

### Run the Test Suite
```bash
pytest -v
```

### Run the 25-Dataset EvalBench Suite
```bash
evalbench gen --out data/evalbench --pilot
evalbench run --bench data/evalbench --runs runs/evalbench --configs A,P --seeds 0 --offline
evalbench score --bench data/evalbench --runs runs/evalbench --out runs/evalbench/scores.json
evalbench report --scores runs/evalbench/scores.json --out runs/evalbench/eval_report.md
```

### Run `research-agent` CLI on Any Task YAML
```bash
research-agent env-profile
research-agent run --task path/to/task.yaml --config P --offline
research-agent verify-chain runs/<run_id>
```

> **Using Live LLMs:** Copy `.env.example` to `.env`, set `ANTHROPIC_API_KEY` (or run Ollama locally), and omit `--offline`.

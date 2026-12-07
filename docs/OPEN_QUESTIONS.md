# Open Questions & Implementation Decisions

Log decisions where specs are silent: `(question, choice, date)`.

- **Build layout & Python packaging**: Empty repo initialized with `src/research_agent/` and `src/evalbench/` using `pyproject.toml` (PEP 621 / setuptools), Python >= 3.11. (2026-12-07)
- **LLM offline/demo execution**: When API keys or local Ollama are not configured/reachable, `llm/router.py` supports a deterministic rule-based `MockProvider` (or `RESEARCH_AGENT_OFFLINE=1`) so M0/tests/CI run reproducibly without paid API calls while still logging `routing_call` records. (2026-12-07)
- **Optional ML & orchestration libraries**: `xgboost`, `lightgbm`, `torch`, `langgraph` may not be installed in all environments; `library/models.py` uses lazy imports with graceful `sklearn` fallbacks (`HistGradientBoostingClassifier`, `MLPClassifier`) and `graph/` implements a LangGraph-compatible state machine that uses `langgraph` when installed and an equivalent deterministic state runner otherwise. (2026-12-07)
- **Docker daemon unavailable on Windows dev host**: `harness/sandbox.py` attempts Docker (`rdh-sandbox`) when `docker info` succeeds and `use_docker=True`; otherwise logs `sandbox: none` loudly via warning + audit record and executes in-process with `subprocess` isolation and wall-clock timeout. (2026-12-07)

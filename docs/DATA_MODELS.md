# DATA_MODELS (Pydantic v2 sketches and config skeletons)

Field names are normative. Frozen models use `model_config = ConfigDict(frozen=True)`.

```python
from enum import Enum
from typing import Literal, Optional
from pydantic import BaseModel, ConfigDict

class Metric(str, Enum):
    roc_auc="roc_auc"; roc_auc_ovr_macro="roc_auc_ovr_macro"; pr_auc="pr_auc"
    f1_macro="f1_macro"; balanced_accuracy="balanced_accuracy"; accuracy="accuracy"

class Deployment(BaseModel):
    kind: Literal["server_cpu","server_gpu","edge_cpu","mobile"]
    notes: str = ""

class TaskSpec(BaseModel):
    task_id: str
    description: str
    data_source: Literal["client_csv","openml_discover"]
    csv_path: Optional[str] = None
    openml_id: Optional[int] = None
    target_column: str
    time_column: Optional[str] = None
    primary_metric: Metric
    target_metric_value: Optional[float] = None
    max_latency_ms: Optional[float] = None
    max_model_mb: Optional[float] = None
    deployment: Deployment
    budget_usd: float
    mode: Literal["autonomous","gated","interactive"] = "autonomous"
    seed: int = 0
    allowed_licenses: list[str] = ["CC0","CC-BY","public-domain"]

class EnvProfile(BaseModel):          # auto-detected, hashed into the lock
    os: str; shell: str; python: str
    cpu_count: int; ram_gb: float
    gpu: Optional[str] = None; vram_gb: Optional[float] = None
    docker_ok: bool
    llm_tokens_per_sec: dict[str, float] = {}   # per tier

class ModelSpace(BaseModel):
    model_id: Literal["logreg","random_forest","xgboost","lightgbm","mlp"]
    param_ranges: dict[str, list]     # e.g. {"max_depth":[3,12]}; locked
    n_trials: int = 20

class PreprocessSpec(BaseModel):      # declarative only, no free-form code
    drop_columns: list[str] = []
    impute: Literal["median_mode","none"] = "median_mode"
    encode: Literal["onehot","ordinal","target_free"] = "onehot"
    scale: Literal["standard","none"] = "standard"
    log_columns: list[str] = []

class CheckSpec(BaseModel):
    check_id: str                     # "C1".."C9" or "A1".."A8"
    source: Literal["core","assertion"]
    risk: str
    code: Optional[str] = None        # assertions only
    code_sha256: Optional[str] = None
    thresholds: dict[str, float] = {}

class Protocol(BaseModel):
    model_config = ConfigDict(frozen=True)
    task: TaskSpec
    delta: float
    split: dict                       # {"method","seed","test_frac":0.2,"cv_folds":5}
    permitted_models: list[ModelSpace]            # ordered, <= 3
    preprocess_limits: PreprocessSpec
    checks: list[CheckSpec]
    acceptance: dict                  # criteria text + machine fields
    falsification: list[str]
    budget_usd: float
    stopping: dict                    # alpha,k,epsilon,lambda_,T_max
    env_profile_sha256: str
    deps_lock_sha256: str

class ExperimentPlan(BaseModel):
    round: int
    model_id: str
    params: dict                      # inside locked ranges
    preprocess: PreprocessSpec
    rationale: str

class ExperimentResult(BaseModel):
    round: int
    cv_metric: float
    oof_pred_path: str; oof_pred_sha256: str
    runtime_s: float; cost_usd: float

class CheckResult(BaseModel):
    check_id: str
    status: Literal["PASS","FAIL","NOT_APPLICABLE"]
    evidence: dict = {}

class GateDecision(BaseModel):
    round: int
    delta_hat: float; ci_low: float; ci_high: float
    passed: bool

class DeviationRequest(BaseModel):
    kind: str                         # see HARNESS_SPEC 4 table
    change: dict
    reason: str

class DeviationDecision(BaseModel):
    request_id: str
    cls: Literal["A","B","C","forbidden"]
    decision: Literal["approved","denied","needs_human"]
    post_hoc: bool = False

class StopDecision(BaseModel):
    round: int
    stop: bool
    reason: Optional[Literal["success","budget","diminishing_returns","inefficiency","round_limit","human_abort"]]
    g_hat: float; c_hat: float; cum_cost: float

class RoutingCall(BaseModel):
    task_type: str; tier: Literal["local","light","frontier"]
    provider: str; model: str
    tokens_in: int; tokens_out: int; usd: float; latency_s: float
    fallback_from: Optional[str] = None

class AuditRecord(BaseModel):
    seq: int; ts: str; stage: int; actor: str; type: str
    payload: dict; payload_hash: str; prev_hash: str; hash: str

class FinalRecommendation(BaseModel):
    status: Literal["SUCCESS","CRITERIA_NOT_MET","NO_VERIFIED_CANDIDATE","ABORTED"]
    stop_reason: Optional[str]
    model_path: Optional[str]
    dev_metric: Optional[float]; test_metric: Optional[float]
    non_results: list[int] = []       # round numbers
    final_chain_hash: str

class RunResult(BaseModel):           # returned by research_agent.api.run_task
    run_dir: str
    final: FinalRecommendation
    total_cost_usd: float
    rounds: int
```

## Config skeletons

`config/models.yaml`
```yaml
tiers:
  local:    {provider: ollama, model: "<set after GPU known>", base_url: "http://localhost:11434", min_tokens_per_sec: 10}
  light:    {provider: anthropic, model: "<light model>"}
  frontier: {provider: anthropic, model: "<frontier model>"}
fallback: {local: light, light: frontier}
prices_usd_per_mtok:        # fill from provider pricing pages
  light:    {in: 0.0, out: 0.0}
  frontier: {in: 0.0, out: 0.0}
compute_usd_per_cpu_second: 0.00002
routing:                    # task_type -> tier (ARCHITECTURE 8)
  json_repair: local
  log_summary: local
  report_format: local
  literature_summary: light
  dataset_audit: light
  approach_ranking: light
  protocol_draft: frontier
  assertion_write: frontier
  remediation_plan: frontier
  critique: frontier
```

`config/harness.yaml`
```yaml
flags: {lock_protocol: true, verification: true, critic: true, decision_policy: true, routing: true, single_agent: false}
sandbox: {image: rdh-sandbox, cpus: 2, memory: 4g, pids: 256, timeout_experiment_s: 600, timeout_check_s: 60, timeout_dryrun_s: 10}
split: {test_frac: 0.2, cv_folds: 5}
gate: {bootstrap: 1000, ci: 0.95, delta: 0.01}
stopping: {alpha: 0.5, k: 2, T_max: 10}
checks: {leak_metric: 0.95, reliance_share: 0.60, trivial_margin: 0.02, split_std: 0.02, split_range: 0.05, repro_tol: 0.005, shift_auc: 0.70, noise_drop: 0.05, group_gap: 0.15}
```

`config/eval.yaml` (frozen after the pilot; see EVAL_SPEC 7)
```yaml
delta: null          # from pilot
stopping: {alpha: 0.5, k: 2, T_max: 4}
budget_usd_per_run: null   # from pilot
seeds: {A: 3, P: 3, B: 1, S: 1, P_no_routing: 1}
recovery_tol: 0.03
frozen_sha256: null
```

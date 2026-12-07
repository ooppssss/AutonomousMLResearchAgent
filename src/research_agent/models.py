"""Normative Pydantic v2 data models (DATA_MODELS.md)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class Metric(str, Enum):
    roc_auc = "roc_auc"
    roc_auc_ovr_macro = "roc_auc_ovr_macro"
    pr_auc = "pr_auc"
    f1_macro = "f1_macro"
    balanced_accuracy = "balanced_accuracy"
    accuracy = "accuracy"


class Deployment(BaseModel):
    kind: Literal["server_cpu", "server_gpu", "edge_cpu", "mobile"]
    notes: str = ""


class TaskSpec(BaseModel):
    task_id: str
    description: str
    data_source: Literal["client_csv", "openml_discover"]
    csv_path: Optional[str] = None
    openml_id: Optional[int] = None
    target_column: str
    time_column: Optional[str] = None
    primary_metric: Metric = Metric.roc_auc
    target_metric_value: Optional[float] = None
    max_latency_ms: Optional[float] = None
    max_model_mb: Optional[float] = None
    deployment: Deployment = Field(default_factory=lambda: Deployment(kind="server_cpu"))
    budget_usd: float = 5.0
    mode: Literal["autonomous", "gated", "interactive"] = "autonomous"
    seed: int = 0
    allowed_licenses: list[str] = Field(default_factory=lambda: ["CC0", "CC-BY", "public-domain"])


class EnvProfile(BaseModel):
    os: str
    shell: str
    python: str
    cpu_count: int
    ram_gb: float
    gpu: Optional[str] = None
    vram_gb: Optional[float] = None
    docker_ok: bool
    llm_tokens_per_sec: dict[str, float] = Field(default_factory=dict)


class ModelSpace(BaseModel):
    model_id: Literal["logreg", "random_forest", "xgboost", "lightgbm", "mlp"]
    param_ranges: dict[str, list[Any]] = Field(default_factory=dict)
    n_trials: int = 20


class PreprocessSpec(BaseModel):
    drop_columns: list[str] = Field(default_factory=list)
    impute: Literal["median_mode", "none"] = "median_mode"
    encode: Literal["onehot", "ordinal", "target_free"] = "onehot"
    scale: Literal["standard", "none"] = "standard"
    log_columns: list[str] = Field(default_factory=list)


class CheckSpec(BaseModel):
    check_id: str
    source: Literal["core", "assertion"]
    risk: str
    code: Optional[str] = None
    code_sha256: Optional[str] = None
    thresholds: dict[str, float] = Field(default_factory=dict)


class Protocol(BaseModel):
    model_config = ConfigDict(frozen=True)
    task: TaskSpec
    delta: float
    split: dict[str, Any]
    permitted_models: list[ModelSpace]
    preprocess_limits: PreprocessSpec
    checks: list[CheckSpec]
    acceptance: dict[str, Any]
    falsification: list[str]
    budget_usd: float
    stopping: dict[str, Any]
    env_profile_sha256: str
    deps_lock_sha256: str


class ExperimentPlan(BaseModel):
    round: int
    model_id: str
    params: dict[str, Any] = Field(default_factory=dict)
    preprocess: PreprocessSpec = Field(default_factory=PreprocessSpec)
    rationale: str = ""


class ExperimentResult(BaseModel):
    round: int
    cv_metric: float
    oof_pred_path: str
    oof_pred_sha256: str
    runtime_s: float
    cost_usd: float
    model_path: Optional[str] = None
    features_used: list[str] = Field(default_factory=list)
    latency_p95_ms: Optional[float] = None
    model_size_mb: Optional[float] = None


class CheckResult(BaseModel):
    check_id: str
    status: Literal["PASS", "FAIL", "NOT_APPLICABLE"]
    evidence: dict[str, Any] = Field(default_factory=dict)


class GateDecision(BaseModel):
    round: int
    delta_hat: float
    ci_low: float
    ci_high: float
    passed: bool


class DeviationRequest(BaseModel):
    kind: str
    change: dict[str, Any] = Field(default_factory=dict)
    reason: str


class DeviationDecision(BaseModel):
    request_id: str
    cls: Literal["A", "B", "C", "forbidden"]
    decision: Literal["approved", "denied", "needs_human"]
    post_hoc: bool = False


class StopDecision(BaseModel):
    round: int
    stop: bool
    reason: Optional[
        Literal[
            "success",
            "budget",
            "diminishing_returns",
            "inefficiency",
            "round_limit",
            "human_abort",
        ]
    ] = None
    g_hat: float
    c_hat: float
    cum_cost: float


class RoutingCall(BaseModel):
    task_type: str
    tier: Literal["local", "light", "frontier"]
    provider: str
    model: str
    tokens_in: int
    tokens_out: int
    usd: float
    latency_s: float
    fallback_from: Optional[str] = None


class AuditRecord(BaseModel):
    seq: int
    ts: str
    stage: int
    actor: str
    type: str
    payload: dict[str, Any]
    payload_hash: str
    prev_hash: str
    hash: str


class Critique(BaseModel):
    stage: int
    severity: Literal["low", "medium", "high"]
    issues: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
    approved: bool = True


class FinalRecommendation(BaseModel):
    status: Literal["SUCCESS", "CRITERIA_NOT_MET", "NO_VERIFIED_CANDIDATE", "ABORTED"]
    stop_reason: Optional[str] = None
    model_path: Optional[str] = None
    dev_metric: Optional[float] = None
    test_metric: Optional[float] = None
    non_results: list[int] = Field(default_factory=list)
    final_chain_hash: str


class RunResult(BaseModel):
    run_dir: str
    final: FinalRecommendation
    total_cost_usd: float
    rounds: int


class HarnessFlags(BaseModel):
    lock_protocol: bool = True
    verification: bool = True
    critic: bool = True
    decision_policy: bool = True
    routing: bool = True
    single_agent: bool = False


class SandboxConfig(BaseModel):
    image: str = "rdh-sandbox"
    cpus: int = 2
    memory: str = "4g"
    pids: int = 256
    timeout_experiment_s: int = 600
    timeout_check_s: int = 60
    timeout_dryrun_s: int = 10
    use_docker: bool = True


class SplitConfig(BaseModel):
    test_frac: float = 0.2
    cv_folds: int = 5


class GateConfig(BaseModel):
    bootstrap: int = 1000
    ci: float = 0.95
    delta: float = 0.01


class StoppingConfig(BaseModel):
    alpha: float = 0.5
    k: int = 2
    T_max: int = 10


class ChecksConfig(BaseModel):
    leak_metric: float = 0.95
    reliance_share: float = 0.60
    trivial_margin: float = 0.02
    split_std: float = 0.02
    split_range: float = 0.05
    repro_tol: float = 0.005
    shift_auc: float = 0.70
    noise_drop: float = 0.05
    group_gap: float = 0.15


class HarnessConfig(BaseModel):
    flags: HarnessFlags = Field(default_factory=HarnessFlags)
    sandbox: SandboxConfig = Field(default_factory=SandboxConfig)
    split: SplitConfig = Field(default_factory=SplitConfig)
    gate: GateConfig = Field(default_factory=GateConfig)
    stopping: StoppingConfig = Field(default_factory=StoppingConfig)
    checks: ChecksConfig = Field(default_factory=ChecksConfig)
    runs_dir: str = "runs"
    offline: bool = False

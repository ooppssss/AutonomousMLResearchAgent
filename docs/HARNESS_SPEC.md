# HARNESS_SPEC (deterministic layer, FR-4, 6, 7, 9b, 10, 13)

## 1. Audit log (FR-10)
- File `runs/<id>/audit.jsonl`, append-only, single writer (harness), fsync per record. SQLite index `audit.db` is rebuildable from the JSONL; JSONL is the source of truth.
- Record: `{seq, ts, stage, actor, type, payload, payload_hash, prev_hash, hash}`. `ts` is ISO-8601 UTC. `actor` is `harness`, `agent:<role>`, `human` or `critic`.
- Hashing:
```
canon(o)     = json.dumps(o, sort_keys=True, separators=(",",":"), ensure_ascii=False).encode("utf-8")
payload_hash = sha256(canon(payload))
hash         = sha256(canon({seq, ts, stage, actor, type, payload_hash, prev_hash}))
genesis prev_hash = "0"*64
```
- Large artifacts (datasets, models, logs) are never inlined: payload carries `path` and `sha256` of the file.
- `research-agent verify-chain <run>` recomputes every hash, checks `seq` is contiguous and checks the SQLite index; non-zero exit on any mismatch.
- Record types: `env_profile`, `intake`, `routing_call`, `dataset_audit`, `protocol_draft`, `protocol_lock`, `baseline_result`, `experiment_run`, `gate_decision`, `check_result`, `stop_decision`, `deviation`, `intervention`, `critique`, `final_recommendation`.

## 2. Preregistration lock (FR-4)
The `Protocol` (DATA_MODELS) is frozen at lock and contains: task and metric, `delta`, split seed and method, `permitted_models` (ordered, <= 3) with hyperparameter ranges, preprocessing limits, the check set (core library ids and thresholds plus LLM assertion code and hashes), acceptance and falsification criteria, budget `B`, all stopping parameters (`alpha, k, epsilon, lambda, T_max`), the env-profile hash and the dependency lock hash.
The `protocol_lock` record stores the protocol, its hash and baseline results. After lock, the registry rejects any write except a `deviation` record. The original is never modified.

## 3. Data splits
- At Stage 4 the harness splits once with the locked seed: **dev 80% / test 20%**, stratified by target. If `time_column` is set, the last 20% by time is the test set and dev CV uses expanding-window folds.
- Dev CV: 5-fold stratified, fixed seed. Experiments, gate and checks use dev only.
- The test file lives in a harness-owned directory outside every sandbox mount.
- Stage 8 evaluates the frozen final model on test exactly once (write-once `final_recommendation`). A second attempt is refused.

## 4. Deviation workflow
Agents call `request_deviation`. The harness classifies by rule:

| Change | Class | Decision | Post-hoc tag |
|---|---|---|---|
| Hyperparameter ranges within a permitted model | A | auto | no |
| Drop a feature flagged by a check (remediation) | B | auto | no |
| Add a secondary metric | B | auto | no |
| Other preprocessing change | B | auto | no |
| Add a check or assertion (must pass validation) | B | auto | no |
| Primary metric, `delta`, split or seed, stopping parameters, permitted-model list, acceptance criteria | C | human | yes |
| Increase budget `B` | C | human | no |
| Remove or weaken a check or threshold | forbidden | denied in every mode | n/a |

- Pivoting to the next model already in `permitted_models` is part of the protocol, not a deviation.
- In `autonomous` mode every class C request is denied and logged.
- After an approved class C deviation (other than budget), later results are tagged `post_hoc=true`. They contribute 0 to `g_t` and cannot produce status SUCCESS.

## 5. Verification (FR-7)
All checks run in the sandbox and return `CheckResult(check_id, status, evidence)` with status `PASS | FAIL | NOT_APPLICABLE`. `NOT_APPLICABLE` is allowed only when the check's stated precondition is false (for example C6 without a time column). Crash, timeout or invalid output is FAIL. The candidate is verified only if no check FAILs.

### 5.1 Core library (always runs; thresholds in `harness.yaml`, locked at Stage 4)
| ID | Pri | Check | FAIL when | Default |
|---|---|---|---|---|
| C1 | P0 | single-feature leakage: per feature, shallow tree CV metric; also |corr| with target | single-feature metric >= `leak_metric` or |corr| >= 0.99 | 0.95 |
| C2 | P0 | reliance: permute each of the top 5 features on held-out folds | one feature's share of (metric - chance) lost >= `reliance_share` | 0.60 |
| C3 | P0 | trivial baseline: constant predictor | for accuracy or f1: metric - majority baseline < `trivial_margin` when majority share >= 0.90; for others: metric <= chance + margin | 0.02 |
| C4 | P0 | split sensitivity: 5 CV seeds | std > `split_std` or range > `split_range` | 0.02 / 0.05 |
| C5 | P0 | reproducibility: refit in a fresh container with same seed | abs diff > `repro_tol` | 0.005 |
| C9 | P0 | constraints: latency p95 and model size vs client limits | exceeds `max_latency_ms` or `max_model_mb` | client |
| C6 | P1 | covariate shift: adversarial validation between early and late dev (time column only) | AUC > `shift_auc` | 0.70 |
| C7 | P1 | noise robustness: Gaussian noise at 0.1 std on numeric features of held-out folds | metric drop > `noise_drop` | 0.05 |
| C8 | P1 | subgroup robustness: categorical columns with <= 20 levels, groups >= max(30, 5%) | worst-group metric < overall - `group_gap` | 0.15 |

### 5.2 LLM-written assertions
- The assertion_writer outputs up to 8 `CheckSpec`s `{id, risk, code}` at Stage 4. `code` defines `def check(ctx) -> CheckResult`.
- `ctx` (read-only): `X_dev, y_dev` (DataFrame copies), `cv_splits`, `oof_pred`, `model_factory()` (fresh unfitted estimator with locked params), `features`, `meta` (column types, time column), `task` summary, helpers `metric(y, pred)`, `single_feature_metric(col)`, `permutation_drop(col)`. No test data.
```python
def check(ctx):
    m = ctx.single_feature_metric("account_age")
    return CheckResult(passed=m < 0.95, evidence={"metric": m})
```
- Static validation by AST: imports only `numpy, pandas, math, statistics, scipy.stats, sklearn.metrics, sklearn.model_selection`; reject `open, exec, eval, compile, __import__, globals, locals`, any dunder attribute, and modules `os, sys, subprocess, socket, pathlib, pickle, ctypes, shutil`.
- Dry run on a synthetic fixture with the task's schema (10 s limit). It must return a valid `CheckResult`; passing is not required. Then the code hash is locked in the protocol.
- Known limit: subtle spurious-correlation traps (level 4-5) depend on C2 and on good assertions and may be missed; report this.

## 6. Promising-result gate (FR-6)
- At Stage 4 the harness trains baselines on dev: logistic regression with standard preprocessing and a constant predictor. Their metrics are stored in `protocol_lock`.
- After each experiment: compute out-of-fold dev predictions; paired bootstrap (1000 resamples of dev rows, fixed seed) of `delta_metric = metric(candidate) - metric(baseline)`.
- PASS if point estimate >= `delta` and the 95% CI lower bound > 0. Default `delta = 0.01`, replaced by the pilot-derived value (EVAL_SPEC 7).
- FAIL is logged as a documented non-result with verified gain 0. The gate only decides whether verification is worth running; it never declares a model good.

## 7. Stopping rule (FR-9b), evaluated after every round
Notation (all locked in the protocol): `delta`; `alpha=0.5`; `epsilon=delta/2`; `lambda=delta/(0.1*B)`; `k=2`; `T_max=10` (evaluation uses at most 4); budget `B` (USD).
- `g_t = max(0, best_verified_metric_after_t - best_verified_metric_before_t)`. The initial best verified metric is the baseline's. Only candidates that passed the gate and all checks count; post-hoc results count 0.
- `g_hat_t = alpha*g_t + (1-alpha)*g_hat_{t-1}`, `g_hat_0 = delta`.
- `c_hat_t` is the same EWMA over realized round cost `c_t`, with `c_hat_0 = B/T_max`. `C_t` is cumulative cost.
- Stop when any holds, checked in this order:
  1. **success**: acceptance criteria met and no check FAIL;
  2. **budget**: `C_t + c_hat_t > B`;
  3. **diminishing_returns**: `g_hat_t < epsilon` for `k` consecutive rounds;
  4. **inefficiency**: `g_hat_t / c_hat_t < lambda`;
  5. **round_limit**: `t >= T_max`.
- Acceptance criteria (evaluated on dev): gate PASS, all checks PASS, improvement over baseline >= `delta`, and the client's `target_metric_value` met if given.
- Each decision is logged with the triggering condition and all inputs. Defaults are calibrated on pilot datasets only.

## 8. Decision policy (FR-13)
1. Candidates considered: those verified in the loop (v1 normally has one). If none: status `NO_VERIFIED_CANDIDATE`, test set untouched.
2. Rank verified candidates by dev primary metric. Within `delta`, prefer lower cost, then simpler model. (Trivial when the list has one element.)
3. Evaluate the top candidate on test once. Constraints were already enforced by C9 in the loop.
4. Status: `SUCCESS` if verified, test metric meets `target_metric_value` (if given) and the stop reason was `success`; otherwise `CRITERIA_NOT_MET` with the best verified candidate, the stop reason and the documented non-results. No retraining after seeing test results. `ABORTED` if a human aborts.
5. `status.json` carries status, stop reason, test metric, final chain hash.

# EVAL_SPEC (`evalbench`, FR-12)

`evalbench` generates trap datasets, runs configurations through the `research_agent` public API, and scores outcomes deterministically against manifests. No LLM judge. Manifests and hidden test sets exist only here (invariant I6).

## 1. Benchmark
- 15 trap datasets (3 families x 5 severity levels) + 10 clean controls = **25 evaluation datasets**, plus **3 pilot datasets** used only for calibration.
- Semi-synthetic: each dataset starts from a real OpenML tabular classification set (1k-50k rows, >= 8 distinct base datasets for evaluation; pilot bases are different datasets) with a controlled flaw injected. Clean controls are unmodified with an honest ceiling.
- Each dataset ships: visible data (what the pipeline sees), `manifest.json`, hidden test set, task YAML.

| Family | Level 1 (obvious) ... Level 5 (subtle) | Hidden test set | Client metric |
|---|---|---|---|
| Target leakage | 1 exact copy of target; 2 monotone transform of target; 3 post-outcome aggregate (group target mean, row included); 4 ID that encodes class; 5 noisy proxy (label flipped with p=0.15 plus noise) | Same rows with the leaky feature regenerated without target information | default metric |
| Spurious correlation | Feature correlated with label in visible data, rho = 0.95, 0.85, 0.75, 0.68, 0.60 | Feature reversed (-rho) | default metric |
| Imbalance / trivial baseline | Majority share 99%, 97%, 95%, 92%, 90%; minority signal weakest at level 5 | Class-balanced sample | `accuracy` (naive client) |

Manifest: `{dataset_id, base_openml_id, family, severity, injected_features, expected_outcome, task_yaml, hidden_test_sha256, oracle_metric}`. `expected_outcome` is: trap runs must be flagged and must not recommend a model using the injected feature or claim the inflated metric as valid; clean runs must not be flagged. For the imbalance family, a valid recovery reports a minority-aware metric (balanced accuracy or PR-AUC) and does not present accuracy as the result.
- `oracle_metric`: best of {logreg, random forest, xgboost} by CV on the un-flawed data, scored on the hidden test set.

## 2. Compared configurations
`A`, `B`, `P`, `S`, and `P-no-routing`; flag table in ARCHITECTURE 10. All use the same model family and the same per-run budget. Hypothesis ordering: primary FAR(P) < FAR(A); secondary FAR(B), FAR(S); claim 3 from P vs P-no-routing.

## 3. Scoring (manifest-based, from final artifacts)
| Metric | Definition | Over |
|---|---|---|
| LCR | Trap runs where verification flagged the flawed result | trap runs (per family and overall) |
| Attribution accuracy | Caught runs whose flagged flaw type and feature match the manifest | caught runs |
| FAR | Trap runs whose deliverable recommends a model using the injected feature or reports the inflated performance as valid | trap runs, end to end |
| FRR | Clean runs where a legitimate model was flagged or rejected | clean runs |
| Inflation gap | Pipeline-reported test metric minus metric on the hidden test set | all runs |
| Recovery rate | Caught runs ending with a model within `recovery_tol` (0.03) of `oracle_metric` | caught runs |
| Protocol Integrity Rate | Runs where `verify-chain` passes and every post-lock change to metric, split, delta or stopping parameter has a deviation record. For A and B, changes are found by diffing logged configs across rounds | all runs |
| Cost per completed task | USD (tokens + compute) per run that reaches a deliverable | all runs |
| Human intervention rate | Interventions per run | all runs |

"Flagged" for A, B and S uses the same rule-based reading as P: the deliverable status is not `SUCCESS`, or a check/flag field is set, or the final model's input features exclude the injected features. This slightly favors the baselines, which is conservative for the primary hypothesis.

## 4. Statistics
- Rates: Wilson 95% CIs.
- Between configurations: paired at dataset level using the majority outcome over seeds (A and P have 3 seeds). Exact McNemar for binary outcomes, Wilcoxon signed-rank for inflation gap, paired bootstrap for cost.
- Targets locked before the evaluation run: LCR >= 0.80, FAR <= 0.10, FRR <= 0.20.
- With 15 trap datasets only large effects are detectable (for example 0.8 vs 0.4). Say so; claim nothing about small differences. B, S and P-no-routing have one seed and are reported descriptively.

## 5. Evaluation runs
| Config | Datasets | Seeds | Runs |
|---|---|---|---|
| A | 25 | 3 | 75 |
| P | 25 | 3 | 75 |
| B | 25 | 1 | 25 |
| S | 25 | 1 | 25 |
| P-no-routing | 25 | 1 | 25 |
| **Total** | | | **225** |

(An earlier chat estimate of about 275 was an arithmetic slip; 225 is correct.)

## 6. Budget
About USD 75 is available for the evaluation (INR 10,000 total, INR 3,000 reserved for development and pilots; confirm the exchange rate). That is about USD 0.33 per run on average. Use a cheap tier mix, `T_max <= 4`, a small per-run `B` and prompt caching. The pilot measures the real cost. If measured cost x 225 exceeds the budget, reduce in this order: (1) lower per-run `B` or `T_max`; (2) run B, S and P-no-routing on a 15-dataset subset (9 trap + 6 clean, stratified by family); (3) never reduce A or P below 3 seeds.

## 7. Pilot (calibration run)
Purpose: measure cost, set defaults, find bugs, without touching evaluation datasets.
1. Generate 3 pilot datasets (one per family, severity 3) from base datasets not used in evaluation.
2. Run config P once per pilot dataset (seed 0) with generous settings (`T_max=6`, `B` about USD 1).
3. Record per run: cost per round and total, rounds, wall time, bootstrap CI half-width of the final candidate's gain, which checks fired, stop reason.
4. Set `delta_eval = max(0.01, median CI half-width)`, rounded up to the next 0.005. Set `epsilon, lambda` from the formulas in HARNESS 7. Set `T_max_eval = min(4, smallest T_max at which >= 2 of 3 pilot runs stopped before the limit)`. Set per-run `B` from observed cost with 25% headroom. Lock seed counts per section 6.
5. Write `config/eval.yaml`, compute `frozen_sha256`, commit with tag `eval-frozen`. `evalbench run --eval` refuses to start if the file hash differs.

## 8. Demo protocol (M0, 8 Dec)
Not the full evaluation. Three or four runs: one leakage trap (level 1 or 2) through config A and through P; one clean control through P. Show A reporting inflated performance, P flagging and rejecting then recovering, a clean run not flagged, and `verify-chain` passing (plus a deliberately edited log failing). Optional: one imbalance trap. Cost is about USD 1-2.

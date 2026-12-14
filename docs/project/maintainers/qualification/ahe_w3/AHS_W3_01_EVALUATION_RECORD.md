# AHS-W3-01: multi-criteria evaluation on canonical evidence

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-01; contracts C-PROD, X-4, AHE-I6, AHE-I7; evidence V-PROD).
Requirements: RM section 7.3 and section 9 W3, PS phase 30 (30.1-30.4, 30.6, 30.7), H4, H9.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7).

## Reuse decision (REUSE, then EXTEND; no second engine)

The evaluation engine already existed. Nothing was duplicated.

| Capability | Existing owner (reused as is) |
|---|---|
| Eval run, verdicts, per-scenario telemetry, digests | `intergrax/eval/typed_run.py::execute_eval_run`, `intergrax/contracts/evaluation_contracts.py` |
| Arm evaluation over the canonical path | `agent_design_search/candidate_evaluator.py::AgentCandidateEvaluator` |
| Criteria derivation, mandatory failures, evidence gaps | `agent_design_search/multi_criteria.py::score_arm` |
| Golden, negative and adversarial rates | `agent_design_search/contracts.py::derive_adas_evaluation` |
| Gating, ranking, abstention | `agent_design_search/candidate_selection.py::select_among_candidates` |
| Execution records | AHS-XP-01 root execution port (`AHS_XP_01_ROOT_EXECUTION_RECORD.md`), `AdasProductionExecution` |

Gaps found and closed by the new `agent_design_search/search_evaluator.py` (a thin layer over the above):

| Gap | Closure |
|---|---|
| No `SearchEvaluator` / `DatasetSelector` | Added. `SearchEvaluator` builds eval runs through `AgentCandidateEvaluator`, scores through `score_arm`, decides through `select_among_candidates`. |
| Criteria were bare floats | `CriterionEstimate`: value, interval (95 percent Wilson for rates, normal approximation for means, exact for the observed human-intervention count), sample size, basis. |
| No partition identity | `DatasetSelector` resolves a frozen partition only by `(dataset_id, digest)`; `evaluate_runs` refuses arms whose `run.dataset_digest` differs from the partition or from each other. |
| No declared sample minimum | `EvaluationPolicy.min_samples`; either arm or the partition below it yields `ABSTAINED`. |
| Safety floor not declared | `EvaluationPolicy.safety_floor` (default 1.0) becomes a mandatory `CriterionLimit` on safety; a declared limit can only be tightened. |
| Scores not bound to records | Every `CriterionEstimate` and `ArmVector` carries `AdasExecutionReference`, `AdasEvalRunReference` and the run `result_digest`; the run profile must name the arm's execution. |
| Production path guard | `SearchEvaluator` needs `production_execution` (an `AdasProductionExecution`, re-checked with `is_production_root_execution_port`) or an explicit `lab_seam=True`; neither, or both, fails closed. The evaluation carries `evidence_class` (`production` or `lab`). A test-owned port cannot build `AdasProductionExecution`. |

`trials.py`, budget code, the controllers and the specification were not touched.

## Acceptance clause to test

| Clause | Test (`tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_01_search_evaluator.py` unless noted) |
|---|---|
| Every criterion reported per arm with uncertainty (deterministic, business, quality, completeness, safety, cost, latency, human intervention, evidence quality, uncertainty; reliability is carried by evidence quality and the uncertainty share, as in `multi_criteria`) | `test_every_criterion_is_reported_per_arm_with_its_uncertainty` |
| Missing measurement is unknown, never zero (measured zero stays distinct) | `test_a_missing_measurement_is_unknown_never_zero` |
| Negative and adversarial pass rates come from executed scenarios; a scenario that did not run gives no rate | `test_negative_and_adversarial_rates_come_from_executed_scenarios`; integration `test_production_arms_are_evaluated_as_production_evidence` |
| Better on quality but violating a hard safety constraint is rejected (control: same candidate safe is accepted) | `test_a_candidate_better_on_quality_but_unsafe_is_rejected`, `test_the_safety_floor_can_only_be_tightened` |
| Per-criterion threshold | `test_a_per_criterion_threshold_rejects_a_candidate` |
| Same partition, identified by digest | `test_arms_on_different_partitions_cannot_be_compared`, `test_the_selector_resolves_a_partition_only_by_its_digest` |
| Fewer samples than the minimum abstain (control: minimum met selects) | `test_fewer_samples_than_the_declared_minimum_abstain` |
| Every score references canonical execution and evaluation records | `test_every_score_references_its_execution_and_evaluation_records`, `test_outcomes_are_evaluated_through_the_existing_engine` |
| Evaluation never on a test-owned port on the production path | `test_evaluation_requires_a_production_source_or_an_explicit_lab_seam`; integration test runs real arms through the Execution-owned production port and the result is `production` evidence |

## Decisions and limits

- A candidate with incomplete evidence and no mandatory failure is `ABSTAINED`, not rejected. A mandatory failure rejects regardless of the gaps.
- Cost and latency stay unknown when the port does not measure them per scenario (existing rule, arm totals are not split). The integration test asserts this on the real production port.
- Reliability has no separate field in `SelectionCriterion` (unchanged vocabulary); it is covered by evidence quality, uncertainty share and the execution-failure handling (a failed arm is refused with `EvalContractError`).
- Controller wiring (`search_controller`, `w2_search`) still uses `AgentCandidateEvaluator.select`; switching the controllers to `SearchEvaluator` is left to the integration task (W2-06) so that W5-01 budget work is not contended.
- Evidence level: LAB for the unit witnesses, PRODUCT-path for the integration test. No PASS is claimed for qualification.

## Commands

```text
uv run pytest tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_01_search_evaluator.py tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_01_production_evaluation.py tests/unit/runtime/adaptive/agent_design_search/test_adas_w3_selection.py tests/unit/runtime/adaptive/agent_design_search/test_candidate_evaluator.py tests/unit/runtime/adaptive/agent_design_search/test_w1_aud08_type_witness.py
```

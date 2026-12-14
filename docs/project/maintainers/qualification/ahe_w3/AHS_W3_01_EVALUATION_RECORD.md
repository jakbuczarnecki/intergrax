# AHS-W3-01: multi-criteria evaluation on canonical evidence

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W3-01; contracts C-PROD, X-4, AHE-I6, AHE-I7; evidence V-PROD).
Requirements: RM section 7.3 and section 9 W3, PS phase 30 (30.1-30.4, 30.6, 30.7), H4, H9.
Status: `IMPLEMENTED_PENDING_QUALIFICATION`. Independent acceptance is not recorded here (H7).

## Reuse decision (REUSE, then EXTEND; no second engine)

The evaluation engine already existed. Nothing was duplicated.

| Capability | Existing owner (reused as is) |
|---|---|
| Eval run, verdicts, per-scenario telemetry, digests | `intergrax/eval/typed_run.py::execute_eval_run`, `intergrax/contracts/evaluation_contracts.py` |
| Arm evaluation over the canonical path | `eval/typed_run.py::execute_eval_run` driven per scenario by `SearchEvaluator`; `candidate_evaluator.py` remains the controllers' path |
| Criteria derivation, mandatory failures, evidence gaps | `agent_design_search/multi_criteria.py::score_arm` |
| Golden, negative and adversarial rates | `agent_design_search/contracts.py::derive_adas_evaluation` |
| Gating, ranking, abstention | `agent_design_search/candidate_selection.py::select_among_candidates` |
| Execution records | AHS-XP-01 root execution port (`AHS_XP_01_ROOT_EXECUTION_RECORD.md`), `AdasProductionExecution` |

Gaps found and closed by `agent_design_search/search_evaluator.py` (a thin layer over the above) and one additive criterion in `multi_criteria.py`:

| Gap | Closure |
|---|---|
| No `SearchEvaluator` / `DatasetSelector` | Added. Runs go through `execute_eval_run`, scoring through `score_arm`, the decision through `select_among_candidates`. |
| Criteria were bare floats | `CriterionEstimate`: value, interval (95 percent Wilson for rates and bounded scores, normal approximation for cost and latency); scenarios are the sample unit for every criterion, including deterministic and safety with several evaluators, sample size, basis. Scenarios are the sample unit for quality and business scores. The cost value is the total and its interval is the mean interval scaled to the total (no stretching). |
| Reliability missing | `SelectionCriterion.RELIABILITY` (additive in `multi_criteria.py`): share of executions without error. `score_arm` and `select_among_candidates` take `errors_observed` (default False), so a source that does not populate execution errors (the controller path through `AgentCandidateEvaluator`) reports it unknown, never a default 1.0; `SearchEvaluator` populates errors and passes True to both, so a policy that ranks or limits reliability decides on the observed errors (`test_a_policy_ranking_reliability_decides_on_the_observed_errors`). |
| Human intervention had no canonical producer | Always reported `UNKNOWN`, with no execution references. A policy that ranks or limits it abstains. Residual below. |
| Partition identity | `DatasetSelector` pre-mints partitions keyed by digest and resolves only by `(dataset_id, digest)`. A hand-built or foreign `PartitionSelection`, or one with a wrong `sample_size`, is refused (`owns`). Both arms must carry the partition digest, and a minted arm is bound to the digest of the partition it ran on (`ArmOutcome.partition_digest`; scoring on another partition is refused). |
| Samples were synthesized | `execute_arm` runs one canonical root execution per scenario input (the port does not fan out scenarios; XP-01). `evaluate_outcomes` abstains on missing scenario executions or execution ids and refuses a reused execution. One run is never counted as N samples. |
| Evidence class not bound to provenance | A production evaluator accepts only `ArmOutcome` objects it executed itself through its checked `AdasProductionExecution` (identity-tracked); `evaluate_runs` and hand-built outcomes are refused (`TypeError`). A lab evaluator accepts anything and labels it `lab`. |
| No declared sample minimum | `EvaluationPolicy.min_samples`; either arm below it yields `ABSTAINED`. |
| Safety floor | `EvaluationPolicy.safety_floor` (greater than 0, default 1.0) becomes a safety `CriterionLimit`; a declared limit can only be tightened and the floor cannot be set to zero. |
| Scores not bound to records | Each estimate and vector carries `AdasExecutionReference`s, `AdasEvalRunReference` and the run `result_digest`; the run profile must name the arm's execution set. |
| Abstention lost its trail | An abstention for evidence gaps keeps the `select_among_candidates` decision. |

`trials.py`, budget code, the controllers and the specification were not touched.

## Acceptance clause to test

Unit file `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_01_search_evaluator.py` (23 tests); integration file `tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_01_production_evaluation.py` (4 tests). 27 tests in total.

| Clause | Test |
|---|---|
| Every criterion reported per arm with uncertainty (including reliability, human intervention unknown) | `test_every_criterion_is_reported_per_arm_with_its_uncertainty`, `test_reliability_is_derived_from_execution_errors`, `test_human_intervention_is_unknown_without_a_canonical_producer`, `test_the_cost_interval_matches_the_total_it_reports`, `test_deterministic_and_safety_samples_are_scenarios_not_evaluator_outcomes`, `test_reliability_is_unknown_when_the_source_does_not_populate_errors` |
| Missing measurement is unknown, never zero | `test_a_missing_measurement_is_unknown_never_zero` |
| Negative and adversarial rates from executed scenarios, distinct inputs each executed | `test_negative_and_adversarial_rates_come_from_executed_scenarios`, `test_one_execution_is_never_counted_as_several_samples`; integration `test_each_scenario_is_executed_and_scored_as_production_evidence` |
| Better on quality but unsafe is rejected (control: safe accepted) | `test_a_candidate_better_on_quality_but_unsafe_is_rejected` (asserts `limit_breached:safety`, which exists only through the floor), `test_the_safety_floor_can_only_be_tightened_and_never_removed` |
| Per-criterion threshold | `test_a_per_criterion_threshold_rejects_a_candidate` |
| Same partition by digest, minted partitions only | `test_arms_on_different_partitions_cannot_be_compared`, `test_the_selector_resolves_a_partition_only_by_its_digest_and_owns_what_it_minted`, `test_an_arm_bound_to_another_partition_is_refused`; integration `test_a_minted_arm_is_bound_to_the_partition_it_ran_on` (two partitions, same scenario ids, different content) |
| Fewer samples than the minimum abstain | `test_fewer_samples_than_the_declared_minimum_abstain` |
| Every score references execution and evaluation records | `test_every_score_references_its_execution_and_evaluation_records`, `test_outcomes_are_evaluated_per_executed_scenario_through_the_existing_engine` |
| Failed execution lowers reliability and abstains | `test_a_failed_scenario_execution_lowers_reliability_and_abstains` |
| No test-owned port on the production path; evidence class bound to provenance | integration `test_the_production_source_guards` (both sources, none, swapped test port), `test_each_scenario_is_executed_and_scored_as_production_evidence` (hand-built outcomes and runs refused), `test_a_lab_evaluator_labels_everything_lab_and_cannot_execute`, `test_only_a_production_evaluator_executes_arms` |

## Decisions and limits

- A candidate with incomplete evidence and no mandatory failure is `ABSTAINED`; a mandatory failure rejects regardless of gaps.
- Production cost is reported unknown. `TaskExecutionMetrics.cost` defaults to 0.0 and the port (`root_execution_port.py`) drops the `unmeasured_executions` count, so a port cost cannot be shown measured. Changing the port is not additive-safe (it is pinned by replay fixtures), so the evaluator keeps cost unknown for production-minted arms; lab outcomes pass their reported cost through. The integration test discriminates the two. Tokens are treated the same way: the port's token count comes from the same defaulted metrics (0 when unmeasured), so production tokens are unknown at the evaluator and lab tokens pass through (integration test). Residual: expose the unmeasured count and a measured flag for cost and tokens in `RootExecutionOutcome` (Execution owner).
- Residual (W2-06): the controller path `AgentCandidateEvaluator._run` and `SearchEvaluator._executed` both turn an execution outcome into `EvalSubjectOutput` with different sources (per-scenario port measurements versus per-scenario root executions). They are not factored into one helper here; do it when the controllers move to `SearchEvaluator`.
- Residual: human intervention has no canonical producer (`AHE_EXECUTION_REGISTER.md`), so it is `UNKNOWN` until one exists.
- Residual: the production guard is an owner-side registry plus a frame check, not a security boundary.
- Controller wiring (`search_controller`, `w2_search`) still uses `AgentCandidateEvaluator.select`; switching is left to W2-06 so W5-01 budget work is not contended.
- Evidence level: LAB for unit witnesses, PRODUCT-path for the integration test. No PASS is claimed for qualification.

## Commands

```text
uv run pytest tests/unit/runtime/adaptive/agent_design_search/test_ahs_w3_01_search_evaluator.py tests/integration/runtime/adaptive/agent_design_search/test_ahs_w3_01_production_evaluation.py tests/unit/runtime/adaptive/agent_design_search/test_adas_w3_selection.py tests/unit/runtime/adaptive/agent_design_search/test_candidate_evaluator.py tests/unit/runtime/adaptive/agent_design_search/test_w1_aud08_type_witness.py
```

Result: 60 passed. Ruff clean; pyright 0 errors on the changed product and unit files (the integration file only has the shared `echo.echo_agent` import).

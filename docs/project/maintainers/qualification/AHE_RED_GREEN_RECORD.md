# AHE red-green record (H9, finding M-4)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`

Item: AHS-W2-09. This record claims no PASS, acceptance or qualification status.

## Method

- Candidate: `153aab398c` (`ahe-integration`). It differs from the qualified `a2badba478` by two qualification
  documents only.
- Not covered: the later `ahe-integration` commits `039ca54200`, `fff0af6f3a` and `327cc524cb` (B-3 and M-5 work,
  delivered by others after this record's runs). "Open: B-3" below is as of `153aab398c`.
- The repair batch joined on `ahe-r2-join` at `40d60032c6` is listed in "Repair batch". The package sections and
  their "Open:" notes stay as of `153aab398c`; that section states what changed since.
- These red runs were taken after delivery, not before it. They do not show that the tests were written first.
- Red run: the candidate tests with the package's product files put back to the pre-change commit
  (`git restore --source=<pre> -- <files>`; files absent at `<pre>` removed), then restored to `HEAD`; the tree was
  checked clean before the green run.
- Command: `uv run pytest <tests> --tb=line -rfE --continue-on-collection-errors -q`.
- Kind of red: **behaviour** (an assertion failed), **interface** (`TypeError`: the signature did not exist) or
  **absent** (`ImportError` / `ModuleNotFoundError`). Interface and absent red only prove the feature was not there.
- Guard mutation: where a clause got no behavioural red, one guarding condition in the candidate code was removed or
  inverted, the named test run, and the file restored. No mutation was committed. "red" means the test failed;
  "stayed green" is a finding.
- Raw logs: `.tmp/proof/AHE-RED/` of the worktree that produced this record (not committed). Mutation ids below
  name the logs.
- `U` = `tests/unit/runtime/adaptive/agent_design_search`, `I` = the integration folder of the same name,
  `R` = `tests/unit/runtime/adaptive`, `A` = `intergrax/runtime/adaptive/agent_design_search`.


## AHS-W2-06

- Pre-change `a645910da7`; implementing commits `e6bc0a5d55`, `43019a48d1`, `952d873f6b`.
- Put back: `A/adaptive_stopping.py`, `A/archive.py`, `A/candidate_evaluator.py`, `A/candidate_selection.py`, `A/consumer_contracts.py`, `A/contracts.py`, `A/experience_contracts.py`, `A/experiment_allocation.py`, `A/experiment_bridge.py`, `A/lab_experience_composition.py`, `A/owner_accounting_adapter.py`, `A/resource_economics.py`, `A/search_budget_store.py`, `A/selection_report.py`, `A/selection_robustness.py`, `A/sqlite_archive.py`, `A/sqlite_trial_journal.py`, `A/stage_records.py`, `A/trials.py`, `A/w2_search.py`, `A/w2_store.py`.
- Removed (absent before): `A/w2_evidence.py`, `A/w2_settings.py`.
- Tests: `I/test_ahs_w2_06_full_lifecycle.py`, `tests/unit/architecture/test_ahs_w2_06_single_production_search.py`, `U/test_ahs_w2_06_controller_wiring.py`, `U/test_ahs_w2_06_lifecycle.py`.
- Red: exit 1, 30 passed, 1 warning, 2 errors (absent). Green: exit 0, 56 passed, 1 warning.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| test-owned or volatile port fails the production path | `test_production_refuses_a_volatile_or_test_owned_part` | W2-06-testport | red (2) |
| a skipped stage fails | `test_a_skipped_stage_does_not_count_as_performed` | W2-06-stageskip | red (2) |
| retrieval off only by recorded setting | `test_retrieval_off_is_recorded_as_disabled` | W2-06-retrievaloff | red |
| retrieval on really recalls | `test_retrieval_on_needs_a_strategy_that_recalls` | W2-06-recall | red |

Open when this record was written: M-3 (the one-call lifecycle test still uses a test-owned port). Stale since: [R2](AHE_CONSOLIDATED_QUALIFICATION_REPORT_R2.md) (row M-3) reports it closed; the later review of AHS-W2-06 and its findings are in [the acceptance record](ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md). The clauses "one controller call runs every stage"\nand "every stage emits event and archive record" have the integration test red as absent only; no separate mutation.\nThe "W3 and W5 cannot be bypassed" clause has no separate mutation either.

## AHS-W3-01

- Pre-change `d4f55a40f6`; implementing commits `9fb93a636d`.
- Put back: `A/candidate_selection.py`, `A/multi_criteria.py`.
- Removed (absent before): `A/search_evaluator.py`.
- Tests: `I/test_ahs_w3_01_production_evaluation.py`, `U/test_ahs_w3_01_search_evaluator.py`.
- Red: exit 1, 1 warning, 2 errors (absent). Green: exit 0, 27 passed, 1 warning.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| every criterion per arm with uncertainty | `test_every_criterion_is_reported_per_arm_with_its_uncertainty` | W3-01-uncertainty | red |
| results come from executions, not synthesized | `test_one_execution_is_never_counted_as_several_samples` | W3-01-synth | red |
| unsafe but better is rejected | `test_a_candidate_better_on_quality_but_unsafe_is_rejected` | W3-01-safety | red |
| same dataset partition by digest | `test_arms_on_different_partitions_cannot_be_compared`, `test_an_arm_bound_to_another_partition_is_refused` | W3-01-partition, -partition2 | red |
| too few samples abstain | `test_fewer_samples_than_the_declared_minimum_abstain` | W3-01-minsamples | red |
| scores reference execution and evaluation | `test_every_score_references_its_execution_and_evaluation_records` | W3-01-refs-producer | red |
| model refuses an estimate without references | none | W3-01-refs | stayed green: finding F-1 |

## AHS-W3-02

- Pre-change `4308b265e6`; implementing commits `08c0cba88d`, `99887d1b2a`.
- Put back: `A/blinded_comparison.py`.
- Removed (absent before): `A/pairwise_comparison.py`.
- Tests: `U/test_ahs_w3_02_pairwise_comparison.py`.
- Red: exit 1, 1 error (absent). Green: exit 0, 40 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| no arm identity in comparator input | `test_short_ids_are_redacted_in_both_arms_from_the_union_of_tokens` | W3-02-blind | red |
| position swap, disagreement as uncertainty | `test_position_swap_judges_both_slot_orders`, `test_a_stateless_slot_biased_judge_disagrees_and_is_uncertain` | W3-02-swap, -uncertain | red |
| judge outage abstains | `test_judge_outage_is_abstention_and_stops_further_calls` | W3-02-outage | red (4) |

Open: M-2 (no controller or selector calls the comparison).

## AHS-W3-03

- Pre-change `ce1d02775b`; implementing commits `d243c329dc`.
- Put back: `A/candidate_selection.py`, `A/rubric_assessment.py`, `A/search_controller.py`, `A/search_policy.py`.
- Tests: `I/test_ahs_w3_03_assessment_accounting.py`, `U/test_ahs_w3_03_rubric_assessment.py`.
- Red: exit 1, 1 warning, 2 errors (absent). Green: exit 0, 24 passed, 1 warning.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| assessment records version, score, confidence | `test_assessment_records_version_objective_score_and_confidence` | W3-03-record | red (4) |
| mandatory failure rejected whatever the score | `test_mandatory_failure_is_rejected_whatever_the_rubric_score` | W3-03-mandatory | red (2) |
| changed rubric version is not mixed | `test_any_rubric_change_makes_earlier_assessments_non_comparable` | W3-03-version | red (5) |
| consumption appears in accounting | `test_priced_assessment_consumption_is_in_the_aggregate` | W3-03-accounting | red (W1 controller only) |

Open: B-1. The accounting clause is not met on the W2 path; the mutation above exercises the W1 controller only.

## AHS-W3-04 (controller report and robustness)

- Pre-change `ecb59ffad2`; implementing commits `47b7041253`.
- Put back: `A/candidate_selection.py`, `A/multi_criteria.py`, `A/search_controller.py`.
- Removed (absent before): `A/selection_report.py`, `A/selection_robustness.py`.
- Tests: `U/test_ahs_w3_04_controller_report.py`, `U/test_ahs_w3_04_selection_robustness.py`.
- Red: exit 1, 2 errors (absent). Green: exit 0, 30 passed.

## AHS-W3-04 (durability and shared selection)

- Pre-change `72c01b84f0`; implementing commits `3545ede4c0`.
- Put back: `A/candidate_selection.py`, `A/multi_criteria.py`, `A/selection_report.py`.
- Removed (absent before): `A/shared_selection.py`.
- Tests: `U/test_ahs_w3_04_report_durability.py`, `U/test_ahs_w3_04_shared_selection.py`.
- Red: exit 1, 2 errors (absent). Green: exit 0, 23 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| tie keeps baseline | `test_a_tie_keeps_the_baseline` | W3-04-tie (one guard) | stayed green: two further guards |
| tie keeps baseline | `test_a_tie_keeps_the_baseline` | W3-04-tie-both | red |
| scenario results feed the report (candidate) | `test_negative_and_adversarial_results_feed_the_report` | W3-04-scenarios-feed-cand | red |
| scenario results feed the report (baseline) | none | W3-04-scenarios-feed, -scenarios | stayed green: finding F-2 |
| mandatory failure never selected | `test_a_mandatory_failure_is_never_selected` | W3-04-mandatory | red |
| candidate order does not change selection | `test_permuting_candidate_order_does_not_change_selection_or_report` | W3-04-order-both (the single mutation W3-04-order is equivalent) | red |
| insufficient evidence abstains | `test_insufficient_evidence_abstains` | W3-04-insufficient | red |
| seeded leakage rejected | `test_seeded_leakage_candidate_is_rejected_with_reason` | W3-04-leak | red |
| seeded overfitting rejected | `test_seeded_overfitting_candidate_is_rejected_with_reason` | W3-04-overfit | red |
| seeded noise-only rejected | `test_seeded_noise_only_candidate_is_rejected_with_reason` | W3-04-noise | red |
| report lists every candidate | `test_every_candidate_is_reported_including_unevaluated_ones` | W3-04-listing | red |
| report retrievable after restart | `test_report_round_trips_after_restart` | W3-04-restart | red |

The clause table covers both W3-04 parts.

## AHS-W4-01

- Pre-change `8a9fe4032c`; implementing commits `accbaae902`.
- Put back: `A/events.py`, `A/hooks.py`.
- Removed (absent before): `A/experience_record.py`, `A/stage_lifecycle.py`.
- Tests: `R/test_ahs_w4_01_events_hooks.py`.
- Red: exit 1, 1 error (absent). Green: exit 0, 49 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| every stage emits its event, references only | `test_every_stage_of_a_real_lab_search_emits_its_event_with_references_only`, `test_work_output_must_be_references_not_payloads` | W4-01-emit, -refsonly | red |
| failing mandatory hook stops the stage | `test_failing_mandatory_hook_stops_the_stage_and_work_never_runs` | W4-01-hook | red (3) |
| identity deterministic, differs across tenants | `test_identity_differs_across_tenants_and_workspaces` | W4-01-identity | red |

## AHS-W4-02 and W4-03

- Pre-change `72c01b84f0`; implementing commits `4387dfed5e`.
- Put back: `intergrax/memory/contracts/trusted_experience.py`, `intergrax/memory/stores/sqlite_trusted_experience_store.py`, `intergrax/memory/trusted_experience_service.py`, `A/experience_contracts.py`, `A/experience_port_adapter.py`, `A/experience_strategy.py`, `A/sqlite_experience_store.py`.
- Removed (absent before): `intergrax/memory/contracts/experience_quality.py`, `intergrax/memory/experience_quality.py`, `A/experience_usage.py`.
- Tests: `U/test_ahs_w4_02_publication.py`, `U/test_ahs_w4_03_retrieval.py`.
- Red: exit 1, 2 errors (absent). Green: exit 0, 8 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| unevaluated search not published | `test_unevaluated_candidate_is_not_published` | W4-02-unevaluated | red |
| incomplete search not published | none | W4-02-incomplete, -incomplete-w401 | stayed green: finding F-3 |
| found through Memory with evidence references | `test_published_experience_is_found_with_its_evidence_references` | W4-02-refs | red |
| no production write to the ADAS-owned store | `test_adas_store_cannot_be_opened_in_production` | W4-02-adasstore | red |
| no other tenant or task class retrieved | `test_foreign_tenant_workspace_and_task_class_are_never_retrieved` | W4-03-tenant, -taskclass | red |
| stale ranks below fresh | `test_stale_ranks_below_fresh_of_equal_strength` | W4-03-stale | red |
| derived proposal still passes gate and evaluation | `test_proposal_from_experience_is_traced_and_still_gated_and_evaluated` | W4-03-gate | red (asserted through selection outcome and execution count, not on the gate result) |
| trace links proposal to experience | `test_proposal_from_experience_is_traced_and_still_gated_and_evaluated` | W4-03-trace | red |

## AHS-W4-04

- Pre-change `4387dfed5e`; implementing commits `4c01e79266`, `1285609aa8`.
- Put back: `A/experience_strategy.py`, `A/lab_experience_composition.py`, `A/search_controller.py`, `A/selection_report.py`, `A/w2_search.py`.
- Removed (absent before): `A/experience_completion.py`, `A/experience_effect.py`, `A/experience_feedback.py`, `A/pattern_objective_source.py`, `A/sqlite_experience_usage_journal.py`.
- Tests: `U/test_ahs_w4_04_effect.py`, `U/test_ahs_w4_04_feedback.py`, `U/test_ahs_w4_04_pattern_objectives.py`, `U/test_ahs_w4_04_composed_wiring.py`, `tests/unit/architecture/test_ahs_w4_04_no_activation_from_experience.py`.
- Red: exit 1, 4 failed, 1 passed, 4 errors (absent). Green: exit 0, 33 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| measured effect over distinct tasks of real searches | none | - | **NOT MEASURED** (B-2) |
| the meter itself (component only) | `test_paired_effect_has_a_signed_interval` | W4-04-effect | red (2) |
| safety or mandatory regression is reported | `test_safety_regression_is_reported` | W4-04-regression | red |
| each search records the experience used | `test_used_experience_is_in_the_journal_and_not_in_the_rationale` | W4-04-used | red |
| regression-linked experience demoted | `test_regression_demotes_once_and_the_entry_is_no_longer_retrieved`, `test_demoted_experience_is_not_retrieved_above_its_threshold` | W4-04-demote, -ceiling | red |
| no activation from experience alone | `test_no_promotion_or_profile_mutation_import` | W4-04-noactivation | red |

Open: m-4 (a demoted experience is still returned at `min_confidence=0`).

## AHS-W4-05 (quality controls)

- Pre-change `72c01b84f0`; implementing commits `4387dfed5e`, `74a093945c`.
- Put back: `intergrax/memory/contracts/trusted_experience.py`, `intergrax/memory/stores/sqlite_trusted_experience_store.py`, `intergrax/memory/trusted_experience_service.py`, `A/experience_contracts.py`, `A/experience_port_adapter.py`, `A/experience_strategy.py`, `A/sqlite_experience_store.py`.
- Removed (absent before): `intergrax/memory/contracts/experience_quality.py`, `intergrax/memory/experience_quality.py`, `A/experience_usage.py`.
- Tests: `tests/unit/memory/test_ahs_w4_05_quality.py`.
- Red: exit 1, 1 error (absent). Green: exit 0, 28 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| custom evaluator cannot clear a finding | `test_custom_evaluator_adds_output_but_cannot_clear_a_builtin_finding`, `test_unsafe_or_failing_evaluator_quarantines` | W4-05-evaluator-clear, -unsafe | red |
| custom ranker only within policy | `test_custom_ranker_reorders_only_within_policy` | W4-05-ranker | red |
| stale knowledge and counterexamples not trusted | `test_contradicted_improvement_is_not_trusted_but_the_counterexample_is_returned` | W4-05-contradicted | red |
| legal hold keeps the record (in-memory backing) | `test_retention_per_objective_compaction_and_legal_hold` | W4-05-hold-memory | red |
| failed write reported | `test_failed_write_is_reported_to_the_caller` | W4-05-failedwrite-publish (the mutation W4-05-failedwrite missed the path) | red |
| no verifiable provenance refused | `test_unverifiable_provenance_is_refused` | W4-05-provenance | red |
| poisoned record quarantined, never retrieved | `test_seeded_poisoned_record_is_quarantined_and_never_retrieved` | W4-05-poison-publish, -poison-both | red |
| read-side quarantine filter alone | none | W4-05-poison-read | stayed green: publish guard covers it |
| sensitive field redacted before publication | `test_sensitive_content_is_redacted_before_publication` | W4-05-redact | red |
| deletion removes from retrieval (W4-05 file) | `test_deletion_and_manual_quarantine_remove_from_retrieval` | W4-05-delete-memory, -delete-sqlite | stayed green: finding F-4 |
| deletion removes (in-memory) | `test_removal_leaves_no_quality_data_and_a_held_record_keeps_it` | W4-05-delete-memory-removal | red |
| deletion removes (SQLite, `tests/unit/memory`) | `test_deletion_persists`, `test_held_and_deleted_experience_not_recalled` | W4-05-delete-sqlite-oldtests | red (3) |

The legal hold clause was not mutated for the SQLite backing.

## XP-01 delivery on this branch (ledger charge of a bounded completed root run)

- Pre-change `acfc6b4374`; implementing commits `4565ab68e9`.
- Put back: `intergrax/runtime/task/root_execution_port.py`.
- Tests: `U/test_ahs_w5_01_call_bound.py`.
- Red: exit 1, 1 failed, 26 passed (behaviour). Green: exit 0, 27 passed.

The one failing test at the pre-change commit is behavioural; no mutation needed.

## XP-02 delivery on this branch (accounting amounts counted once)

- Pre-change `4565ab68e9`; implementing commits `fbddd289b2`.
- Put back: `A/search_controller.py`, `A/search_policy.py`, `A/trials.py`.
- Tests: `U/test_ahs_w4_05_settlement.py`.
- Red: exit 1, 5 failed (behaviour). Green: exit 0, 5 passed.

All five tests are behavioural red at the pre-change commit.

## AHS-W5-01

- Pre-change `72c01b84f0`; implementing commits `cf201a7bf5`.
- Put back: `A/adaptive_stopping.py`, `A/experiment_budget.py`, `A/owner_accounting_adapter.py`, `A/resource_economics.py`, `A/search_envelope.py`, `A/sqlite_trial_journal.py`, `intergrax/runtime/execution/budget/aggregate_accounting.py`.
- Removed (absent before): `A/economic_evaluation.py`, `A/experiment_allocation.py`, `A/search_budget_store.py`.
- Tests: `U/test_ahs_w5_01_budget_enforcement.py`, `U/test_ahs_w5_01_durable_report.py`, `U/test_ahs_w5_01_call_bound.py`, `U/test_ahs_w5_01_call_bound_hygiene.py`.
- Red: exit 1, 37 passed, 2 errors (absent; 37 older tests already passed). Green: exit 0, 99 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| arm that would exceed the envelope is not dispatched | `test_batch_that_exceeds_the_token_envelope_dispatches_nothing_and_keeps_its_slots` | W5-01-precheck | red (5) |
| atomic reservation in the accounting authority | `test_reservation_beyond_a_limit_writes_nothing` (`test_sqlite_aggregate_accounting.py`) | W5-01-atomic-owner | red (the W5-01 files alone stayed green, W5-01-atomic) |
| in-flight reservations never exceed the envelope | `test_reservations_plus_consumption_never_exceed_the_envelope_while_arms_are_in_flight` | W5-01-precheck, -atomic | stayed green: finding F-5 |
| candidate count enforced | `test_a_batch_that_would_cross_the_candidate_limit_is_refused_whole` | W5-01-candidates | red |
| execution count enforced | `test_batch_that_exceeds_the_execution_envelope_dispatches_nothing_and_keeps_its_slots` | W5-01-executions | red (3) |
| report shows and re-derives amounts | `test_report_shows_envelope_reserved_and_consumed_and_rederives_from_canonical_records` | W5-01-report | red (2) |

## AHS-W5-02 and W5-03

- Pre-change `72c01b84f0`; implementing commits `cf201a7bf5`.
- Put back: `A/adaptive_stopping.py`, `A/experiment_budget.py`, `A/owner_accounting_adapter.py`, `A/resource_economics.py`, `A/search_envelope.py`, `A/sqlite_trial_journal.py`, `intergrax/runtime/execution/budget/aggregate_accounting.py`.
- Removed (absent before): `A/economic_evaluation.py`, `A/experiment_allocation.py`, `A/search_budget_store.py`.
- Tests: `U/test_ahs_w5_02_03_allocation.py`.
- Red: exit 1, 1 error (absent). Green: exit 0, 3 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| allocation stays inside the envelope | `test_allocation_stays_inside_budget_and_cap_and_records_inputs` | W5-02-fit | red |
| allocation stays inside the trial cap | none | W5-02-cap | stayed green (53 tests): finding F-6 |
| no positive expected value is not dispatched; hopeless search stops | `test_no_positive_expected_value_is_not_dispatched_and_hopeless_search_stops` | W5-02-value | red |
| controller stops early | `test_controller_stops_early_without_dispatching_the_candidate` | W5-02-controller | red |
| stop on invalid candidate | `test_each_stop_condition` | W5-03-invalid | red |
| stop on safety failure | `test_failed_adversarial_case_is_a_safety_failure_even_without_budget` | W5-03-safety | red |
| stop on reached objective | `test_reached_objective_stops_exploration_but_not_the_composite_reevaluation` | W5-03-objective | red |
| dominated candidate gets no further trial | `test_dominated_candidate_gets_no_further_trial_and_keeps_its_evidence` | W5-03-dominated | red |
| a stop never discards completed evidence | `test_dominated_candidate_gets_no_further_trial_and_keeps_its_evidence` | none (no single guarding condition) | weak: asserts local history only |

Open: M-1 (the W2 controller takes the stop decision only before a batch).

## AHS-W5-04 and W5-05

- Pre-change `72c01b84f0`; implementing commits `cf201a7bf5`, `a71a56401c`.
- Put back: `A/adaptive_stopping.py`, `A/experiment_budget.py`, `A/owner_accounting_adapter.py`, `A/resource_economics.py`, `A/search_envelope.py`, `A/sqlite_trial_journal.py`, `intergrax/runtime/execution/budget/aggregate_accounting.py`.
- Removed (absent before): `A/economic_evaluation.py`, `A/experiment_allocation.py`, `A/search_budget_store.py`.
- Tests: `U/test_ahs_w5_04_05_economics.py`.
- Red: exit 1, 1 error (absent). Green: exit 0, 9 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| non-admitted surface rejected | `test_equal_quality_ranks_the_cheaper_first_and_refuses_other_surfaces` | W5-04-surface | red (ranking; no W5 test shows the static gate doing it) |
| non-admitted model rejected | `test_non_admitted_model_is_rejected_and_reported` | W5-04-model | red |
| non-admitted tool rejected | `test_recommendation_abstains` | W5-04-tool | red |
| recommendation changes no active configuration | `test_no_module_of_the_design_package_moves_a_status_or_a_pointer` (W6-01 file) | W6-01-negative | red; no W5 test states it |
| cheaper with equal quality ranks above | `test_equal_quality_ranks_the_cheaper_first_and_refuses_other_surfaces` | W5-04-cheaper | red |
| interval including zero is no demonstrated benefit | `test_interval_including_zero_states_no_demonstrated_benefit` | W5-05-overall | red (the metric-level guard alone stayed green, W5-05-zero-interval) |
| saving with unresolved quality loss is not a benefit | `test_saving_with_an_unresolved_quality_loss_is_not_an_overall_benefit` | W5-05-metric | red (2) |
| zero verified successes give undefined cost | `test_zero_successes_give_undefined_cost` | W5-05-zero-success | red |
| search cost re-derivable from canonical records | `test_interval_including_zero_states_no_demonstrated_benefit` | W5-05-searchcost | red |

## AHS-W6-01 to W6-04

- Pre-change `72c01b84f0`; implementing commits `0a33b69965`, `d6bba1b642`.
- Put back: `A/promotion_approvals.py`, `A/promotion_bridge.py`, `A/promotion_contracts.py`, `A/promotion_evidence.py`, `A/promotion_rollback_monitor.py`, `intergrax/runtime/adaptive/canary_traffic.py`, `intergrax/runtime/adaptive/profile_mutation_store.py`, `intergrax/runtime/adaptive/profile_resolution.py`, `intergrax/runtime/adaptive/profile_version_store.py`, `intergrax/runtime/adaptive/promotion_authority.py`, `intergrax/runtime/adaptive/verification_loop.py`, `intergrax/runtime/adaptive/verification_models.py`.
- Tests: `U/test_ahs_w6_01_single_promotion_path.py`, `U/test_ahs_w6_02_stage_evidence.py`, `U/test_ahs_w6_03_shadow_canary.py`, `U/test_ahs_w6_03_host_canary.py`, `U/test_ahs_w6_04_idempotent_activation.py`, `R/test_ahs_w6_candidate_authority.py`, `R/test_ahs_w6_workspace_operations.py`.
- Red: exit 1, 14 failed, 3 errors (mostly interface and absent; one assertion failure). Green: exit 0, 30 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| W6-01: no durable approval, refused | `test_without_the_governance_store_nothing_is_promoted` | W6-01-noapproval | red (2) |
| W6-01: approval of an earlier stage grants nothing | `test_every_stage_needs_its_own_approval` | W6-01-stagescope2 (W6-01-stagescope, a partial removal, stayed green: other bound fields) | red (2) |
| W6-01: no ADAS path activates without the authority | `test_no_module_of_the_design_package_moves_a_status_or_a_pointer` | W6-01-negative | red (also behavioural red at pre-change) |
| W6-02: missing item refused before submission | `test_a_missing_change_ticket_is_refused_before_submission` | W6-02-presubmit | red |
| W6-02: and by the authority | `test_incomplete_evidence_is_refused_by_the_authority_despite_an_approval` | W6-02-authority | red |
| W6-02: each stage, each mandatory attestation | `test_production_path_refuses_each_missing_mandatory_item_and_passes_when_complete` (`test_w6_promotion.py`) | W6-02-attestations | red (6) |
| W6-02: stable bundle digest | `test_the_digest_ignores_the_order_of_report_references` | W6-02-digest | red |
| W6-03: shadow has no external effect | `test_shadow_leaves_the_active_version_and_the_pointer_alone` | W6-03-shadow | red (registration only, B-3) |
| W6-03: unlisted tenant never gets the candidate | `test_an_unlisted_tenant_never_gets_the_candidate` | W6-03-unlisted | red |
| W6-03: canary needs an allow-list | `test_a_canary_without_an_allowlist_is_refused` | W6-03-noallowlist | red |
| W6-03: host cannot widen the canary | `test_a_host_percentage_above_the_approved_one_does_not_widen_the_canary` | W6-03-percent | red |
| W6-03: canary needs its own valid approval | `test_an_expired_approval_ends_host_canary_traffic`, `test_a_revoked_approval_ends_host_canary_traffic` | W6-03-hostapproval | red (2) |
| W6-03: guardrail abort restores and emits events | `test_guardrail_abort_restores_the_previous_version_and_emits_one_event_per_transition` | W6-03-events | red |
| W6-04: activated digest equals the approved one | `test_a_version_that_differs_from_the_submission_is_not_promoted` | W6-04-digest | red |
| W6-04: stale version refused | `test_stale_baseline_blocks_activation` (`test_w6_promotion.py`) | W6-04-stale | red |
| W6-04: repeat is idempotent | `test_a_repeat_returns_the_recorded_operation` | W6-04-repeat-all (W6-04-repeat, one guard, stayed green: reconciliation covers it) | red (2) |

Not mutated: "all runs LAB, no production traffic" (W6-03). Open: B-3 (no candidate is executed in shadow).

## AHS-W6-01..04 earlier suite (`test_w6_promotion.py`)

- Pre-change `72c01b84f0`; implementing commits `0a33b69965`, `d6bba1b642`.
- Put back: `A/promotion_approvals.py`, `A/promotion_bridge.py`, `A/promotion_contracts.py`, `A/promotion_evidence.py`, `A/promotion_rollback_monitor.py`, `intergrax/runtime/adaptive/canary_traffic.py`, `intergrax/runtime/adaptive/profile_mutation_store.py`, `intergrax/runtime/adaptive/profile_resolution.py`, `intergrax/runtime/adaptive/profile_version_store.py`, `intergrax/runtime/adaptive/promotion_authority.py`, `intergrax/runtime/adaptive/verification_loop.py`, `intergrax/runtime/adaptive/verification_models.py`.
- Tests: `U/test_w6_promotion.py`.
- Red: exit 1, 50 failed (interface and absent). Green: exit 0, 50 passed.

## AHS-W6-05

- Pre-change `72c01b84f0`; implementing commits `0a33b69965`, `c0e19dac6b`, `1a8e2f8eb7`, `2acd232733`.
- Put back: `intergrax/applications/_shared/environment_wiring.py`, `intergrax/memory/contracts/trusted_experience.py`, `intergrax/memory/stores/sqlite_trusted_experience_store.py`, `intergrax/memory/trusted_experience_service.py`, `A/experience_port_adapter.py`, `A/promotion_approvals.py`, `A/promotion_bridge.py`, `A/promotion_contracts.py`, `A/promotion_evidence.py`, `A/promotion_journal.py`, `A/promotion_rollback_monitor.py`, `intergrax/runtime/adaptive/canary_traffic.py`, `intergrax/runtime/adaptive/contracts.py`, `intergrax/runtime/adaptive/profile_mutation_store.py`, `intergrax/runtime/adaptive/profile_resolution.py`, `intergrax/runtime/adaptive/promotion_authority.py`, `intergrax/runtime/adaptive/signal_collector.py`, `intergrax/runtime/adaptive/signal_emission.py`, `intergrax/runtime/adaptive/verification_loop.py`, `intergrax/runtime/adaptive/verification_models.py`.
- Removed (absent before): `intergrax/memory/contracts/experience_quality.py`, `intergrax/memory/experience_quality.py`, `A/promotion_composition.py`.
- Tests: `U/test_ahs_w6_05_verification.py`, `U/test_ahs_w6_05_promotion_composition.py`.
- Red: exit 1, 2 errors (absent). Green: exit 0, 26 passed.

| Acceptance clause | Named test (green at candidate) | Guard mutation | Result |
|---|---|---|---|
| failing verification rolls back | `test_degraded_online_signals_after_activation_roll_back_despite_a_healthy_shadow_history` | W6-05-verifyrollback | red (2) |
| within the declared window | `test_a_failure_after_the_window_is_reported_without_rollback` | W6-05-window | red |
| manual rollback restores the previous version | `test_full_promotion_and_rollback_preserve_lineage` (`test_w6_promotion.py`) | W6-05-manualrollback | red |
| lineage records activation and rollback | `test_states_registration_and_workspace_pointer` (`test_w6_gap_closure.py`) | W6-05-lineage-registrations (the lineage test of `test_w6_promotion.py` stayed green, W6-05-lineage) | red (4) |
| restart resumes the verification | `test_a_restart_verifies_recorded_activations_under_the_same_authority` | W6-05-resume | red |
| restart finishes a pending rollback | `test_superseded_pending_rollback_is_reconciled` (`test_w6_legacy_data.py`) | W6-05-restartauthority-lg (W6-05-restartauthority on the verification file stayed green) | red (2) |

"Recovery grants no new authority" is asserted through the unchanged approval reference; no mutation gave recovery a new\nauthority, so that negative has no red run.

## Findings from the mutations (reported, not fixed)

| Id | Where | What | Needed |
|----|-------|------|--------|
| F-1 | W3-01, `CriterionEstimate` validator | no test of the model refusing an estimate without execution references | a direct negative test |
| F-2 | W3-04, baseline scenario results and baseline entry on the shared path | no test asserts they are in the report | an assertion in the W3-04 report tests |
| F-3 | W4-02, `experience_contracts.py`, `terminal_evidence_outcome is not EVALUATION_COMPLETE` | no test for "an incomplete search is not published" | a negative test with an incomplete outcome |
| F-4 | W4-05, `test_deletion_and_manual_quarantine_remove_from_retrieval` | quarantines before deleting, so it cannot show deletion removes from retrieval | split the two steps; other tests cover removal |
| F-5 | W5-01, in-flight envelope test | stays green without the precheck and the atomic token guard | find which guard it asserts, or make it cross the envelope |
| F-6 | W5-02, `elif given >= max_trials` (experiment budget) | the trial cap is untested | a test where only the cap stops allocation |

### Closure of the findings

The findings above are closed by tests; the text above records the state before them. `U` is
`tests/unit/runtime/adaptive/agent_design_search`. Each mutation removed the named guard, the test failed, the
guard was restored from `HEAD` and the four files passed again (45 passed). No mutation is committed and no
product file changed.

| Id | Test | Mutation result |
|----|------|-----------------|
| F-1 | `U/test_ahs_clause_gaps_evidence.py::test_a_known_score_without_execution_references_is_refused` | validator condition to `False`: red (did not raise) |
| F-2 | same file, `::test_the_shared_path_reports_the_baseline_and_its_scenario_results` | baseline `scenario_results=()`: red |
| F-3 | same file, `::test_an_incomplete_search_is_not_published` | outcome check to `False`: red (published) |
| F-4 | `tests/unit/memory/test_ahs_w4_05_quality.py::test_deletion_alone_removes_from_retrieval` | record removal disabled: red for `memory` and, separately, for `sqlite` |
| F-5 | `U/test_ahs_clause_gaps_budget.py::test_a_batch_that_would_cross_the_envelope_while_tokens_are_in_flight_reserves_nothing` | batch precheck call removed: red (an arm of the refused batch was reserved) |
| F-5 | same file, `::test_a_reservation_that_no_longer_fits_is_refused_atomically` | atomic token guard to `False`: red (the batch was dispatched) |
| F-6 | same file, `::test_the_allocation_dispatches_no_more_trials_than_the_open_cap` | cap branch to `False`: red for caps 0, 1 and 2 |

Direct tests for clauses that had none (`U/test_ahs_clause_gaps_boundaries.py`):

| Clause | Test | Mutation result |
|--------|------|-----------------|
| W2-06, W3 not bypassed | `::test_production_refuses_a_selection_with_one_robustness_gate_switched_off` | gate check removed: red for all three gates |
| W2-06, W5 not bypassed | `::test_production_refuses_a_volatile_budget_store_or_trial_journal` | both durability checks removed: red for both |
| W5-03, a stop keeps completed evidence | `::test_a_budget_stop_keeps_the_evidence_of_the_completed_trials` | trial journal write removed: red |
| W6-05, no new authority | `::test_a_restart_does_not_apply_an_activation_that_never_took_effect` | reconcile completes without the effect check: red |

## Clauses without a red run

- W4-04 measured effect over real searches: not measured at `153aab398c` (B-2). Measured since, twice; see
  "Repair batch".
- W2-06 (one controller call, per-stage records) and W6-03 (LAB only): only the absent or interface red of the
  package, or none. The W3/W5 bypass clauses of W2-06, the W5-03 and the W6-05 clauses have the guard mutations above.

## Repair batch (joined at `40d60032c6`)

Rows come from the commit history of the joined branch. "Committed before" means the failing test is its own commit
ahead of the fix; it shows the order of commits, and the red runs were not repeated for this record. "Made
afterwards" means the test followed the product code, so it has no red run.

| Finding, task | Red or witness commit | Fix commit | Red before or after the fix |
|---------------|-----------------------|------------|-----------------------------|
| B-1, W3-03: W2 assessor calls unaccounted | `f7d2b3d4d4` | `c89d656551` | committed before |
| M-1, M-2; W5-01, W5-03, W3-02: stops, pairwise wiring, injected money | `4051757c2d` | `c89d656551` | committed before |
| W5-01: a model call is reserved before dispatch | `16a50ed8bd` | `826ad5ca81` | committed before |
| M-5, W6-06: export needs an audited authorisation | `16a50ed8bd` | `c8e42e0dff` | committed before |
| W5-01, W5-03: default objective stop granularity | `f80f1f3149` | none (behaviour kept) | made afterwards |
| B-3, W6-03: approved candidate runs in LAB shadow | `039ca54200` | `fff0af6f3a` | committed before |
| M-5, W6-06: only the authorising service reaches the destructive operations | `327cc524cb` | none (service from `981d633792`) | made afterwards |
| m-3, W2-06: root execution of another tenant refused | `461024901e` | `dd9e1ae540` | committed before |
| W4-04: only a harmful counterexample blocks a task class | `aefed7b0c7` | `da54df59b5` | committed before |
| M-3, W2-06: one-call lifecycle on the production-registered Execution port | `04ec514081` | none (test change) | made afterwards |
| F-1 to F-6 and the boundary clauses, W2-09 | `6e6aa29f2e` | none (tests only) | made afterwards; guard mutations above |
| W6-06: the composed LAB W2 controller can authorise export | `1e5c9b55c2` (interface red, `TypeError`) | `617f6205a9` | committed before |

W4-04 measured effect (details in `ahe_w4/AHS_W4_04_EXPERIENCE_EFFECT_RECORD.md`). `83c212e6f3` added the runner; it
is not a red test. Both runs use a deterministic LAB model and are no evidence of a W7 gain.

| Design | Measured commit | Effect, interval | Regressions | Reading |
|--------|-----------------|------------------|-------------|---------|
| `AHS-W4-04-LAB-1` | `fbec257bc5` | 0.0, [0, 0] (the arm with retrieval dispatched nothing) | 0 | `no_effect_shown` |
| `AHS-W4-04-LAB-2` | `3c8515e5ee` | 0.06875, [0.0231, 0.1144] | 1 (`m06`, adversarial) | `no_effect_shown` |

Limits of the joined code:

- Aggregate admission is atomic only within one owner instance, not across processes.
- Shadow sees effects only at `RuntimeToolInvoker`.
- Under a robustness policy every counterexample counts as harmful.
- An export without a composed authorizer is refused.

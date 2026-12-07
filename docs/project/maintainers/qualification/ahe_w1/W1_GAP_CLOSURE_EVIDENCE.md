# AHE W1 gap closure evidence (T-IGX-230-A)

Implementation evidence under mandate M-004. It issues no qualification, certification or acceptance verdict and changes no historical FAIL.

Base: `784eaef8d87da576dcc98eeb52d999ac18050c32`. Local runs on Windows, Python 3.12, no model-provider calls.

## Architecture 5.30: executed witnesses

`I` = `tests/integration/runtime/adaptive/agent_design_search/`. `MIN` = `I/test_minimum_adaptive_loop.py`, `W530` = `I/test_w1_section_530_witnesses.py`.

| Row | Witness |
|---|---|
| Distinct execution identities, markers lost / preserved, SELECT_CANDIDATE, archive, no promotion | `MIN::test_positive_witness_arm_markers_ids_reload_and_no_promotion` |
| Canonical LAB root, multi-agent graph, composer consumes the arm configuration, same dataset and evaluators, arms differ only in merge strategy | `W530::test_both_arms_run_the_multi_agent_graph_and_compose_under_their_own_configuration` |
| Independent deterministic evaluation distinguishes the arms | `W530::test_archived_outputs_alone_reproduce_the_evaluation_that_distinguishes_the_arms` |
| No external effects (socket connect and name resolution blocked) | `W530::test_positive_and_negative_loops_open_no_external_connection` |
| N01 foreign tenant, N02 foreign workspace, before dispatch | `W530::test_foreign_objective_scope_dispatches_nothing_on_the_canonical_root` |
| N03 invalid configuration | `MIN::test_invalid_configuration_dispatches_baseline_only` |
| N04 missing mandatory evaluation evidence | `W530::test_missing_mandatory_evaluation_evidence_prevents_selection_on_the_canonical_root` |
| N05 missing resource accounting | `W530::test_missing_baseline_accounting_prevents_the_candidate_root` |
| N06 exhausted budget | `MIN::test_exhausted_budget_prevents_second_dispatch` |
| N07 cancellation | `MIN::test_cancel_between_arms_prevents_candidate_dispatch` |
| N08 ABSTAIN | `MIN::test_abstain_unacceptable_baseline_and_candidate` |
| N09 RETAIN_BASELINE | `MIN::test_insufficient_improvement_retains_baseline_strictly` |
| N10 archive survives restart (read and digest-verified in a new process) | `W530::test_archive_evidence_is_readable_and_verifiable_in_a_new_process` |
| Section 5.29: controller imports no agent, provider or tool module | `W530::test_controller_imports_no_agent_provider_or_tool_module` |

The external-connection witness covers the positive loop; negative loops dispatch a subset of the same path.

## Audit findings: state for disposition

| Finding | State after this package | Decision still owed |
|---|---|---|
| AUD-09 | No certification SHA exists, so no run can be attached to one. `tests/unit/governance/test_pfp_post_freeze_policy_gate.py::test_git_failure_is_an_error` passes at the base SHA. `ENT-A-PRD-01` was not re-run (outside the ADAS paths). | Completed CI and enterprise audit on the certification SHA, or owner disposition |
| AUD-11 | Unchanged. History is not rewritten. This package adds no tool attribution. | Operator disposition |
| AUD-12 | The argument-only 5.30 rows now have executed witnesses (table above). The merge order of PR #865 and PR #879, CP01 and the red CI of AHE-0005 stay as recorded. | Authorized disposition of the process noncompliance |
| AUD-13 | The bridge keeps the observed strategy on mismatch. The product profile resolver applies `merge_strategy`, witnessed by `W530::test_arm_configuration_composed_by_the_product_profile_resolver_reaches_the_composer`. | No production `AdasRootExecutionPort` (R-11, Execution owner, needed before W7) |

## Residuals

- G-SC: ADAS dispatches per-scenario inputs to a port that declares `dispatches_scenarios`, and evaluates each output. The witness port is test-owned; running scenarios as child work of one canonical root belongs to the R-11 composition.
- G-EV: token counts stay not re-derivable (no canonical per-execution usage record is reachable from ADAS). Baseline profile records stay tenant-scoped.
- G-EV: output texts are stored in the LAB archive; use outside LAB needs a data classification decision.

## Regression results

- `tests/unit/runtime/adaptive`, `tests/integration/runtime/adaptive`, `tests/unit/applications/test_adaptive_orchestration_merge_strategy.py`: 625 passed, 1 failed (`test_nexus_adaptive_signal.py` calls `NexusLoop.handle_task` without `run_id`; file and Nexus loop untouched).
- Unit files for experiments, evaluation and execution budget (outside `adaptive/`): 626 passed, 11 failed, none in code touched here: 7 `ai_incident_investigation` scenario tests (`ScenarioRuntimeComposition` has no `nexus_loop`), 2 `ue_8b` budget architecture gates, 2 `tests/unit/scripts` budget checks.

# ECS-S1-11 evidence: governance input limits fail closed

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S1-11. Evidence class: V-PROD. Base revision: `0e02bf67d` (origin/development, includes ECS-S1-09).

## Finding (I-9 Existing Code First)

Four of the five acceptance clauses were already met by product code and only lacked a single named test per limit on the strict composition. One was not met: a run without configured thresholds left no durable per-run evidence of their absence (only one composition-time log line, with no run identity).

Existing owners (no parallel mechanism):

- `intergrax/runtime/governance/post_run_governance_binding.py`: `_unsupported_rules` (rules needing LLM/tool counts, which are not persisted, are rejected in `PostRunGovernanceBinding.__post_init__`), exact-type check of `ExecutionPolicyConfig` (a subclass adding artifact rules is rejected), `failure_reason` (`max_steps` with no recorded steps returns `no step evidence for max_steps`; a BLOCK verdict fails the run).
- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py`: rejects unjudgeable history ratios, requires `block_on_breach=True` when a threshold is set, and `compose_strict_post_run_governance_from_settings` raises when a policy config or path is absent.
- Defaults: `ExecutionPolicyConfig` and `HistoryPolicyConfig` fields default to `None` (`fail_on_answer_change` and `block_on_breach` to `False`). A grep of `intergrax/runtime/governance` and the strict composition found no numeric threshold default.

## Clause to test map

New tests: `tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py` (real strict composition, real SQLite stores, real `NexusLoop` behind `UnifiedTaskRunner`). Threshold values in tests are test-only (`max_steps=1`, `rule=1`).

| Acceptance clause | Test |
|---|---|
| limit 1, replay steps: BLOCK | `test_rule_needing_replay_steps_is_blocked_when_the_trace_has_none` (reason `no step evidence for max_steps`, no run record saved) |
| limit 1, replay steps: rejection at composition | `test_rule_needing_unpersisted_counts_is_rejected_at_composition[max_total_tokens, max_llm_call_delta, min_tool_calls]` |
| limit 2, absent defaults | `test_no_threshold_has_a_default_value`, `test_settings_without_configured_policies_are_rejected` |
| limit 3, artifact metadata: rejection | `test_rule_needing_artifact_metadata_is_rejected_at_composition` (config subclass with an artifact rule) |
| configured breach BLOCKs | `test_configured_threshold_breach_blocks_the_real_run` (real loop, `Too many steps`, FAILED, answer withheld) |
| absence recorded in run evidence | `test_run_record_persists_the_configured_thresholds_or_their_absence` (real strict run; the run record read back from `records.db` through a fresh store, keyed by tenant and run, has `metadata == {"configured_thresholds": []}`; with a test-only `max_steps` it lists `max_steps`) |
| no default threshold value in code | `test_no_threshold_has_a_default_value` plus grep above |
| pre-execution authorization and admission in force (regression) | `test_recorded_run_still_refuses_accept_follow_on_before_execution` (strict binding), dim15 admission gate file (8 passed) |
| budget in force (regression) | `test_run_budget_limit_still_blocks_with_the_binding_armed` (real strict loop with `RunBudget(max_llm_calls=1)`; consuming two calls from the active ledger raises `ExecutionBudgetError` out of the run and no run record is saved) |
| R07 artifact, receipt, bundle ownership unaffected | no file of those owners touched; `tests/unit/applications/test_run_artifact_bundle_builder.py` (2 passed) |

No existing budget test covers the strict path with the binding armed (the grep hits are external-provider, no_ci or non-strict files), so the budget regression test above was added.

Existing strict-composition tests for the same limits remain: `applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py` (27 passed).

## Red/green

Red (durable-evidence test against the product code before the second fix): `uv run pytest tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py -q` exit 1, `2 failed, 9 passed`; failing tests `test_run_record_persists_the_configured_thresholds_or_their_absence[replay0-expected0]` and `[None-expected1]` (stored metadata was not the threshold set). An earlier red/green used a process log line; the coordinator rejected it as not run evidence, so it was removed.

Fix: `PostRunGovernanceBinding.failure_reason` writes `metadata={"configured_thresholds": [...]}` into the `RunRecordDTO` it already saves per run; the SQLite run record store already persists `metadata` in the row keyed by tenant and run. The sink is the run record, not the governance fact, so the evidence digest and idempotency key are unchanged. An empty list means no threshold was configured. The threshold-name helper is the public `configured_thresholds` in the binding module and the host composition imports it in place of its private copy. No rule, rejection or BLOCK path changed.

Green: the same command, exit 0, `12 passed` (includes the budget regression test).

## Results

One pytest invocation per file, no `-n`.

| Command | Exit | Result |
|---|---|---|
| `uv run pytest tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py -q` | 0 | 12 passed |
| `uv run pytest tests/qualification/prod_q/test_prod_q_ec06_strict_post_run_governance_nexus_loop.py -q` (ECS-S1-09 regression) | 0 | 11 passed |
| `uv run pytest tests/unit/runtime/governance/test_post_run_governance_binding.py -q` | 0 | 21 passed |
| `uv run pytest applications/governed_contractor_application/tests/host/test_strict_post_run_governance_composition.py -q` | 0 | 27 passed |
| `uv run pytest tests/unit/runtime/execution/test_post_run_governance_host_passthrough.py -q` | 0 | 11 passed |
| `uv run pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_c_dim15_integrated_execution_admission_gate.py -q` | 0 | 8 passed |
| `uv run pytest tests/unit/applications/test_run_artifact_bundle_builder.py -q` | 0 | 2 passed |
| `uv run ruff check` / `ruff format --check` on changed files | 0 | clean |

## Product files touched

- `intergrax/runtime/governance/post_run_governance_binding.py` (public `configured_thresholds`, thresholds persisted in the run record metadata)
- `applications/governed_contractor_application/host/strict_post_run_governance_composition.py` (uses the shared helper; private copy removed)

Test file added: `tests/qualification/prod_q/test_prod_q_ecs_s1_11_governance_input_limits.py`.

## D-1 statement

No production threshold value was chosen, proposed or defaulted. All thresholds stay operator-supplied (`settings.post_run_replay_policy_config`, `settings.post_run_history_policy_config`); absence is rejected at composition when the config object is missing, and a config with every threshold unset is persisted in the run record as an empty `configured_thresholds` list. Test values are test-only. The values and any change of the initial actions remain with the Operator.

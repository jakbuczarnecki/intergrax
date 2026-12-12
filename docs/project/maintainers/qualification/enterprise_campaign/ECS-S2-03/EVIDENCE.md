# ECS-S2-03 Per-path production delta and replay gates - re-pin record

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-03; requirement R11)
- Measurement before this change: `a93c9bf74` (six red gates, 529 unscoped paths then; 789 at `13923c024`).
- Re-pin base: `4cc2afcb9f384ca3ab8a3b541b22d408307167a2` (`development`; first recorded at `13923c024`, moved forward, see "Base advance"). This record is the PR description's source.
- Dependencies: ECS-S1-13 accepted; ECS-S2-01 acceptance met (see `../ECS-S2-01/EVIDENCE.md`).
- Operator decision 2026-12-11: take the recommended option (re-pin, honest re-accounting, no weakening). The
  specification wording ("DUP-X pin kept") is amended in a separate Operator-tier pull request that this change
  depends on for the acceptance text; no qualification status is set here.

## Independent replay: NOT RUN

No independent replay was run for any commit after `4dc76c0ea`. No PASS is claimed for the window below. The replay
of that window is done later by ECS-S5-36 and the change-impact classes `TARGETED_REPLAY` / `FULL_REQUAL_REQUIRED`.

## What moved

| Item | Before | After | Why |
|---|---|---|---|
| `DUP_X_ACCEPTANCE_SHA`, `_DUP_X_PIN` | `a7d83925b` | unchanged | still the acceptance basis the scoped dispositions are checked against |
| `REPLAY_X_REPIN_BASE_SHA` (new) | - | `4cc2afcb9` (was `13923c024`) | base of the "no unscoped production delta" counts: `test_replay_x_prod_delta_empty_since_dup_x`, `historical_evidence_invalidation_violations`, VBN counter |
| `REPLAY_X_LAST_REPLAYED_HEAD_SHA` (new) | - | `4dc76c0ea` | the last recorded replay head (EC03 replay; its delta since the DUP-X pin had 5 unscoped paths, the five residuals) |
| four stale scoped paths (six rows) | scoped | removed | files moved away, see below |

Why the base moved: the production delta since the DUP-X pin grew with every later change (1336 paths at
`13923c024`, 789 not in the scoped set; 641 even when counted from `5d0b6c67b`, the LKW head, which qualifies one
path only). Per-path owners and witnesses for them were not feasible, and listing them as scoped would have been a
weakening. No development commit after `4dc76c0ea` has an independent replay.

What leaves the live delta: the 960 production paths of `4dc76c0ea..13923c024` (2008 commits; 787 of them not in
the existing scoped rows: `intergrax` 543, `applications` 225, `agents` 19). Each path is listed in
`REPLAY_REPIN_WINDOW.json` with status, first and last origin commit, commit count and renamed-from. They are
inventoried, not accepted. The older window `a7d83925b..4dc76c0ea` stays accounted by the existing scoped rows
(556 paths, 5 unscoped = the residuals).

Counting from the new base keeps the gate live: any production change after `13923c024` that is not scoped fails
`test_replay_x_prod_delta_empty_since_dup_x` and the historical invalidation counter again.

## Six stale scoped rows

`scoped_path_not_in_prod_diff` listed paths the diff reports only under their new name. They are not net-zero
(they existed at the pin and are gone at `development`), so the check stays; the rows were removed, no disposition
is carried to the new names (the new names are in the window inventory):

| Removed row path | Rows | Now |
|---|---|---|
| `intergrax/cli/doctor_diff_app.py` | PRE-ENT 034-B, W06 | `intergrax/applications/cli/doctor_diff_app.py` (R095) |
| `intergrax/cli/doctor_health_app.py` | PRE-ENT 034-B, W06 | `intergrax/applications/cli/doctor_health_app.py` (R092) |
| `intergrax/applications/_shared/harness_auth.py` | W06 | `intergrax/http_auth/harness_auth.py` (R086) |
| `intergrax/harness/app.py` | W06 | `intergrax/applications/harness/app.py` (R095) |

Moved by `b7b6dce70` (AFS-W3G-09, #1543) and related later changes.

## Unchanged

No assertion, gate or negative control is removed or relaxed. The one control edit: the "residual not exempt from the
historical invalidation gate" control also patches the new `_REPIN_BASE`, so its seeded violation still fails.
Added: `test_roadmap_replay_x_repin_window.py` (window inventory complete, origin commits inside the window, no
replay PASS claimed; negative controls: dropped path, invented path, foreign commit, PASS claim, base tamper).

## Base advance (`13923c024` -> `4cc2afcb9`)

`development` moved after the first re-pin: `6003cb0db` (AFS-W3-19, #1627) changed `intergrax/contracts/runtime_execution_context.py`
and `intergrax/runtime/events/context_skill_recording.py`, so `test_replay_x_prod_delta_empty_since_dup_x` and the
invalidation counter were red again on `development`. The same re-pin decision was applied again: the base is the
current `development` head, the two paths and 22 commits are added to `REPLAY_REPIN_WINDOW.json` (962 paths, 789 not in
the scoped rows, 2030 commits), inventoried and not accepted. Any production change after `4cc2afcb9` fails the gate again.

## Five former LKW residuals: root cause and settlement

The three witness modules were run on `4cc2afcb9` (`uv run pytest` on the three files, one run): 17 passed, 0 failed.
No node is red. There is no product defect and no wrong test: the `witness=RED` marks were stale (recorded at the
EC03 replay head `4dc76c0ea`, not re-run after later work on `development`). No witness was changed, skipped or marked
xfail; no production file changed.

The five rows are now `witness=PASS`. They are scoped with the path-exact head `EC03_RESIDUAL_SETTLEMENT_HEAD` =
`4cc2afcb9` (the revision the witnesses ran at; same pattern as the LKW path head), never with the stale EC03 head;
`scoped_prod_delta_disposition_violations` rejects a settled path with any other head and any other path with this head.
This is a witness run, not an independent replay.

## Per-path delta table, 26/26

Owner = ticket(s) in the row disposition (`EC04-DELTA-02 OD-EC-02-02 A`).

| Path | Owner provenance | Witness | Result | Revision |
|---|---|---|---|---|
| `applications/governed_contractor_application/host/environment_profile.py` | T-IGX-082-A.md, T-IGX-083-A.md | `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | PASS | `4cc2afcb9` |
| `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | T-IGX-082-A.md, T-IGX-083-A.md, T-IGX-097-B.md | `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | PASS | `4cc2afcb9` |
| `applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py` | T-IGX-075-D.md | `applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py` | PASS | `5d0b6c67b` |
| `intergrax/applications/_shared/reliability_wiring.py` | T-IGX-076-A.md | `tests/unit/applications/test_harness_reliability_wiring.py` | PASS | `4dc76c0ea` |
| `intergrax/applications/_shared/skill_bridge_wiring.py` | T-IGX-076-A.md, T-IGX-080-A.md | `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py` | PASS | `4dc76c0ea` |
| `intergrax/applications/contracts/environment_profile/presets.py` | T-IGX-080-A.md | `tests/unit/applications/test_orchestration_environment_presets.py` | PASS | `4dc76c0ea` |
| `intergrax/fastapi_core/app_factory.py` | T-IGX-097-A.md | `tests/unit/api/fastapi_core/test_app_factory_lifecycle.py` | PASS | `4dc76c0ea` |
| `intergrax/integrations/providers/message_bus/celery/config.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py` | PASS | `4dc76c0ea` |
| `intergrax/queueing/worker/dispatcher.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py` | PASS | `4dc76c0ea` |
| `intergrax/integrations/providers/vector_store/milvus/rag_store.py` | T-IGX-076-A.md | `tests/unit/rag/vectorstore/test_af_a_strict_vector_store_composition.py` | PASS | `4dc76c0ea` |
| `intergrax/integrations/providers/vector_store/weaviate/rag_store.py` | T-IGX-076-A.md | `tests/unit/rag/vectorstore/test_af_a_strict_vector_store_composition.py` | PASS | `4dc76c0ea` |
| `intergrax/memory/contracts/provider_durability_evidence.py` | T-IGX-076-A.md | `tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py` | PASS | `4dc76c0ea` |
| `intergrax/runtime/nexus/session/document_store_session_storage.py` | T-IGX-076-A.md | `tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py` | PASS | `4dc76c0ea` |
| `intergrax/prompts/registry/pin_config.py` | T-IGX-076-A.md | `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py` | PASS | `4dc76c0ea` |
| `intergrax/skills/execution_binding.py` | T-IGX-076-A.md | `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py` | PASS | `4dc76c0ea` |
| `intergrax/skills/instruction_policy_pins.py` | T-IGX-076-A.md | `tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py` | PASS | `4dc76c0ea` |
| `intergrax/prompts/registry/yaml_registry.py` | T-IGX-076-A.md | `tests/unit/prompts/registry/test_yaml_registry.py` | PASS | `4dc76c0ea` |
| `intergrax/queueing/providers/document_store/durable_wake_task_queue.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py` | PASS | `4dc76c0ea` |
| `intergrax/queueing/providers/document_store/task_row_lease.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py` | PASS | `4dc76c0ea` |
| `intergrax/queueing/worker/execution.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py` | PASS | `4dc76c0ea` |
| `intergrax/queueing/worker/registry.py` | T-IGX-076-A.md | `tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py` | PASS | `4dc76c0ea` |
| `intergrax/runtime/enterprise_reliability/default_provider_invocation_recovery_policy.py` | T-IGX-076-A.md | `tests/unit/runtime/enterprise_reliability/test_arch_freeze_076_f_unknown_recovery_policy.py` | PASS | `4dc76c0ea` |
| `intergrax/runtime/execution/lab_reference_agent_runtime.py` | T-IGX-043-A.md | `tests/unit/agents/test_reference_harness_strict.py` | PASS | `4cc2afcb9` |
| `intergrax/runtime/nexus/agents/reference_harness_runtime.py` | T-IGX-076-A.md | `tests/unit/agents/test_reference_harness_strict.py` | PASS | `4cc2afcb9` |
| `intergrax/scaffold/canonical_host_templates.py` | T-IGX-076-A.md | `tests/unit/applications/test_scaffold_product_lifecycle.py` | PASS | `4cc2afcb9` |
| `intergrax/skills/resolver.py` | T-IGX-076-A.md | `tests/unit/skills/test_skill_resolver.py` | PASS | `4dc76c0ea` |

Result source: `ec03_batch_witness` over `EC03_PROD_DELTA_BATCHES`; `ec03_residual_scoped_paths()` is empty,
`ec03_accepted_scoped_paths()` has 26 paths. Revision = qualification head of the scoped row: `4dc76c0ea` (EC03 replay
head) for 20 paths, `5d0b6c67b` (owner witness settlement) for the LKW path, `4cc2afcb9` for the five settled paths.

## Unchanged and controls

DUP-X acceptance pin `a7d83925b` unchanged. No gate or negative control removed or relaxed. The residual controls
(`residual not exempt from historical invalidation gate`, `residual path cannot be scoped` with stale, cross-path and
unauthorized heads) now run over the five settled paths and force them residual again (residual set patched, path
removed from the scoped set), so their seeded violations still fail. New controls: parser maps `RED` to residual,
any non-PASS batch stays unaccepted and unscoped, the settlement head is path-exact.

## Gate run

Files named on the command line, one run: the six `roadmap_replay_x` test files (`test_ec03_prod_delta_disposition`,
`b6_r2_reconciliation`, `closure_counter_integrity`, `mechanical_exit_gates`, `repin_window`, `scoped_path_net_zero`)
and the three witness modules. No production path changed, so the compat-x repin-delta file was not re-run and needs
no re-pin.

## Acceptance

| Criterion | State |
|---|---|
| 26/26 paths have owner provenance and passing witnesses | Met (table above; 26 PASS, 0 residual) |
| Both historical invalidation gates and all mechanical gates exit 0 | Met on the advanced base (see Gate run) |
| Each negative control fails | Met (seeded violations fail) |
| Each of the five LKW residuals carries a justification accepted by its owner | Discharged by absence: no residual exists, so no justification is needed. No owner acceptance is written or claimed here. |

Independent replay of `4dc76c0ea..4cc2afcb9` not run; no qualification status set.

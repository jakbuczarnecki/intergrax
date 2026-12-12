# ECS-S2-01-RP3 COMPAT-X re-pin 3 and REPLAY-X production-delta rows - record (2026-12-12)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md
  (ECS-S2-01 R10, acceptance C-GATE, invariant I-3, rule Q6).
- Base revision (`development`): `5da1f1462bfc8168581bba5ccc2b21e5b0f11160` (contains `8120018b3`, #1717).
- Merged before delivery: `development` at `cee8531e6b5f5fafca20ce15b47c2d618cd861a4` (#1726), which adds #1725 (`b1d6fa20b`).
- Last re-pin: REPIN_2.md (#1693, merge `121b20632`), measured at `d0f2a205eba21aa52e36baac7816b1afe5bf15bc`.
- `REPIN_2.md` and `REPIN_2_INDEPENDENT_VERDICT.md` are not edited. This record was produced by the implementer; it
  is not an independent verification.

## Which count is the true one (registry state)

An independent verifier saw `raw_candidates 7588 != 7585` when the file `test_compat_x_pdc_x_p7_repin_delta.py` ran
together with other files, and 7585 when it ran alone. Findings:

- The inventory is built by `build_closed_world_report`. Three of its five sources read the process-global payload
  registry (`list_registered_payload_schema_ids`, discovery kind `event.payload`) and the contract and runtime
  registries; the other two walk fixed source roots under `intergrax/` (`_DISCOVERY_ROOT_REL_PATHS`). A `build/`
  directory or any other untracked file outside those roots is not scanned; a stray `.py` inside a root would be.
  The worktree of this record had no untracked file (`git status` clean).
- The payload registry is mutated by imports. `intergrax.runtime.security.security_audit_trail` registers
  `security.audit_entry.v1` as an extension schema at import time (module level, line 270), and other modules
  register extension schemas from functions. Pytest imports every test module of the session at collection time,
  so any collected file that imports such a module adds `event.payload.<id>` raw candidates before the first test
  runs.
- Measured, fresh process (a new `python` process, only the classifier imported), at the base tree: raw 7585,
  surfaces 2086, exclusions 5499, legacy-projected 1989, fingerprint `7d517b61...`, unclassified 0. Importing
  `security_audit_trail` alone: 7586. Collecting `test_ac4_phase9_production_composition_e2e.py` adds
  `security.audit_entry.v1` (+1).
- Reproduced with pytest at the base: `test_compat_x_pdc_x_p7_repin_delta.py` alone: 24 passed, 1 failed (the stale
  `retry_engine` id, see below, not a count). The same file together with `test_queue_worker_active_work_wiring.py`,
  `test_ac4_phase9_production_composition_e2e.py`, `test_rw_supply_host_strict_security_composition.py` and
  `test_ec03_prod_delta_disposition.py`: 6 failed, 75 passed; the failing assertion reads `7586 != 7585` (the verifier
  saw 7588: the number depends on which test modules are collected and which registrars have run).
- Conclusion: the true value for the committed tree is the fresh-process value, 7585. It is the value of the base
  worktree at `d0f2a205e`, and of the classifier run in isolation. The pins are not polluted. The gate itself is order
  and collection dependent: that is a defect of the classifier (it reads process-global registry state), which this
  task may not change. Reported as a finding below; no pin was set to a polluted value.

## Measured inventory delta (REPIN_2 measurement to base)

Both inventories were built with the same unchanged classifier in two worktrees (base `5da1f1462` and
`d0f2a205e`), each in a fresh process, scratch script `.tmp/session/rp3/dump.py`. The inventory at `d0f2a205e`
reproduces the REPIN_2 pin (raw 7585, surfaces 2086, exclusions 5499, legacy-projected 1989, fingerprint `7d517b61...`).

| Counter | REPIN_2 | Base (RP3) |
|---|---|---|
| raw candidates | 7585 | 7585 |
| remainder raw candidates | 7584 | 7584 |
| semantic surfaces | 2086 | 2086 |
| legacy-projected surfaces | 1989 | 1989 |
| exclusions | 5499 | 5499 |
| `compat.shim` candidates | 512 | 512 |
| unclassified candidates | 0 | 0 |
| remainder fingerprint | `7d517b61...` | `7d517b61...` |

Added and removed candidates: none. Added and removed surfaces: none. Discovery counts per kind: identical. The
classifier sources were not touched by this record (the only classifier-adjacent change since REPIN_2 is the F1 fix
of #1714 in `_compat_x_event_evolution_inventory.py`, merged earlier and not part of this diff).

Nine wire exclusion ids moved by line only (no id added or removed in substance), in four files:

| File | Cause | Ids (old to new) |
|---|---|---|
| `intergrax/applications/_shared/strict_serving_package_trust.py` | `ab8f14013` (#1692, publisher keys in the trust file) | `model_validate_json` 59:1 to 93:1 |
| `intergrax/runtime/architecture/online_evaluation_registry.py` | `ab8f14013` (#1692, unified refusal of an unreadable id) | `model_dump` 95:1 to 99:1, `model_validate` 97:2 to 101:2, `model_validate_json` 305:3 to 303:3, `model_dump_json` 309:4 to 307:4 |
| `intergrax/runtime/capacity/events.py` | `997845b37`, `d30d10d4e` (#1704, AFS-W2-09 capacity events) | `model_dump` 56:3 to 108:3, 76:1 to 124:1, 158:2 to 190:2 |
| `intergrax/runtime/nexus/retry/retry_engine.py` | `6ea648946` (#1708, production posture) | `model_validate` 191:1 to 205:1 |

Classification on the merits: no new versioned or persisted surface, no schema or version constant, no shim. The
only candidates the inventory could have gained from these commits are wire exclusions, and those only moved. #1708,
#1715 and #1717 add keyword-only parameters with defaults (`production_mode`) and a required field of the planning
spec; they are not compatibility aliases or shims. No real compatibility defect and no unapproved shim was found in
the delta. The paths read for this: all 43 product paths changed since `d0f2a205e` (see the path table).

Observation (not a finding of this delta): `ECS-S5-13-RES` (#1692) changed the operator trust file to require
`publisher_keys`, and #1708/#1715/#1717 make the production posture reach planner, retry and handoff selection.
These are fail-closed behaviour changes, which the COMPAT-X inventory does not measure.

## Changed pins

- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`: measurement revision to the base; one id replaced in
  `added_exclusion_ids` (`retry_engine.py` `model_validate:191:1` to `:205:1`), the only stale id: the file failed
  `test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone` at the base. No group is added;
  the attribution group list in `test_compat_x_pdc_x_p7_repin_delta.py` is unchanged (every id keeps its existing
  group), the file is not edited.
- `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`: measurement revision to the base and a
  comment. The counters are unchanged because the measured values are unchanged.
- `COMPAT_EXACT_DELTA.json` (this directory): `inventory_repin` is `ECS-S2-01 RP3` with the nine line moves, no added
  or removed candidate; REPIN_2 is nested as `previous_repin`.

No gate, assertion, tolerance or negative control is removed or relaxed. Classifier sources are not touched.

## REPLAY-X production-delta rows

Paths: `git diff --name-only d0f2a205e..5da1f1462 -- intergrax agents applications` lists 43 paths (35 of them since
the REPIN_2 merge `121b20632`; the other eight were changed between `d0f2a205e` and it). Each path was checked for a row
written for its latest change: the row exists and its qualification head contains the latest commit of the path, or the
row names that change. 19 rows for 18 paths were added (plus 6 for #1725, see the update below) in
`tests/qualification/roadmap_replay_x/_ecs_s2_01_rp3_prod_delta.py` (head = the base; the product tree of the base is the
tree of this branch), wired in `_prod_delta_disposition.py`. `graph_executor.py` has two rows (#1708 and #1715).

| Path | Latest commit | Row |
|---|---|---|
| `applications/governed_contractor_application/deploy/linux/single-node-production-profile-v1/intergrax-gca-strict-production.env.example` | `ab8f14013` | new RP3 row; witness `tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py` |
| `applications/local_workspace_application/tests/model_runtime/test_model_runtime_proof.py` | `b3b01b9bb` | existing row covers the latest change |
| `intergrax/agent_distribution/admin_service.py` | `ab8f14013` | new RP3 row; witness `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py` |
| `intergrax/agent_distribution/revision_trust_admission.py` | `ab8f14013` | existing row covers the latest change |
| `intergrax/applications/_shared/business_outcome_webhook_verifier.py` | `ac91518e1` | existing row covers the latest change |
| `intergrax/applications/_shared/deploy_activate_pipeline.py` | `ab8f14013` | new RP3 row; witness `tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py` |
| `intergrax/applications/_shared/harness_meaningful_side_effect_authorization_wiring.py` | `10cf9808a` | existing row covers the latest change |
| `intergrax/applications/_shared/host_orchestration_environment_resolution.py` | `8120018b3` | new RP3 row; witness `tests/unit/applications/test_ecs_x_posture_host_planner.py` |
| `intergrax/applications/_shared/queue_active_work.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/applications/_shared/queue_worker_wiring.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/applications/_shared/scaling_wiring.py` | `d30d10d4e` | existing row covers the latest change |
| `intergrax/applications/_shared/strict_production_serving_launcher.py` | `ab8f14013` | existing row covers the latest change |
| `intergrax/applications/_shared/strict_serving_package_trust.py` | `ab8f14013` | existing row covers the latest change |
| `intergrax/applications/_shared/venv_bundle_runtime_agent_factory_resolver.py` | `10cf9808a` | existing row covers the latest change |
| `intergrax/contracts/host_orchestration_environment.py` | `8120018b3` | new RP3 row; witness `tests/unit/applications/test_ecs_x_posture_host_planner.py` |
| `intergrax/fastapi_core/execution/adapters/in_flight_adapter.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/integrations/_shared/circuit_breaker.py` | `d892f1f79` | existing row covers the latest change |
| `intergrax/integrations/providers/embedding_provider/ollama/register.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/integrations/providers/embedding_provider/openai/register.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/integrations/registry/catalog.py` | `b5e584631` | existing row covers the latest change |
| `intergrax/integrations/registry/circuit_breakers.py` | `d892f1f79` | existing row covers the latest change |
| `intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json` | `7a0a44e65` | new RP3 row; witness `tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py` |
| `intergrax/platform/enterprise_audit/impact_map.py` | `7a0a44e65` | new RP3 row; witness `tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py` |
| `intergrax/runtime/architecture/online_evaluation_registry.py` | `ab8f14013` | new RP3 row; witness `tests/unit/runtime/security/test_rw_supply_fail_open_set.py` |
| `intergrax/runtime/capacity/collector.py` | `997845b37` | existing row covers the latest change |
| `intergrax/runtime/capacity/evaluator.py` | `997845b37` | existing row covers the latest change |
| `intergrax/runtime/capacity/events.py` | `d30d10d4e` | existing row covers the latest change |
| `intergrax/runtime/capacity/governance.py` | `997845b37` | existing row covers the latest change |
| `intergrax/runtime/capacity/provisioner.py` | `997845b37` | existing row covers the latest change |
| `intergrax/runtime/capacity/scheduler.py` | `997845b37` | existing row covers the latest change |
| `intergrax/runtime/events/planner_events.py` | `5501923fe` | existing row covers the latest change |
| `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py` | `8120018b3` | new RP3 row; witness `tests/unit/applications/test_ecs_x_posture_host_planner.py` |
| `intergrax/runtime/governance/orchestration_governance_evidence_composition.py` | `10cf9808a` | existing row covers the latest change |
| `intergrax/runtime/llm/model_call_runtime_evidence_adapter.py` | `7218417cd` | existing row covers the latest change |
| `intergrax/runtime/middleware/hook_runtime_guard.py` | `42b85f0ff` | existing row covers the latest change |
| `intergrax/runtime/nexus/execution/graph_executor.py` | `933af5845` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py`, `tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py` |
| `intergrax/runtime/nexus/handoff/coordinator.py` | `933af5845` | new RP3 row; witness `tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py` |
| `intergrax/runtime/nexus/nexus_loop.py` | `6ea648946` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py` |
| `intergrax/runtime/nexus/planning/nexus_llm_plan_builder.py` | `6ea648946` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py` |
| `intergrax/runtime/nexus/planning/nexus_plan_bridge.py` | `6ea648946` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py` |
| `intergrax/runtime/nexus/planning/task_planner.py` | `6ea648946` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py` |
| `intergrax/runtime/nexus/retry/retry_engine.py` | `6ea648946` | new RP3 row; witness `tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py` |
| `intergrax/runtime/nexus/tools/canonical_tool_dispatch.py` | `25cf56cdb` | existing row covers the latest change |

Not given a new row, with the reason: the row was written for the latest change of the path
(`revision_trust_admission.py`, `strict_production_serving_launcher.py`, `strict_serving_package_trust.py`: ECS-S5-13-RES
rows for #1692; `business_outcome_webhook_verifier.py`: the net change is the `collections.abc.Mapping` import only,
which its AFS-W2-09 row states), or the row's qualification head contains the latest change (AFS-W2-08/09, AFS-W3-22
rows, `model_call_runtime_evidence_adapter.py`, `canonical_tool_dispatch.py`, `hook_runtime_guard.py` and others, 25 paths
of the 43).

## Update at `cee8531e6` (#1725, ECS-S5-13-A07)

#1725 changed six paths under `applications/local_workspace_application/` (the coordinator named five; the sixth is
`tests/hosting/test_hosted_foreground.py`, whose test double gains the `on_app_built` keyword). The diff was read; six
rows were added in the module `_ecs_s2_01_rp3_prod_delta.py` as a second batch with head `cee8531e6` (the merge
commit of this branch cannot name itself; the product tree equals `cee8531e6`). Witness: `test_hosted_sync_runtime_drain.py`
(drain at shutdown, refused new claims, grace period, worker registered on the mounted app, foreground wiring) and
`test_hosted_foreground.py`. Total rows of this record: 25 for 24 paths (`graph_executor.py` has two).

COMPAT-X: the fresh-process inventory at the merged tree is unchanged (raw 7585, surfaces 2086, exclusions 5499,
legacy-projected 1989, fingerprint `7d517b61...`, no added or removed candidate, same nine moved exclusion ids); the
LKW application tree is outside the scanned roots. No re-pin was needed for #1725.

Runs at the merged tree (this branch after merging `cee8531e6`): `test_compat_x_pdc_x_p7_repin_delta.py`,
`test_compat_x_inventory_gates.py` and the 6 replay-x files, one process: exit 0, 142 passed (64 s); the two LKW
witness files: exit 0, 12 passed. The 368-pass run of all 21 compat-x files covers the tree before this merge
(commit `f91c558af`, base `5da1f1462` plus this record); the merge changed no compat-x file or pin.
After the merge the static check (every path changed since the re-pin base has a row) is part of
`test_ec03_prod_delta_disposition.py` and passed; no path remains unscoped at `cee8531e6`.

## Answers to the verdict of REPIN_2

- F1 (event-evolution gates red): the append site was classified by #1714 (`d2e2a6797`), merged before the base. All 21
  compat-x files were run at this revision, not only the five that read the pins: see the commands.
- F2 (three paths covered only by older W06 rows): `package_wiring.py` and `roster_agent_contract_authority.py` have
  scoped rows for #1698 with the witness `tests/unit/agents/fleet/test_host_binding_mig7.py`.
  `model_call_runtime_evidence_adapter.py` has its own row since the AFS-W2-08 P19 binding (head `7218417cd`): the row
  names `tests/unit/runtime/nexus/test_evidence_adapter_canonical_tool_definitions.py`, which exercises
  `generate_with_tools` and `stream_with_tools` through `ModelCallRuntimeEvidenceAdapter` (inner adapter receives
  canonical definitions; duplicate tool names and malformed wire schemas are refused before dispatch, the inner
  adapter receives nothing). That test existed before this record, so no new test file was added; it was run here.
- F3 (stale PR description): the PR description of this change carries the counts of this record.

## Findings

- COMPAT-X inventory gates depend on process-global registry state (see above): the same tree gives 7585 in a fresh
  process and 7586 to 7588 after other test modules are collected. Needs an owner decision on the classifier
  (build the registry candidates from a fresh interpreter or from source), outside this task's scope. The 21 compat-x
  files were run in one process without collecting those modules and are green; running the gate together with the
  modules named above is red at the base.

## Commands and results

Run in the worktree of this branch with the final tree, one process per group, no `-n`, through
`scripts/hooks/igx_bounded.py run`:

| Group | Files | Result |
|---|---|---|
| `tests/qualification/compat_x/test_*.py` | 21 | exit 0, 368 passed (1964 s) |
| `tests/qualification/roadmap_replay_x/test_*.py` | 6 | exit 0, 82 passed (68 s) |
| witnesses named by the new rows, with `--extra vector-qdrant --extra llm-ollama` | 10 | exit 0, 105 passed (69 s) |

The witness files: `test_rw_supply_attestation_and_revocation.py`, `test_gca_strict_serving_trust_admission.py`,
`test_rw_supply_fail_open_set.py`, `test_host_binding_mig7.py`, `test_ecs_x_posture_host_planner.py`,
`test_ecs_x_posture_planner_retry_selection.py`, `test_ecs_x_posture_handoff.py`,
`test_dw1_a4_015_production_mode_posture_probe.py`, `test_changed_since_impact_map.py`,
`test_evidence_adapter_canonical_tool_definitions.py`.

Earlier runs (before the fixture id fix, tree = base): `test_compat_x_pdc_x_p7_repin_delta.py` alone, exit 1, 24 passed
and 1 failed (stale `retry_engine` id); the five-file combination named in the registry-state section, exit 1,
6 failed and 75 passed (`7586 != 7585`). These runs were made in this worktree, whose product tree equals the base.
A run of the combination in a separate base worktree was not made.

Not verified: the combined run of the pin gate with the collection-polluting modules after the fix (it is expected
to stay red, see Findings); no independent verification.


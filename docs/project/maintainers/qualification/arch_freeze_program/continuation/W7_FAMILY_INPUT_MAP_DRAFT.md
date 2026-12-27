# W7 per-family input map (AFS-W7-05 .. AFS-W7-20)

**Header note (prepared before the final pin; claims no outcome):** superseded for verdict state by the T4 row verdict index [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](../w7_records/AFS_W7_T4_ROW_VERDICT_INDEX.md). The rest of this file is kept as written.

**DRAFT — no outcome claimed.** An input map for the independent auditors (one scoped verdict per family). It states no verdict, promotes no row and confirms no carry-over.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, stage W7 and section 1.8a rule 2.

## 1. How it was built

- Rows, last verdicts, verdict SHAs: [`rows.tsv`](../w7_records/AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/rows.tsv). It lists published verdicts up to M3 `026479a835`; a verdict published later is not in it (none found for a row of these families at a later SHA; local session records are not citable).
- Checklist status: the acceptance checklist at `0acf45a0dd`.
- Changed inputs: `git diff --no-renames <verdict SHA> 0acf45a0dd`, mapped by the published [`family_path_rules.tsv`](../w7_records/AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/family_path_rules.tsv) (section 4); program records under `arch_freeze_program/` and `governance/tickets/` left out.
- The mapping is coarser than the `9d91c812` impact map: no import closure and no per-row evidence paths. A path outside every rule is not thereby unaffected.
- Re-measure at the final M3: `git diff --no-renames --name-status 0acf45a0dd <M3>`.

## 2. Overview

| task | family | rows | checklist status | last published verdicts |
| --- | --- | --- | --- | --- |
| AFS-W7-05 | EXE | 7 | PASS 7 | PASS 3 at `026479a835`; none 4 |
| AFS-W7-05 | GOV | 10 | PASS 10 | PASS 5 at `026479a835`; none 5 |
| AFS-W7-05 | TRC | 12 | PASS 12 | none 12 |
| AFS-W7-05 | STA | 8 | PASS 8 | PASS 1 at `026479a835`; none 7 |
| AFS-W7-05 | REC | 10 | PASS 10 | PASS 1 at `026479a835`; none 9 |
| AFS-W7-05 | CFG | 8 | PASS 8 | PASS 4 at `026479a835`; none 4 |
| AFS-W7-05 | CTL | 12 | PASS 12 | PASS 5 at `026479a835`; none 7 |
| AFS-W7-05 | HRN | 8 | PASS 8 | GAP 2 at `026479a835`; PASS 6 at `026479a835` |
| AFS-W7-05 | EVOL | 10 | PASS 4; PASS (EVOL-X SCOPED) 1; PASS — SCOPED 5 | PASS 9 at `026479a835`; none 1 |
| AFS-W7-05 | FRZ | 13 | OPEN 12; PASS — SCOPED 1 | PASS 8 at `026479a835`; none 5 |
| AFS-W7-05 | AUD | 10 | PASS 9; PASS — LIVE 1 | PASS 3 at `026479a835`; none 7 |
| AFS-W7-06 | TEN | 12 | PASS 12 | GAP 1 at `026479a835`; GAP 2 at `62568be1ca`; PASS 2 at `026479a835`; PASS 7 at `62568be1ca` |
| AFS-W7-07 | CMP | 8 | PASS 8 | GAP (OPEN - D) 1 at `62568be1ca`; PASS 7 at `62568be1ca` |
| AFS-W7-08 | BND | 6 | OPEN 6 | GAP 2 at `62568be1ca`; PASS 4 at `62568be1ca` |
| AFS-W7-09 | CTR | 6 | OPEN 6 | none 6 |
| AFS-W7-10 | DEBT | 6 | OPEN 6 | GAP 3 at `026479a835`; none 3 |
| AFS-W7-11 | DOC | 6 | OPEN 6 | PASS 1 at `026479a835`; none 5 |
| AFS-W7-12 | OBS | 7 | OPEN 7 | none 7 |
| AFS-W7-13 | OWN | 5 | OPEN 5 | PASS 1 at `026479a835`; none 4 |
| AFS-W7-14 | PLG | 8 | OPEN 8 | PASS 1 at `026479a835`; none 7 |
| AFS-W7-15 | PRD | 12 | OPEN 12 | EXCLUDED 2 at `62568be1ca`; GAP 2 at `026479a835`; PASS 2 at `026479a835`; PASS 3 at `62568be1ca`; PASS (A); B X-1 3 at `62568be1ca` |
| AFS-W7-16 | REG | 10 | OPEN 10 | GAP 2 at `026479a835`; none 8 |
| AFS-W7-17 | REL | 11 | OPEN 11 | GAP 2 at `026479a835`; PASS 6 at `026479a835`; none 3 |
| AFS-W7-18 | RPL | 4 | OPEN 4 | none 4 |
| AFS-W7-19 | SEC | 10 | OPEN 10 | GAP 5 at `026479a835`; PASS 3 at `026479a835`; none 2 |
| AFS-W7-20 | TYP | 6 | OPEN 6 | none 6 |

Later records that bear on rows: FRZ-SEC-01 and FRZ-TEN-04 were reopened as GAP at M3 (section 9 of [`AFS_W7_05_M3_REAUDIT_RECORD.md`](../w7_records/AFS_W7_05_M3_REAUDIT_RECORD.md)); Operator rulings OD-AF-47 and later change what some rows need, not the verdicts. Exclusions fixed by the spec: X-1 rows of PRD, REG, REL and SEC stay OPEN; FRZ-PLG-02 is X-3.

## 3. Families

### AFS-W7-05 EXE

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-EXE-01 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EXE-02 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EXE-03 | PASS | not determined | - | `none` |
| FRZ-EXE-04 | PASS | not determined | - | `none` |
| FRZ-EXE-05 | PASS | not determined | - | `none` |
| FRZ-EXE-06 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EXE-07 | PASS | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 275 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 6 | 118 | 0 | 124 |
| intergrax/runtime | 2 | 71 | 4 | 77 |
| testing_support | 1 | 21 | 0 | 22 |
| intergrax/tools | 1 | 18 | 0 | 19 |
| tests/system | 0 | 8 | 0 | 8 |
| intergrax/agents | 0 | 6 | 0 | 6 |
| intergrax/codecraft | 0 | 3 | 1 | 4 |
| tests/qualification | 0 | 4 | 0 | 4 |
| tests/e2e | 0 | 3 | 0 | 3 |
| tests/fixtures | 0 | 3 | 0 | 3 |
| tests/integration | 0 | 3 | 0 | 3 |
| agents/lab | 0 | 1 | 0 | 1 |
| intergrax/autonomous_work | 0 | 0 | 1 | 1 |

Product directories (changed files): `intergrax/runtime/nexus/tools` 12, `intergrax/runtime/nexus/context` 9, `intergrax/runtime/execution` 8, `intergrax/runtime/nexus/orchestration` 8, `intergrax/runtime/nexus/agents` 7, `intergrax/runtime/codecraft` 6, `intergrax/tools/providers/sandbox` 6, `intergrax/agents/authoring` 4, `intergrax/codecraft` 4, `intergrax/runtime/external_operations` 4, `intergrax/runtime/task` 4, `intergrax/tools/providers/observability` 4, `intergrax/runtime/interactions/adapters` 3, `intergrax/agents` 2, `intergrax/runtime/interactions` 2, `intergrax/runtime/nexus` 2, `intergrax/tools` 2, `agents/lab` 1, `intergrax/autonomous_work` 1, `intergrax/runtime/execution/attempt_lifecycle` 1, `intergrax/runtime/execution/authority` 1, `intergrax/runtime/execution/budget` 1, `intergrax/runtime/execution/continuation` 1, `intergrax/runtime/execution/execution_terminal` 1, `intergrax/runtime/execution/suspended_operation` 1, `intergrax/runtime/nexus/delegation` 1, `intergrax/runtime/nexus/engine` 1, `intergrax/runtime/nexus/messages` 1, `intergrax/runtime/nexus/run_factory` 1, `intergrax/runtime/nexus/uaep` 1, `intergrax/runtime/tools` 1, `intergrax/tools/core` 1, `intergrax/tools/invocation_pattern` 1, `intergrax/tools/providers/codecraft` 1, `intergrax/tools/providers/http` 1, `intergrax/tools/providers/speech` 1, `intergrax/tools/providers/vision` 1, `intergrax/tools/registry` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 GOV

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-GOV-01 | PASS | not determined | - | `none` |
| FRZ-GOV-02 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-GOV-03 | PASS | not determined | - | `none` |
| FRZ-GOV-04 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-GOV-05 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-GOV-06 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-GOV-07 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-GOV-08 | PASS | not determined | - | `none` |
| FRZ-GOV-09 | PASS | not determined | - | `none` |
| FRZ-GOV-10 | PASS | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 64 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 6 | 32 | 0 | 38 |
| intergrax/runtime | 1 | 20 | 0 | 21 |
| tests/e2e | 0 | 2 | 0 | 2 |
| intergrax/autonomous_work | 0 | 0 | 1 | 1 |
| intergrax/collaborative_work | 0 | 1 | 0 | 1 |
| tests/integration | 0 | 1 | 0 | 1 |

```text
intergrax/autonomous_work/: D worker_recovery_governed_fulfillment_composition.py
intergrax/collaborative_work/: M repository.py
intergrax/runtime/execution/: M agent_runtime_context_materializer.py, M agentic.py, M debug_lab_nexus_loop.py, M host_runtime_config.py, M host_task.py, M lab_reference_agent_runtime.py, M orchestration.py, A worker_recovery_governed_fulfillment_composition.py
intergrax/runtime/execution/attempt_lifecycle/: M persistence.py
intergrax/runtime/execution/authority/: M registry.py
intergrax/runtime/execution/budget/: M registry.py
intergrax/runtime/execution/continuation/: M durability_policy.py
intergrax/runtime/execution/execution_terminal/: M persistence.py
intergrax/runtime/execution/suspended_operation/: M hitl_resume_claim_preparation.py
intergrax/runtime/human/: M escalation.py, M pause.py
intergrax/runtime/interactions/: M adapter_contract.py, M router.py
intergrax/runtime/interactions/adapters/: M lab_json_adapter.py, M slash_command_adapter.py, M teams_activity_adapter.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 TRC

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-TRC-01 | PASS | not determined | - | `none` |
| FRZ-TRC-02 | PASS | not determined | - | `none` |
| FRZ-TRC-03 | PASS | not determined | - | `none` |
| FRZ-TRC-04 | PASS | not determined | - | `none` |
| FRZ-TRC-05 | PASS | not determined | - | `none` |
| FRZ-TRC-06 | PASS | not determined | - | `none` |
| FRZ-TRC-07 | PASS | not determined | - | `none` |
| FRZ-TRC-08 | PASS | not determined | - | `none` |
| FRZ-TRC-09 | PASS | not determined | - | `none` |
| FRZ-TRC-10 | PASS | not determined | - | `none` |
| FRZ-TRC-11 | PASS | not determined | - | `none` |
| FRZ-TRC-12 | PASS | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (previous M3 (no published verdict for any row; reference point only)) to `0acf45a0dd`: 90 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/runtime | 0 | 45 | 5 | 50 |
| tests/unit | 2 | 34 | 0 | 36 |
| tests/integration | 0 | 2 | 0 | 2 |
| tests/qualification | 0 | 2 | 0 | 2 |

Product directories (changed files): `intergrax/runtime/nexus/tools` 12, `intergrax/runtime/nexus/context` 9, `intergrax/runtime/nexus/orchestration` 8, `intergrax/runtime/nexus/agents` 7, `intergrax/runtime/events` 5, `intergrax/runtime/nexus` 2, `intergrax/runtime/attestation` 1, `intergrax/runtime/nexus/delegation` 1, `intergrax/runtime/nexus/engine` 1, `intergrax/runtime/nexus/messages` 1, `intergrax/runtime/nexus/run_factory` 1, `intergrax/runtime/nexus/uaep` 1, `intergrax/runtime/observability` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 STA

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-STA-01 | PASS | not determined | - | `none` |
| FRZ-STA-02 | PASS | not determined | - | `none` |
| FRZ-STA-03 | PASS | not determined | - | `none` |
| FRZ-STA-04 | PASS | not determined | - | `none` |
| FRZ-STA-05 | PASS | not determined | - | `none` |
| FRZ-STA-06 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-STA-07 | PASS | not determined | - | `none` |
| FRZ-STA-08 | PASS | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 74 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/integration | 1 | 21 | 0 | 22 |
| tests/unit | 6 | 12 | 0 | 18 |
| intergrax/memory | 0 | 10 | 1 | 11 |
| intergrax/queueing | 1 | 9 | 0 | 10 |
| intergrax/runtime | 0 | 4 | 1 | 5 |
| tests/qualification | 0 | 4 | 0 | 4 |
| intergrax/distributed | 0 | 3 | 0 | 3 |
| intergrax/context | 0 | 1 | 0 | 1 |

```text
intergrax/context/: M assembly_runtime.py
intergrax/distributed/contracts/: M kv_store.py
intergrax/distributed/providers/: M redis_idempotency_store.py, M redis_kv_store.py
intergrax/memory/: M user_profile_manager.py, D user_profile_store.py
intergrax/memory/provider_qualification/: M bindings.py, M durable_user_profile.py, M runner.py
intergrax/memory/provider_qualification/checks/: M user_profile_store.py
intergrax/memory/resolver/: M discovery.py, M resolver.py
intergrax/memory/stores/: M document_store_user_profile_store.py, M in_memory_user_profile_store.py, M sqlite_user_profile_store.py
intergrax/queueing/: M task_index.py
intergrax/queueing/contracts/: M message_producer.py
intergrax/queueing/providers/: M broker_worker_base.py
intergrax/queueing/providers/document_store/: M document_store_task_queue.py
intergrax/queueing/providers/kafka/: M confluent_kafka_message_consumer.py, M confluent_kafka_message_producer.py, A kafka_delivery.py, M kafka_worker.py
intergrax/queueing/worker/: M execution.py, M registry.py
intergrax/runtime/long_running/: M coordinator.py
intergrax/runtime/task/: M task.py, M task_metadata_bridge.py, D task_metadata_keys.py, M task_run_bridge.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 REC

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-REC-01 | PASS | not determined | - | `none` |
| FRZ-REC-02 | PASS | not determined | - | `none` |
| FRZ-REC-03 | PASS | not determined | - | `none` |
| FRZ-REC-04 | PASS | not determined | - | `none` |
| FRZ-REC-05 | PASS | not determined | - | `none` |
| FRZ-REC-06 | PASS | not determined | - | `none` |
| FRZ-REC-07 | PASS | not determined | - | `none` |
| FRZ-REC-08 | PASS | not determined | - | `none` |
| FRZ-REC-09 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REC-10 | PASS | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 29 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 6 | 16 | 0 | 22 |
| intergrax/runtime | 1 | 6 | 0 | 7 |

```text
intergrax/runtime/external_operations/: M redrive_external_operation_authority.py, A redrive_trusted_effect_bindings.py, M sanctioned_physical_redrive_dispatch_admission.py, M tool_external_operation_redrive_binding.py
intergrax/runtime/human/: M escalation.py, M pause.py
intergrax/runtime/long_running/: M coordinator.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 CFG

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-CFG-01 | PASS | not determined | - | `none` |
| FRZ-CFG-02 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-CFG-03 | PASS | not determined | - | `none` |
| FRZ-CFG-04 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-CFG-05 | PASS | not determined | - | `none` |
| FRZ-CFG-06 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-CFG-07 | PASS | not determined | - | `none` |
| FRZ-CFG-08 | PASS | PASS | `026479a835` | `RE_A_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 109 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 7 | 61 | 0 | 68 |
| intergrax/applications | 2 | 32 | 4 | 38 |
| tests/integration | 0 | 3 | 0 | 3 |

```text
intergrax/applications/_shared/: M application_composition_context.py, M application_decision_composition.py, M codecraft_wiring.py, A collaborative_operation_governance_provisioning.py, D conformance.py, D context_engine_resolver.py, M context_wiring.py, M decision_wiring.py, M entity_graph_wiring.py, M environment_wiring.py, D graph_spec_to_plan.py, M harness_host_runtime.py, M harness_task_routes.py, M host_queue_execution_wiring.py, M integration_wiring.py, M long_horizon_memory_wiring.py, M memory_provider_admission.py, M memory_vector_wiring.py, M memory_wiring.py, M modality_wiring.py, M package_wiring.py, M policy_wiring.py, M procedural_memory_wiring.py, M production_capacity_control_plane_policy_wiring.py, M production_capacity_wiring.py, M rag_runtime_bridge.py, M runtime_config_bridge.py, M scaling_wiring.py, M specialized_memory_wiring.py, M task_defaults.py
intergrax/applications/cli/: M apps.py, M doctor_diff_app.py, M doctor_health_app.py, M envs.py, A product_catalog.py
intergrax/applications/contracts/: D intent_route.py
intergrax/applications/contracts/environment_profile/: M sub_profiles.py
intergrax/applications/harness/: M lab_fastapi.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 CTL

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-CTL-01 | PASS | not determined | - | `none` |
| FRZ-CTL-02 | PASS | not determined | - | `none` |
| FRZ-CTL-03 | PASS | not determined | - | `none` |
| FRZ-CTL-04 | PASS | not determined | - | `none` |
| FRZ-CTL-05 | PASS | not determined | - | `none` |
| FRZ-CTL-06 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-CTL-07 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-CTL-08 | PASS | not determined | - | `none` |
| FRZ-CTL-09 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-CTL-10 | PASS | not determined | - | `none` |
| FRZ-CTL-11 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-CTL-12 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 3 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/runtime | 0 | 2 | 0 | 2 |
| tests/unit | 0 | 1 | 0 | 1 |

```text
intergrax/runtime/hooks/: M nexus_lifecycle_hooks.py, M parity.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 HRN

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-HRN-01 | PASS | GAP | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-HRN-02 | PASS | GAP | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-HRN-03 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-HRN-04 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-HRN-05 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-HRN-06 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-HRN-07 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-HRN-08 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 110 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 4 | 51 | 0 | 55 |
| intergrax/runtime | 0 | 42 | 3 | 45 |
| intergrax/agents | 0 | 6 | 0 | 6 |
| tests/integration | 0 | 2 | 0 | 2 |
| agents/lab | 0 | 1 | 0 | 1 |
| tests/qualification | 0 | 1 | 0 | 1 |

Product directories (changed files): `intergrax/runtime/nexus/tools` 12, `intergrax/runtime/nexus/context` 9, `intergrax/runtime/nexus/orchestration` 8, `intergrax/runtime/nexus/agents` 7, `intergrax/agents/authoring` 4, `intergrax/agents` 2, `intergrax/runtime/hooks` 2, `intergrax/runtime/nexus` 2, `agents/lab` 1, `intergrax/runtime/nexus/delegation` 1, `intergrax/runtime/nexus/engine` 1, `intergrax/runtime/nexus/messages` 1, `intergrax/runtime/nexus/run_factory` 1, `intergrax/runtime/nexus/uaep` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 EVOL

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-EVOL-01 | PASS — SCOPED | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-02 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-03 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-04 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-05 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-06 | PASS — SCOPED | not determined | - | `none` |
| FRZ-EVOL-07 | PASS (EVOL-X SCOPED) | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-08 | PASS — SCOPED | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-09 | PASS — SCOPED | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-EVOL-10 | PASS — SCOPED | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 3 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/qualification | 0 | 3 | 0 | 3 |

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 FRZ

Scope: FRZ-11 (spec AFS-W7-05); other FRZ rows are listed for information.

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-FRZ-01 | OPEN | not determined | - | `none` |
| FRZ-FRZ-02 | OPEN | not determined | - | `none` |
| FRZ-FRZ-03 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-04 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-05 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-06 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-07 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-08 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-09 | OPEN | not determined | - | `none` |
| FRZ-FRZ-10 | OPEN | not determined | - | `none` |
| FRZ-FRZ-11 | PASS — SCOPED | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-12 | OPEN | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-FRZ-13 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 227 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| docs/project | 25 | 145 | 0 | 170 |
| tests/unit | 1 | 41 | 0 | 42 |
| tests/qualification | 2 | 9 | 0 | 11 |
| scripts/governance | 2 | 2 | 0 | 4 |

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-05 AUD

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-AUD-01 | PASS | not determined | - | `none` |
| FRZ-AUD-02 | PASS | not determined | - | `none` |
| FRZ-AUD-03 | PASS | not determined | - | `none` |
| FRZ-AUD-04 | PASS | not determined | - | `none` |
| FRZ-AUD-05 | PASS | not determined | - | `none` |
| FRZ-AUD-06 | PASS | not determined | - | `none` |
| FRZ-AUD-07 | PASS | not determined | - | `none` |
| FRZ-AUD-08 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-AUD-09 | PASS | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-AUD-10 | PASS — LIVE | PASS | `026479a835` | `RE_C_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-05, AFS-W6-07. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 54 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 1 | 30 | 0 | 31 |
| tests/qualification | 2 | 11 | 0 | 13 |
| scripts/maintenance | 0 | 6 | 0 | 6 |
| scripts/governance | 2 | 2 | 0 | 4 |

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-06 TEN

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-TEN-01 | PASS | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-TEN-02 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-03 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-04 | PASS | GAP | `026479a835` | `AFS_W7_05_M3_REAUDIT_RECORD.md` |
| FRZ-TEN-05 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-06 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-07 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-08 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-09 | PASS | PASS | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-10 | PASS | PASS | `026479a835` | `RE_B_CONFIRMATION_M3.md` |
| FRZ-TEN-11 | PASS | GAP | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |
| FRZ-TEN-12 | PASS | GAP | `62568be1ca` | `AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W6-06, AFS-W2-09, AFS-W3-18, AFS-W3-19. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `62568be1ca` (oldest published verdict SHA) to `0acf45a0dd`: 257 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 19 | 98 | 0 | 117 |
| intergrax/applications | 2 | 34 | 4 | 40 |
| testing_support | 1 | 21 | 0 | 22 |
| intergrax/runtime | 1 | 11 | 1 | 13 |
| intergrax/memory | 0 | 10 | 1 | 11 |
| tests/integration | 0 | 11 | 0 | 11 |
| intergrax/queueing | 1 | 9 | 0 | 10 |
| intergrax/fastapi_core | 1 | 7 | 0 | 8 |
| tests/system | 0 | 8 | 0 | 8 |
| tests/qualification | 0 | 5 | 0 | 5 |
| intergrax/debug | 0 | 3 | 1 | 4 |
| tests/e2e | 0 | 4 | 0 | 4 |
| tests/fixtures | 0 | 3 | 0 | 3 |
| intergrax/context | 0 | 1 | 0 | 1 |

Product directories (changed files): `intergrax/applications/_shared` 32, `intergrax/fastapi_core/runs` 6, `intergrax/applications/cli` 5, `intergrax/runtime/sandbox` 5, `intergrax/runtime/vendor_knowledge` 5, `intergrax/debug` 4, `intergrax/queueing/providers/kafka` 4, `intergrax/memory/provider_qualification` 3, `intergrax/memory/stores` 3, `intergrax/memory/resolver` 2, `intergrax/memory` 2, `intergrax/queueing/worker` 2, `intergrax/runtime/vendor_knowledge/live` 2, `intergrax/applications/contracts/environment_profile` 1, `intergrax/applications/contracts` 1, `intergrax/applications/harness` 1, `intergrax/context` 1, `intergrax/fastapi_core` 1, `intergrax/fastapi_core/errors` 1, `intergrax/memory/provider_qualification/checks` 1, `intergrax/queueing/contracts` 1, `intergrax/queueing/providers` 1, `intergrax/queueing/providers/document_store` 1, `intergrax/queueing` 1, `intergrax/runtime/workspace` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-07 CMP

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-CMP-01 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-02 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-03 | PASS | GAP (OPEN - D) | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-04 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-05 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-06 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-07 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |
| FRZ-CMP-08 | PASS | PASS | `62568be1ca` | `AFS_W7_07_CMP_ROW_RECORD_M3PPPP.md` |

Evidence inputs (spec, non-scheduling): AFS-W7-04, AFS-W2-05. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs: **not determined by path** (the published family path rules have no rule for this family). The auditor derives the inputs from each row's evidence; unmapped is not unchanged.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-08 BND

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-BND-01 | OPEN | PASS | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| FRZ-BND-02 | OPEN | PASS | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| FRZ-BND-03 | OPEN | PASS | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| FRZ-BND-04 | OPEN | GAP | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| FRZ-BND-05 | OPEN | PASS | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |
| FRZ-BND-06 | OPEN | GAP | `62568be1ca` | `AFS_W7_08_BND_ROW_RECORD_M3PPPP.md` |

Evidence inputs (spec, non-scheduling): AFS-W3-01, AFS-W3G-09, AFS-W5-08. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `62568be1ca` (oldest published verdict SHA) to `0acf45a0dd`: 119 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 2 | 37 | 0 | 39 |
| applications/local_workspace_application | 0 | 35 | 0 | 35 |
| applications/legal_application | 1 | 15 | 0 | 16 |
| applications/lab_application | 1 | 7 | 0 | 8 |
| applications/governed_contractor_application | 0 | 5 | 0 | 5 |
| applications/research_application | 0 | 5 | 0 | 5 |
| applications/dispute_sim_application | 0 | 4 | 0 | 4 |
| applications | 0 | 3 | 0 | 3 |
| agents/lab | 0 | 1 | 0 | 1 |
| applications/attestation_demo | 0 | 1 | 0 | 1 |
| applications/intergrax_assistant_application | 0 | 1 | 0 | 1 |
| applications/poc_template_application | 0 | 1 | 0 | 1 |

Product directories (changed files): `applications/local_workspace_application/workspaces` 7, `applications/lab_application/host` 5, `applications/local_workspace_application/tests/host` 5, `applications/governed_contractor_application/host` 4, `applications/legal_application/host` 4, `applications/legal_application/tests/serving` 4, `applications/local_workspace_application/host` 4, `applications/local_workspace_application/serving` 4, `applications/local_workspace_application/tests` 4, `applications/local_workspace_application/tests/workspaces` 4, `applications` 3, `applications/legal_application/tests/host` 3, `applications/local_workspace_application/docs` 3, `applications/dispute_sim_application/host` 2, `applications/legal_application` 2, `applications/legal_application/serving` 2, `applications/local_workspace_application/docs/product` 2, `applications/research_application/host` 2, `agents/lab` 1, `applications/attestation_demo/serving` 1, `applications/dispute_sim_application/serving` 1, `applications/dispute_sim_application/tests/host` 1, `applications/governed_contractor_application/serving` 1, `applications/intergrax_assistant_application/serving` 1, `applications/lab_application` 1, `applications/lab_application/serving` 1, `applications/lab_application/tests/host` 1, `applications/legal_application/docs` 1, `applications/local_workspace_application` 1, `applications/local_workspace_application/docs/proof` 1, `applications/poc_template_application/serving` 1, `applications/research_application` 1, `applications/research_application/docs` 1, `applications/research_application/tests/host` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-09 CTR

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-CTR-01 | OPEN | not determined | - | `none` |
| FRZ-CTR-02 | OPEN | not determined | - | `none` |
| FRZ-CTR-03 | OPEN | not determined | - | `none` |
| FRZ-CTR-04 | OPEN | not determined | - | `none` |
| FRZ-CTR-05 | OPEN | not determined | - | `none` |
| FRZ-CTR-06 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W3-10, AFS-W3-20, AFS-W5-08. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (previous M3 (no published verdict for any row; reference point only)) to `0acf45a0dd`: 22 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/contracts | 0 | 5 | 1 | 6 |
| intergrax/integrations | 1 | 4 | 0 | 5 |
| tests/unit | 0 | 4 | 0 | 4 |
| tests/qualification | 0 | 3 | 0 | 3 |
| intergrax/applications | 0 | 1 | 1 | 2 |
| intergrax/distributed | 0 | 1 | 0 | 1 |
| intergrax/queueing | 0 | 1 | 0 | 1 |

```text
intergrax/applications/contracts/: D intent_route.py
intergrax/applications/contracts/environment_profile/: M sub_profiles.py
intergrax/contracts/: M context_assembly.py, M execution_continuation.py, M external_operation_redrive_effect_binding.py, D external_operation_redrive_trusted_effect_contracts.py, M idempotency_store.py, M scaling_policy.py
intergrax/distributed/contracts/: M kv_store.py
intergrax/integrations/contracts/: M document_parser.py, A document_parser_settings.py, M observability_backend.py, M search_hit.py, M search_provider.py
intergrax/queueing/contracts/: M message_producer.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-10 DEBT

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-DEBT-01 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-DEBT-02 | OPEN | not determined | - | `none` |
| FRZ-DEBT-03 | OPEN | not determined | - | `none` |
| FRZ-DEBT-04 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-DEBT-05 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-DEBT-06 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W2-03, AFS-W3-14, AFS-W3-15, AFS-W6-13, AFS-W7-17. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 13 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/qualification | 0 | 13 | 0 | 13 |

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-11 DOC

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-DOC-01 | OPEN | not determined | - | `none` |
| FRZ-DOC-02 | OPEN | not determined | - | `none` |
| FRZ-DOC-03 | OPEN | not determined | - | `none` |
| FRZ-DOC-04 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-DOC-05 | OPEN | not determined | - | `none` |
| FRZ-DOC-06 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W2-02, AFS-W5-03..06, AFS-W5-08. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 184 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| docs/project | 25 | 145 | 0 | 170 |
| tests/acceptance | 0 | 6 | 0 | 6 |
| intergrax/scaffold | 0 | 5 | 0 | 5 |
| tests/unit | 0 | 2 | 0 | 2 |
| intergrax_product_catalog.json | 1 | 0 | 0 | 1 |

```text
intergrax/scaffold/: M build_deploy_doc.py, M canonical_host_templates.py, M new_agent.py, M new_application.py, M new_application_product.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-12 OBS

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-OBS-01 | OPEN | not determined | - | `none` |
| FRZ-OBS-02 | OPEN | not determined | - | `none` |
| FRZ-OBS-03 | OPEN | not determined | - | `none` |
| FRZ-OBS-04 | OPEN | not determined | - | `none` |
| FRZ-OBS-05 | OPEN | not determined | - | `none` |
| FRZ-OBS-06 | OPEN | not determined | - | `none` |
| FRZ-OBS-07 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W3-14, AFS-W6-05. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (previous M3 (no published verdict for any row; reference point only)) to `0acf45a0dd`: 55 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/integration | 0 | 21 | 0 | 21 |
| tests/qualification | 0 | 13 | 0 | 13 |
| tests/unit | 1 | 9 | 0 | 10 |
| intergrax/runtime | 0 | 4 | 2 | 6 |
| intergrax/debug | 0 | 3 | 1 | 4 |
| scripts/observer | 0 | 1 | 0 | 1 |

```text
intergrax/debug/: M app.py, D interaction_service.py, M models.py, M router.py
intergrax/runtime/events/: M event_catalog.py, D phase_coverage.py, M runtime_event_metric_scope.py, M schema_guard.py, M trace_bridge.py
intergrax/runtime/observability/: D functional_validation_evidence.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-13 OWN

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-OWN-01 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-OWN-02 | OPEN | not determined | - | `none` |
| FRZ-OWN-03 | OPEN | not determined | - | `none` |
| FRZ-OWN-04 | OPEN | not determined | - | `none` |
| FRZ-OWN-05 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W3-02, AFS-W3-20, AFS-W6-04. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 116 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| applications/local_workspace_application | 0 | 35 | 0 | 35 |
| tests/unit | 0 | 21 | 0 | 21 |
| applications/legal_application | 1 | 15 | 0 | 16 |
| applications/lab_application | 1 | 7 | 0 | 8 |
| applications/governed_contractor_application | 0 | 5 | 0 | 5 |
| applications/research_application | 0 | 5 | 0 | 5 |
| intergrax/marketplace | 0 | 5 | 0 | 5 |
| applications/dispute_sim_application | 0 | 4 | 0 | 4 |
| tests/integration | 0 | 4 | 0 | 4 |
| applications | 0 | 3 | 0 | 3 |
| intergrax/agent_distribution | 0 | 2 | 0 | 2 |
| tests/e2e | 0 | 2 | 0 | 2 |
| applications/attestation_demo | 0 | 1 | 0 | 1 |
| applications/intergrax_assistant_application | 0 | 1 | 0 | 1 |
| applications/poc_template_application | 0 | 1 | 0 | 1 |
| intergrax/autonomous_work | 0 | 0 | 1 | 1 |
| intergrax/collaborative_work | 0 | 1 | 0 | 1 |
| testing_support | 0 | 1 | 0 | 1 |

Product directories (changed files): `applications/local_workspace_application/workspaces` 7, `applications/lab_application/host` 5, `applications/local_workspace_application/tests/host` 5, `applications/governed_contractor_application/host` 4, `applications/legal_application/host` 4, `applications/legal_application/tests/serving` 4, `applications/local_workspace_application/host` 4, `applications/local_workspace_application/serving` 4, `applications/local_workspace_application/tests` 4, `applications/local_workspace_application/tests/workspaces` 4, `intergrax/marketplace` 4, `applications` 3, `applications/legal_application/tests/host` 3, `applications/local_workspace_application/docs` 3, `applications/dispute_sim_application/host` 2, `applications/legal_application` 2, `applications/legal_application/serving` 2, `applications/local_workspace_application/docs/product` 2, `applications/research_application/host` 2, `intergrax/agent_distribution` 2, `applications/attestation_demo/serving` 1, `applications/dispute_sim_application/serving` 1, `applications/dispute_sim_application/tests/host` 1, `applications/governed_contractor_application/serving` 1, `applications/intergrax_assistant_application/serving` 1, `applications/lab_application` 1, `applications/lab_application/serving` 1, `applications/lab_application/tests/host` 1, `applications/legal_application/docs` 1, `applications/local_workspace_application` 1, `applications/local_workspace_application/docs/proof` 1, `applications/poc_template_application/serving` 1, `applications/research_application` 1, `applications/research_application/docs` 1, `applications/research_application/tests/host` 1, `intergrax/autonomous_work` 1, `intergrax/collaborative_work` 1, `intergrax/marketplace/acquisition` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-14 PLG

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-PLG-01 | OPEN | not determined | - | `none` |
| FRZ-PLG-02 | OPEN | not determined | - | `none` |
| FRZ-PLG-03 | OPEN | not determined | - | `none` |
| FRZ-PLG-04 | OPEN | not determined | - | `none` |
| FRZ-PLG-05 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-PLG-06 | OPEN | not determined | - | `none` |
| FRZ-PLG-07 | OPEN | not determined | - | `none` |
| FRZ-PLG-08 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W3-03, AFS-W3-07, AFS-W3-13, AFS-W3-20. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 281 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 10 | 90 | 0 | 100 |
| intergrax/integrations | 5 | 86 | 4 | 95 |
| intergrax/rag | 1 | 17 | 7 | 25 |
| intergrax/tools | 1 | 18 | 0 | 19 |
| intergrax/websearch | 0 | 6 | 4 | 10 |
| intergrax/runtime | 0 | 8 | 0 | 8 |
| tests/integration | 0 | 6 | 0 | 6 |
| intergrax/marketplace | 0 | 5 | 0 | 5 |
| intergrax/capability_catalog | 0 | 4 | 0 | 4 |
| intergrax/core | 0 | 3 | 0 | 3 |
| intergrax/agent_distribution | 0 | 2 | 0 | 2 |
| intergrax/llm_adapters | 0 | 2 | 0 | 2 |
| intergrax_product_catalog.json | 1 | 0 | 0 | 1 |
| testing_support | 0 | 1 | 0 | 1 |

Product directories (changed files): `intergrax/integrations/registry` 10, `intergrax/tools/providers/sandbox` 6, `intergrax/integrations/contracts` 5, `intergrax/runtime/vendor_knowledge` 5, `intergrax/websearch/providers` 5, `intergrax/capability_catalog` 4, `intergrax/integrations/_shared` 4, `intergrax/integrations/core` 4, `intergrax/integrations/providers/observability_backend/elasticsearch` 4, `intergrax/marketplace` 4, `intergrax/rag/document_loaders/handlers` 4, `intergrax/rag/vectorstore/providers` 4, `intergrax/tools/providers/observability` 4, `intergrax/integrations/providers/document_parser/docling` 3, `intergrax/integrations/providers/observability_backend/opensearch` 3, `intergrax/integrations/providers/search_provider/bing` 3, `intergrax/integrations/providers/search_provider/google_cse` 3, `intergrax/agent_distribution` 2, `intergrax/core/plugins` 2, `intergrax/integrations/_shared/p2` 2, `intergrax/integrations/_shared/p3` 2, `intergrax/integrations/_shared/p5` 2, `intergrax/integrations/providers/document_parser/whisper` 2, `intergrax/integrations/providers/document_parser/yt_dlp` 2, `intergrax/integrations/providers/observability_backend` 2, `intergrax/integrations/providers/observability_backend/braintrust` 2, `intergrax/integrations/providers/observability_backend/langsmith` 2, `intergrax/integrations/providers/observability_backend/prometheus` 2, `intergrax/integrations/providers/relational_store/sqlite` 2, `intergrax/integrations/providers/search_provider/google_places` 2, `intergrax/integrations/providers/search_provider/reddit` 2, `intergrax/llm_adapters/_shared` 2, `intergrax/rag/bootstrap` 2, `intergrax/rag/retrieval` 2, `intergrax/rag/retrievers/engine` 2, `intergrax/runtime/vendor_knowledge/live` 2, `intergrax/tools` 2, `intergrax/core/qualification` 1, `intergrax/integrations/_shared/p4` 1, `intergrax/integrations/_shared/p6` 1, `intergrax/integrations/_shared/p7` 1, `intergrax/integrations/_shared/p8` 1, `intergrax/integrations/credentials` 1, `intergrax/integrations/providers/graph_store/arangodb` 1, `intergrax/integrations/providers/graph_store/neptune` 1, `intergrax/integrations/providers/graph_store/orientdb` 1, `intergrax/integrations/providers/observability_backend/arize` 1, `intergrax/integrations/providers/observability_backend/clickhouse` 1, `intergrax/integrations/providers/observability_backend/datadog` 1, `intergrax/integrations/providers/observability_backend/grafana` 1, `intergrax/integrations/providers/observability_backend/helicone` 1, `intergrax/integrations/providers/observability_backend/honeycomb` 1, `intergrax/integrations/providers/observability_backend/influxdb` 1, `intergrax/integrations/providers/observability_backend/langfuse` 1, `intergrax/integrations/providers/observability_backend/loki` 1, `intergrax/integrations/providers/observability_backend/mlflow` 1, `intergrax/integrations/providers/observability_backend/newrelic` 1, `intergrax/integrations/providers/observability_backend/opentelemetry_collector` 1, `intergrax/integrations/providers/observability_backend/otel` 1, `intergrax/integrations/providers/observability_backend/phoenix` 1, `intergrax/integrations/providers/observability_backend/posthog` 1, `intergrax/integrations/providers/observability_backend/sentry` 1, `intergrax/integrations/providers/observability_backend/signoz` 1, `intergrax/integrations/providers/observability_backend/splunk` 1, `intergrax/integrations/providers/observability_backend/tempo` 1, `intergrax/integrations/providers/observability_backend/wandb` 1, `intergrax/integrations/providers/relational_store/postgresql` 1, `intergrax/integrations/providers/sandbox_host/e2b` 1, `intergrax/integrations/providers/vector_store/pinecone` 1, `intergrax/integrations/providers/vector_store/qdrant` 1, `intergrax/marketplace/acquisition` 1, `intergrax/rag/document_loaders/config` 1, `intergrax/rag/document_loaders/parsers` 1, `intergrax/rag/document_splitters/bootstrap` 1, `intergrax/rag/embedding/bootstrap` 1, `intergrax/rag/embedding/providers` 1, `intergrax/rag/embedding/registry` 1, `intergrax/rag/embedding/runtime` 1, `intergrax/rag/rerankers/bootstrap` 1, `intergrax/rag/retrievers/bootstrap` 1, `intergrax/rag/retrievers/pipeline` 1, `intergrax/rag/retrievers` 1, `intergrax/runtime/tools` 1, `intergrax/tools/core` 1, `intergrax/tools/invocation_pattern` 1, `intergrax/tools/providers/codecraft` 1, `intergrax/tools/providers/http` 1, `intergrax/tools/providers/speech` 1, `intergrax/tools/providers/vision` 1, `intergrax/tools/registry` 1, `intergrax/websearch/capture` 1, `intergrax/websearch/integration` 1, `intergrax/websearch/pipeline` 1, `intergrax/websearch/schemas` 1, `intergrax/websearch/service` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-15 PRD

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-PRD-01 | OPEN | EXCLUDED | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-02 | OPEN | EXCLUDED | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-03 | OPEN | PASS (A); B X-1 | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-04 | OPEN | PASS (A); B X-1 | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-05 | OPEN | PASS | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-06 | OPEN | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-PRD-07 | OPEN | GAP | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-PRD-08 | OPEN | GAP | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-PRD-09 | OPEN | PASS | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-10 | OPEN | PASS | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-11 | OPEN | PASS (A); B X-1 | `62568be1ca` | `AFS_W7_15_PRD_ROW_RECORD_M3PPPP.md` |
| FRZ-PRD-12 | OPEN | PASS | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W3-03..05, AFS-W5-02, AFS-W5-04. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `62568be1ca` (oldest published verdict SHA) to `0acf45a0dd`: 300 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 11 | 78 | 0 | 89 |
| intergrax/applications | 2 | 34 | 4 | 40 |
| applications/local_workspace_application | 0 | 35 | 0 | 35 |
| platform_proofs | 3 | 25 | 2 | 30 |
| testing_support | 1 | 21 | 0 | 22 |
| applications/legal_application | 1 | 15 | 0 | 16 |
| applications/lab_application | 1 | 7 | 0 | 8 |
| intergrax/fastapi_core | 1 | 7 | 0 | 8 |
| tests/system | 0 | 8 | 0 | 8 |
| tests/acceptance | 0 | 6 | 0 | 6 |
| applications/governed_contractor_application | 0 | 5 | 0 | 5 |
| applications/research_application | 0 | 5 | 0 | 5 |
| intergrax/scaffold | 0 | 5 | 0 | 5 |
| applications/dispute_sim_application | 0 | 4 | 0 | 4 |
| tests/e2e | 0 | 4 | 0 | 4 |
| applications | 0 | 3 | 0 | 3 |
| intergrax/hosting | 0 | 3 | 0 | 3 |
| tests/fixtures | 0 | 3 | 0 | 3 |
| tests/integration | 0 | 3 | 0 | 3 |
| applications/attestation_demo | 0 | 1 | 0 | 1 |
| applications/intergrax_assistant_application | 0 | 1 | 0 | 1 |
| applications/poc_template_application | 0 | 1 | 0 | 1 |

Product directories (changed files): `intergrax/applications/_shared` 32, `applications/local_workspace_application/workspaces` 7, `intergrax/fastapi_core/runs` 6, `applications/lab_application/host` 5, `applications/local_workspace_application/tests/host` 5, `intergrax/applications/cli` 5, `intergrax/scaffold` 5, `applications/governed_contractor_application/host` 4, `applications/legal_application/host` 4, `applications/legal_application/tests/serving` 4, `applications/local_workspace_application/host` 4, `applications/local_workspace_application/serving` 4, `applications/local_workspace_application/tests` 4, `applications/local_workspace_application/tests/workspaces` 4, `applications` 3, `applications/legal_application/tests/host` 3, `applications/local_workspace_application/docs` 3, `intergrax/hosting/engine` 3, `applications/dispute_sim_application/host` 2, `applications/legal_application` 2, `applications/legal_application/serving` 2, `applications/local_workspace_application/docs/product` 2, `applications/research_application/host` 2, `applications/attestation_demo/serving` 1, `applications/dispute_sim_application/serving` 1, `applications/dispute_sim_application/tests/host` 1, `applications/governed_contractor_application/serving` 1, `applications/intergrax_assistant_application/serving` 1, `applications/lab_application` 1, `applications/lab_application/serving` 1, `applications/lab_application/tests/host` 1, `applications/legal_application/docs` 1, `applications/local_workspace_application` 1, `applications/local_workspace_application/docs/proof` 1, `applications/poc_template_application/serving` 1, `applications/research_application` 1, `applications/research_application/docs` 1, `applications/research_application/tests/host` 1, `intergrax/applications/contracts/environment_profile` 1, `intergrax/applications/contracts` 1, `intergrax/applications/harness` 1, `intergrax/fastapi_core` 1, `intergrax/fastapi_core/errors` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-16 REG

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-REG-01 | OPEN | not determined | - | `none` |
| FRZ-REG-02 | OPEN | not determined | - | `none` |
| FRZ-REG-03 | OPEN | not determined | - | `none` |
| FRZ-REG-04 | OPEN | not determined | - | `none` |
| FRZ-REG-05 | OPEN | GAP | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REG-06 | OPEN | not determined | - | `none` |
| FRZ-REG-07 | OPEN | GAP | `026479a835` | `RE_B_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REG-08 | OPEN | not determined | - | `none` |
| FRZ-REG-09 | OPEN | not determined | - | `none` |
| FRZ-REG-10 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W2-05, AFS-W2-07, AFS-W4E-03. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 170 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/integrations | 5 | 86 | 4 | 95 |
| tests/unit | 2 | 53 | 0 | 55 |
| intergrax/marketplace | 0 | 5 | 0 | 5 |
| tests/integration | 0 | 5 | 0 | 5 |
| intergrax/capability_catalog | 0 | 4 | 0 | 4 |
| intergrax/agent_distribution | 0 | 2 | 0 | 2 |
| intergrax/core | 0 | 1 | 0 | 1 |
| intergrax_product_catalog.json | 1 | 0 | 0 | 1 |
| testing_support | 0 | 1 | 0 | 1 |
| tests/qualification | 0 | 1 | 0 | 1 |

Product directories (changed files): `intergrax/integrations/registry` 10, `intergrax/integrations/contracts` 5, `intergrax/capability_catalog` 4, `intergrax/integrations/_shared` 4, `intergrax/integrations/core` 4, `intergrax/integrations/providers/observability_backend/elasticsearch` 4, `intergrax/marketplace` 4, `intergrax/integrations/providers/document_parser/docling` 3, `intergrax/integrations/providers/observability_backend/opensearch` 3, `intergrax/integrations/providers/search_provider/bing` 3, `intergrax/integrations/providers/search_provider/google_cse` 3, `intergrax/agent_distribution` 2, `intergrax/integrations/_shared/p2` 2, `intergrax/integrations/_shared/p3` 2, `intergrax/integrations/_shared/p5` 2, `intergrax/integrations/providers/document_parser/whisper` 2, `intergrax/integrations/providers/document_parser/yt_dlp` 2, `intergrax/integrations/providers/observability_backend` 2, `intergrax/integrations/providers/observability_backend/braintrust` 2, `intergrax/integrations/providers/observability_backend/langsmith` 2, `intergrax/integrations/providers/observability_backend/prometheus` 2, `intergrax/integrations/providers/relational_store/sqlite` 2, `intergrax/integrations/providers/search_provider/google_places` 2, `intergrax/integrations/providers/search_provider/reddit` 2, `intergrax/core/qualification` 1, `intergrax/integrations/_shared/p4` 1, `intergrax/integrations/_shared/p6` 1, `intergrax/integrations/_shared/p7` 1, `intergrax/integrations/_shared/p8` 1, `intergrax/integrations/credentials` 1, `intergrax/integrations/providers/graph_store/arangodb` 1, `intergrax/integrations/providers/graph_store/neptune` 1, `intergrax/integrations/providers/graph_store/orientdb` 1, `intergrax/integrations/providers/observability_backend/arize` 1, `intergrax/integrations/providers/observability_backend/clickhouse` 1, `intergrax/integrations/providers/observability_backend/datadog` 1, `intergrax/integrations/providers/observability_backend/grafana` 1, `intergrax/integrations/providers/observability_backend/helicone` 1, `intergrax/integrations/providers/observability_backend/honeycomb` 1, `intergrax/integrations/providers/observability_backend/influxdb` 1, `intergrax/integrations/providers/observability_backend/langfuse` 1, `intergrax/integrations/providers/observability_backend/loki` 1, `intergrax/integrations/providers/observability_backend/mlflow` 1, `intergrax/integrations/providers/observability_backend/newrelic` 1, `intergrax/integrations/providers/observability_backend/opentelemetry_collector` 1, `intergrax/integrations/providers/observability_backend/otel` 1, `intergrax/integrations/providers/observability_backend/phoenix` 1, `intergrax/integrations/providers/observability_backend/posthog` 1, `intergrax/integrations/providers/observability_backend/sentry` 1, `intergrax/integrations/providers/observability_backend/signoz` 1, `intergrax/integrations/providers/observability_backend/splunk` 1, `intergrax/integrations/providers/observability_backend/tempo` 1, `intergrax/integrations/providers/observability_backend/wandb` 1, `intergrax/integrations/providers/relational_store/postgresql` 1, `intergrax/integrations/providers/sandbox_host/e2b` 1, `intergrax/integrations/providers/vector_store/pinecone` 1, `intergrax/integrations/providers/vector_store/qdrant` 1, `intergrax/marketplace/acquisition` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-17 REL

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-REL-01 | OPEN | not determined | - | `none` |
| FRZ-REL-02 | OPEN | not determined | - | `none` |
| FRZ-REL-03 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-04 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-05 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-06 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-07 | OPEN | not determined | - | `none` |
| FRZ-REL-08 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-09 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-10 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-REL-11 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W3-04, AFS-W3-10, AFS-W3-11. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 23 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/queueing | 1 | 9 | 0 | 10 |
| tests/unit | 6 | 3 | 0 | 9 |
| intergrax/distributed | 0 | 3 | 0 | 3 |
| tests/integration | 1 | 0 | 0 | 1 |

```text
intergrax/distributed/contracts/: M kv_store.py
intergrax/distributed/providers/: M redis_idempotency_store.py, M redis_kv_store.py
intergrax/queueing/: M task_index.py
intergrax/queueing/contracts/: M message_producer.py
intergrax/queueing/providers/: M broker_worker_base.py
intergrax/queueing/providers/document_store/: M document_store_task_queue.py
intergrax/queueing/providers/kafka/: M confluent_kafka_message_consumer.py, M confluent_kafka_message_producer.py, A kafka_delivery.py, M kafka_worker.py
intergrax/queueing/worker/: M execution.py, M registry.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-18 RPL

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-RPL-01 | OPEN | not determined | - | `none` |
| FRZ-RPL-02 | OPEN | not determined | - | `none` |
| FRZ-RPL-03 | OPEN | not determined | - | `none` |
| FRZ-RPL-04 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W3-17, AFS-W7-04. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (previous M3 (no published verdict for any row; reference point only)) to `0acf45a0dd`: 5 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/llm_adapters | 0 | 2 | 0 | 2 |
| tests/unit | 0 | 2 | 0 | 2 |
| tests/qualification | 0 | 1 | 0 | 1 |

```text
intergrax/llm_adapters/_shared/: M conformance.py, M openai_tool_call_interop.py
```

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-19 SEC

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-SEC-01 | OPEN | GAP | `026479a835` | `AFS_W7_05_M3_REAUDIT_RECORD.md` |
| FRZ-SEC-02 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-03 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-04 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-05 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-06 | OPEN | not determined | - | `none` |
| FRZ-SEC-07 | OPEN | not determined | - | `none` |
| FRZ-SEC-08 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-09 | OPEN | GAP | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |
| FRZ-SEC-10 | OPEN | PASS | `026479a835` | `RE_D_ROW_REAUDIT_VERDICT_M3.md` |

Evidence inputs (spec, non-scheduling): AFS-W3-07, AFS-W3-12, AFS-W3-13, AFS-W3-18. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (oldest published verdict SHA) to `0acf45a0dd`: 206 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| tests/unit | 17 | 58 | 0 | 75 |
| platform_proofs | 3 | 24 | 2 | 29 |
| intergrax/rag | 1 | 17 | 7 | 25 |
| intergrax/tools | 1 | 18 | 0 | 19 |
| intergrax/runtime | 1 | 12 | 1 | 14 |
| tests/qualification | 0 | 13 | 0 | 13 |
| intergrax/websearch | 0 | 6 | 4 | 10 |
| intergrax/fastapi_core | 1 | 7 | 0 | 8 |
| scripts/maintenance | 0 | 6 | 0 | 6 |
| intergrax/codecraft | 0 | 3 | 1 | 4 |
| tests/integration | 0 | 3 | 0 | 3 |

Product directories (changed files): `intergrax/fastapi_core/runs` 6, `intergrax/runtime/codecraft` 6, `intergrax/tools/providers/sandbox` 6, `intergrax/runtime/sandbox` 5, `intergrax/websearch/providers` 5, `intergrax/codecraft` 4, `intergrax/rag/document_loaders/handlers` 4, `intergrax/rag/vectorstore/providers` 4, `intergrax/tools/providers/observability` 4, `intergrax/rag/bootstrap` 2, `intergrax/rag/retrieval` 2, `intergrax/rag/retrievers/engine` 2, `intergrax/tools` 2, `intergrax/fastapi_core` 1, `intergrax/fastapi_core/errors` 1, `intergrax/rag/document_loaders/config` 1, `intergrax/rag/document_loaders/parsers` 1, `intergrax/rag/document_splitters/bootstrap` 1, `intergrax/rag/embedding/bootstrap` 1, `intergrax/rag/embedding/providers` 1, `intergrax/rag/embedding/registry` 1, `intergrax/rag/embedding/runtime` 1, `intergrax/rag/rerankers/bootstrap` 1, `intergrax/rag/retrievers/bootstrap` 1, `intergrax/rag/retrievers/pipeline` 1, `intergrax/rag/retrievers` 1, `intergrax/runtime/attestation` 1, `intergrax/runtime/tools` 1, `intergrax/runtime/workspace` 1, `intergrax/tools/core` 1, `intergrax/tools/invocation_pattern` 1, `intergrax/tools/providers/codecraft` 1, `intergrax/tools/providers/http` 1, `intergrax/tools/providers/speech` 1, `intergrax/tools/providers/vision` 1, `intergrax/tools/registry` 1, `intergrax/websearch/capture` 1, `intergrax/websearch/integration` 1, `intergrax/websearch/pipeline` 1, `intergrax/websearch/schemas` 1, `intergrax/websearch/service` 1.

Scoped verdict at the final M3: open. Auditor: open.

### AFS-W7-20 TYP

| row | checklist status | last published verdict | verdict SHA | verdict file |
| --- | --- | --- | --- | --- |
| FRZ-TYP-01 | OPEN | not determined | - | `none` |
| FRZ-TYP-02 | OPEN | not determined | - | `none` |
| FRZ-TYP-03 | OPEN | not determined | - | `none` |
| FRZ-TYP-04 | OPEN | not determined | - | `none` |
| FRZ-TYP-05 | OPEN | not determined | - | `none` |
| FRZ-TYP-06 | OPEN | not determined | - | `none` |

Evidence inputs (spec, non-scheduling): AFS-W2-04, AFS-W3-16, AFS-W3-17. Evidence already listed for these rows: `evidence_items.tsv` of the `9d91c812` impact map.

Changed inputs, `026479a835` (previous M3 (no published verdict for any row; reference point only)) to `0acf45a0dd`: 19 paths.

| area | A | M | D | total |
| --- | --- | --- | --- | --- |
| intergrax/contracts | 0 | 5 | 1 | 6 |
| intergrax/integrations | 1 | 4 | 0 | 5 |
| tests/unit | 0 | 4 | 0 | 4 |
| intergrax/applications | 0 | 1 | 1 | 2 |
| intergrax/distributed | 0 | 1 | 0 | 1 |
| intergrax/queueing | 0 | 1 | 0 | 1 |

```text
intergrax/applications/contracts/: D intent_route.py
intergrax/applications/contracts/environment_profile/: M sub_profiles.py
intergrax/contracts/: M context_assembly.py, M execution_continuation.py, M external_operation_redrive_effect_binding.py, D external_operation_redrive_trusted_effect_contracts.py, M idempotency_store.py, M scaling_policy.py
intergrax/distributed/contracts/: M kv_store.py
intergrax/integrations/contracts/: M document_parser.py, A document_parser_settings.py, M observability_backend.py, M search_hit.py, M search_provider.py
intergrax/queueing/contracts/: M message_producer.py
```

Scoped verdict at the final M3: open. Auditor: open.

## 4. Path rules used

| path pattern (regex) | families |
| --- | --- |
| `^tests/qualification/tenant_x/` | TEN |
| `^tests/qualification/trace_x/` | TRC |
| `^tests/qualification/state_x/` | STA |
| `^tests/qualification/harness_01/` | HRN |
| `^tests/qualification/ebh_5/` | RPL REG |
| `^tests/qualification/ebh_7/` | FRZ AUD EXE |
| `^tests/qualification/pdc_x/` | DEBT OBS SEC |
| `^tests/qualification/compat_x/` | CTR EVOL |
| `^tests/qualification/ent_audit_x/` | AUD |
| `^tests/qualification/roadmap_replay_x/` | AUD FRZ |
| `(^\|/)(tests/unit/\|tests/integration/\|intergrax/)(runtime/)?human/` | GOV REC |
| `(^\|/)(intergrax\|tests/unit\|tests/integration)/(runtime/)?nexus/` | EXE HRN TRC |
| `(intergrax\|tests/unit\|tests/integration)/runtime/task/` | EXE STA |
| `(intergrax\|tests/unit\|tests/integration)/runtime/execution/` | EXE GOV |
| `(intergrax\|tests/unit\|tests/integration)/(runtime/)?sandbox/` | SEC TEN |
| `(intergrax\|tests/unit\|tests/integration)/runtime/hooks/` | HRN CTL |
| `(intergrax\|tests/unit\|tests/integration)/runtime/interactions/` | GOV EXE |
| `(intergrax\|tests/unit\|tests/integration)/runtime/attestation/` | SEC TRC |
| `(intergrax\|tests/unit\|tests/integration)/runtime/external_operations/` | EXE REC |
| `(intergrax\|tests/unit\|tests/integration)/(runtime/)?(events\|observability)/` | OBS TRC |
| `(intergrax\|tests/unit\|tests/integration)/(runtime/)?queueing/` | REL TEN STA |
| `(intergrax\|tests/unit\|tests/integration)/(fastapi_core)/` | SEC TEN PRD |
| `(intergrax\|tests/unit\|tests/integration)/(runtime/)?tools/` | PLG SEC EXE |
| `(intergrax\|tests/unit\|tests/integration)/(runtime/)?(rag\|retrieval)/` | SEC PLG |
| `(intergrax\|tests/unit\|tests/integration)/integrations/` | PLG REG |
| `^intergrax/applications/\|^tests/(unit\|integration)/applications/` | PRD TEN CFG |
| `^applications/` | OWN PRD BND |
| `^agents/\|^tests/unit/agents/` | EXE HRN BND |
| `(intergrax\|tests/unit)/(scaffold\|cli)/` | PRD DOC |
| `(intergrax\|tests/unit)/autonomous_work/` | EXE GOV OWN |
| `/contracts/` | CTR TYP |
| `(intergrax\|tests/unit)/debug/` | OBS TEN |
| `^scripts/governance/\|^tests/unit/governance/` | AUD FRZ |
| `^scripts/maintenance/\|^tests/unit/maintenance/` | SEC AUD |
| `^scripts/observer/` | OBS |
| `^platform_proofs/\|^tests/(unit/)?platform_proofs/` | PRD SEC |
| `^docs/` | DOC FRZ |
| `^intergrax_product_catalog\.json$` | REG PLG DOC |
| `^testing_support/\|^tests/(fixtures\|system\|e2e)/` | TEN EXE PRD |
| `(intergrax\|tests/unit)/(runtime/)?(memory\|context)/` | STA TEN |
| `(intergrax\|tests/unit)/llm_adapters/` | PLG RPL |
| `(intergrax\|tests/unit)/(runtime/)?(replay\|long_running)/` | REC STA |
| `^intergrax/agents/` | EXE HRN |
| `/collaborative_work/` | OWN GOV |
| `/websearch/` | PLG SEC |
| `^tests/acceptance/` | PRD DOC |
| `/agent_distribution/\|/marketplace/` | PLG REG OWN |
| `/capability_catalog/\|/core/qualification/` | REG PLG |
| `/core/plugins/` | PLG |
| `/distributed/` | REL STA |
| `/api/fastapi_core/` | SEC TEN PRD |
| `/hosting/` | PRD |
| `^tests/unit/cursor/` | AUD |
| `^tests/unit/guides/` | DOC |
| `^tests/unit/qualification/` | REG FRZ |
| `^tests/unit/runtime/(architecture\|qualification)/` | EXE BND FRZ TEN |
| `/codecraft/` | EXE SEC |
| `/resilience/` | REL |
| `/security/` | SEC |
| `/token_optimization/` | CFG |
| `/vendor_knowledge/` | TEN PLG |
| `/workspace/` | SEC TEN |
| `^tests/unit/scripts/` | AUD FRZ |
| `^tests/unit/testing_support/` | AUD |
| `^tests/integration/(runtime\|scenarios)/` | OBS STA |
| `^tests/integration/autonomous_work/` | EXE GOV OWN |

# ECS-S5-39 - disposition record for EDER-N-0001 and EDER-N-0002

Revision (read and changed from): `f717a5ad7` (`development`) for EDER-N-0001; `889c64e6ea9b6c3e6b9b2d19acd5a49d94caadc7` for the EDER-N-0002 fix. Contract C-DSP, verification V-DSP.
Register: `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (rows 1070 and 1071). Both rows now read `disposition` VERIFICATION_PENDING, with the evidence in `current_head_evidence`. No row is closed: `lifecycle_state` stays INGESTED (impact UNKNOWN and audit need undecided block triage), and closure conditions, next track, severity, impact and owners are unchanged (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`, section "Evidence-debt rows (C05)"). In `reconciliation.json` the `triage` counters for disposition and lifecycle are recomputed from the register; this also takes in the four earlier closures that those counters did not show.

Decisions of 2026-12-11 (chat): EDER-N-0001 by the Operator; EDER-N-0002 by the orchestrator (technical choice). Acceptance criteria unchanged.

Result: both rows have a delivered fix. Independent verification (PR review) is not claimed by this record.

## Table (V-DSP)

| Row | Register state before this change | Disposition type | Evidence link |
|---|---|---|---|
| EDER-N-0001 | `register_class` DECISION_PENDING; `disposition` DECISION_PENDING; `lifecycle_state` INGESTED; owner ARCH-FREEZE (CONFIRMED via `OP-EC-01/OD-EQO-09=A`); severity MEDIUM (OWNER_RATED); impact UNKNOWN | Delivered fix (independent verification: PR review) | below |
| EDER-N-0002 | `register_class` DEBT; `disposition` DECISION_PENDING; `lifecycle_state` INGESTED; owner DUP-X (CONFIRMED); severity UNRATED; impact UNKNOWN | Delivered fix (independent verification: PR review) | below |

Counts: 2 rows in scope, 2 recorded, 2 dispositioned, 0 exact blockers, 0 missing, 0 double.

## EDER-N-0001 (Q-WA-03)

- Claim: the retrieval source scope (S2b) was relocated to `intergrax/contracts/rag_retrieval_source_scope.py` by T-IGX-043-G without deciding who may bind it.
- Closure condition (register, exact wording): "Binding authority named and enforced at the composition root, or the relocation recorded as a scoped limitation."
- Operator decision (2026-12-11): the host application that resolves source membership decides which sources retrieval is restricted to; the LocalSearch step (`agents/local_search/steps/search_job.py`) is the only production binder; a gate test enforces this.
- Defect found against the condition: no composition root restricted who may supply `allowed_source_ids`. `POST /v1/local_workspace/run` forwards `body.metadata` into the task, and the step bound whatever it carried.
- Delivered, enforcement: `applications/local_workspace_application/host/source_scope_authority.py` is the one owner. The composition root (`host/factory.py`) creates the authority, hands it to the membership resolver (`WorkspaceAskService`), and wraps host task execution for every entry point it builds (HTTP run, interaction intake, scheduler, task control, MCP, ask). A task carrying `allowed_source_ids` without a matching grant is refused before execution; `/run` answers 403 `source_scope_not_host_granted`. The grant is an HMAC with a per-process key over tenant, task, workspace, collection and the source ids.
- Delivered, binder: `tests/unit/architecture/test_rag_source_scope_single_binder_gate.py` fails when any other module under `intergrax/`, `agents/` or `applications/` (test directories excluded) imports or references `bind_rag_retrieval_source_scope`, `rag_retrieval_source_scope` or the context variable; the re-export module `intergrax/tools/providers/rag/source_scope_transport.py` may import them but may call nothing.
- Proof: `applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py`. Red on the unchanged production code: 4 failed, 1 passed (`/run` answered 200 for a missing grant, a forged grant and an empty scope; direct host execution did not refuse). Green with the fix, including tampered, replayed and foreign-authority grants; the ask path's own scope still reaches retrieval.
- Closure condition: "named" by the decision; "enforced at the composition root" by the guard above. The scoped-limitation branch is not used. Closing the row stays with a reviewer.

## EDER-N-0002 (Q-WA-07)

- Claim: duplicate orchestration enums exist in Tier-1 runtime and Tier-3 application wiring.
- Closure condition (register): "One canonical definition with the other tier importing it through a neutral contract, or an explicit statement that the mirror is intended."
- Decision (orchestrator, 2026-12-11): one canonical definition.
- Inventory: AST scan of enum classes under `intergrax/`, `agents/`, `applications/` (tracked files, test directories excluded) for equal names or equal member value sets in orchestration, planner, classifier, graph, merge and Nexus paths. Matches for the row (Tier-1 runtime and Tier-3 application wiring): `NexusPlannerKind` and `NexusClassifierKind`, each defined in `intergrax/applications/_shared/orchestration_wiring.py` and `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py` with identical members. `MergeStrategy` and `MultiAgentOrder` already had one definition. Other equal value sets found are not an application-wiring mirror of a runtime orchestration enum and are not covered by this row.
- Delivered: both enums are defined once in `intergrax/contracts/orchestration_enums.py`; both wiring modules import them. Test: `test_nexus_kind_enums_single_definition` in `tests/unit/architecture/test_wa_contract_relocation_parity.py`.
- Pins checked: `rw_gates_contract_census_unratified.txt` lists neither enum; `nexus_import_inventory.py` lists the runtime module by path (unchanged); the typing ratchet passes at the tracked baseline.
- Register fields still open for their owners: severity UNRATED, impact UNKNOWN, audit need undecided.

## Commands (reproduce)

```text
uv run pytest applications/local_workspace_application/tests/host/test_source_scope_binding_authority.py applications/local_workspace_application/tests/host/test_execution_surface_convergence.py applications/local_workspace_application/tests/host/test_local_workspace_host_smoke.py applications/local_workspace_application/tests/host/test_task_executor.py applications/local_workspace_application/tests/serving/test_lkw_intake_execution_identity.py applications/local_workspace_application/tests/test_lkw_evidence_metadata.py applications/local_workspace_application/tests/test_run_artifact_metadata.py applications/local_workspace_application/tests/conversation/test_scoped_ask_conversation.py applications/local_workspace_application/tests/workspaces/test_scoped_ask_service.py applications/local_workspace_application/tests/workspaces/test_scoped_ask_preranking.py applications/local_workspace_application/tests/workspaces/test_ask_workspace_contract.py applications/local_workspace_application/tests/workspaces/test_ask_workspace_persistence.py applications/local_workspace_application/tests/workspaces/test_slack_ask_orchestration.py applications/local_workspace_application/tests/workspaces/test_hybrid_ask_service.py tests/unit/architecture/test_rag_source_scope_single_binder_gate.py tests/unit/architecture/test_wa_contract_relocation_parity.py agents/local_search/tests/test_search_job.py -q   # 127 passed
uv run python -m scripts.governance.check_enterprise_debt_register
uv run python -m scripts.qualification.ec_register_triage --check
git grep -nE "class Nexus(Planner|Classifier)Kind" -- intergrax   # contracts/orchestration_enums.py only
```

## Limits

- Not independent: this record states no verdict on correctness. ECS-S3-15 owns the register-wide disposition and may take this record as input.
- The background ingest worker is not wrapped: it builds task metadata from a fixed key set that has no `allowed_source_ids`, so a job payload cannot assert a scope.
- `model_runtime_proof/runtime.py` is a proof-only composition with its own executor and is not covered.
- `tests/unit/qualification/test_ec_register_triage.py::test_committed_register_is_fully_gated` fails on `development` and here: three rows closed earlier (EDER-F-0134, F-0158, F-0159) have no triage blockers and are not TRIAGED. Not changed by this work.
- The key lives in the process: a scoped task cannot be executed again after a restart (it is refused).
- Enforcement is at the host execution boundary, not inside the step; another host composing LocalSearch has to apply its own authority. The binder gate does not see dynamic access (`getattr` by string).

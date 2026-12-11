# ECS-S5-39 - disposition record for EDER-N-0001 and EDER-N-0002

Revision (read and changed from): `889c64e6ea9b6c3e6b9b2d19acd5a49d94caadc7` (`development`). Earlier read: `3390aebb1917a398698d3002069b49908b3f6a36`. Contract C-DSP, verification V-DSP.
Register: `docs/project/maintainers/qualification/enterprise_debt_register/register.jsonl` (rows 1070 and 1071). This record does not edit the register or any row status; the closure rule says mechanical derivation never closes a row and confirming owners, exceptions and BLOCKS changes are Operator decisions (`ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md`, section "Evidence-debt rows (C05)").

Decisions of 2026-12-11 (chat): EDER-N-0001 by the Operator; EDER-N-0002 by the orchestrator (technical choice). Acceptance criteria unchanged.

Result: EDER-N-0002 has a delivered fix. EDER-N-0001 has a recorded Operator decision and an enforcing gate test, but the register closure condition is not met, so it stays an exact blocker (spec 1.8: an exact blocker is not a disposition). The ECS-S5-39 acceptance is NOT met yet.

## Table (V-DSP)

| Row | Register state at the revision | Disposition type | Evidence link |
|---|---|---|---|
| EDER-N-0001 | `register_class` DECISION_PENDING; `disposition` DECISION_PENDING; `lifecycle_state` INGESTED; owner ARCH-FREEZE (CONFIRMED via `OP-EC-01/OD-EQO-09=A`); severity MEDIUM (OWNER_RATED); impact UNKNOWN | Exact blocker (no disposition) | below |
| EDER-N-0002 | `register_class` DEBT; `disposition` DECISION_PENDING; `lifecycle_state` INGESTED; owner DUP-X (CONFIRMED); severity UNRATED; impact UNKNOWN | Delivered fix (independent verification: PR review) | below |

Counts: 2 rows in scope, 2 recorded, 1 dispositioned, 1 exact blocker, 0 missing, 0 double.

## EDER-N-0001 (Q-WA-03)

- Claim: the retrieval source scope (S2b) was relocated to `intergrax/contracts/rag_retrieval_source_scope.py` by T-IGX-043-G without deciding who may bind it.
- Closure condition (register, exact wording): "Binding authority named and enforced at the composition root, or the relocation recorded as a scoped limitation."
- Operator decision (2026-12-11): the host application that resolves source membership decides which sources retrieval is restricted to; the LocalSearch step (`agents/local_search/steps/search_job.py`) is the only production binder; a gate test enforces this.
- Delivered: `tests/unit/architecture/test_rag_source_scope_single_binder_gate.py` fails when any other module under `intergrax/`, `agents/` or `applications/` (test directories excluded) imports or references `bind_rag_retrieval_source_scope`, `rag_retrieval_source_scope` or the context variable; the re-export module `intergrax/tools/providers/rag/source_scope_transport.py` may import them but may call nothing. Observed path: `applications/local_workspace_application/workspaces/ask_service.py` sets `metadata["allowed_source_ids"]`; the step parses it and binds it around the `rag.retrieve` call.
- Why the closure condition is not met:
  1. "named": met by the decision above.
  2. "enforced at the composition root": not met. The binder is an agent step, not a composition root, and the gate is a source check in CI. No composition root restricts which host may supply `allowed_source_ids`: whoever builds the task metadata supplies it. The gate does not see dynamic access (`getattr` by string).
  3. "relocation recorded as a scoped limitation": not done. The decision does not state a limitation, and accepting one is the Operator's.
- Exact blocker: missing input = Operator choice between (a) accepting the single-binder gate as enforcement for this row (changes how the criterion is read), (b) recording the relocation as an accepted scoped limitation, bounded by this gate (the second branch of the closure condition), (c) a new product item that enforces the host authority at composition (the host passes a scope authority to the step). Recommendation: (b). Owner = Operator, with ARCH-FREEZE as vocabulary owner; revision = `889c64e6ea9b6c3e6b9b2d19acd5a49d94caadc7`; unblocked by = that decision under C-DEC, or delivery of (c).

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
uv run pytest tests/unit/architecture/test_rag_source_scope_single_binder_gate.py tests/unit/architecture/test_wa_contract_relocation_parity.py tests/unit/applications/test_orchestration_wiring.py tests/unit/applications/test_wa_wiring_port_inversion.py tests/unit/runtime/architecture/test_wa_boundary_inversion_gate.py tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/architecture/test_rw_gates_contract_census.py tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py -q   # 103 passed
git grep -nE "class Nexus(Planner|Classifier)Kind" -- intergrax   # contracts/orchestration_enums.py only
```

## Limits

Not independent: this record states no verdict on correctness. Register status is unchanged. ECS-S3-15 owns the register-wide disposition and may take this record as input.

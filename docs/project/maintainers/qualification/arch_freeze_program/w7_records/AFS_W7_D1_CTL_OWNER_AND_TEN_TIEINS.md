# AFS-W7-05 D1: A4-034 owner record (R10) and FRZ-TEN tie-ins for FRZ-CTL-04/06/07/09/11

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).
Item: AFS-W7-05 (package D1). Subject: M3'''' = `62568be1ca2cd33e0d5365ce842372a41a72ce04`.
Rulings used: OD-AF-28 R10 (A4-034) and OD-AF-38-W7-ROW-AUDIT-RULINGS-M3P5-2026-12-20.md (ruling 5; published by the M3^5
package, cited here by name only). This record marks no row PASS and changes no status.

## 1. A4-034 owner record (R10): retry budgets

R10 (OD-AF-28): designate `intergrax/contracts/retry_budget.py` the single owner; record the other two budgets as
implementations of that contract, "after the independent auditor confirms by import graph"; if the import check does not confirm
derivation, fallback (b) needs a new ruling. OD-AF-38 ruling 5 (as cited in the D brief): `StepRetryBudget` is an independent
mechanism. D only; no code is changed.

Import-graph facts at M3'''' (grep of `intergrax/` for `retry_budget` imports and class definitions):

| Mechanism | Defined at | Imports `contracts.retry_budget` | Importers in production code | Record |
|---|---|---|---|---|
| `RetryBudgetPort`, policy, identity, exhausted error | `intergrax/contracts/retry_budget.py` | n/a (the contract) | six modules (rows below) | owner of the contract |
| `LocalProviderRetryBudget(RetryBudgetPort)` | `intergrax/runtime/resilience/local_provider_retry_budget.py:75` | yes (line 11) | wiring through `intergrax/runtime/resilience` | implementation of the contract |
| provider retry budget (adapter side) | `intergrax/llm_adapters/_shared/provider_retry_budget.py` | yes (line 8, `RetryBudgetPort`) | `llm_adapters/_shared/resilience.py`, `retry.py` also import the contract; `llm_adapters/contracts/provider_error.py` and `contracts/provider_rate_limit.py` import it too | implementation of the contract |
| `StepRetryBudget` (IDEAL-22.6) | `intergrax/runtime/reliability/step_retry_budget.py:11` | **no** (imports only `dataclasses`) | none in `intergrax/`; used by three test files under `tests/unit/runtime/architecture/` (`test_ideal_harness_l3_w2_depth_gate.py`, `test_npsc5e_r1_execution_retry_attempt_semantics.py`, `test_npsc5e_r1_final_retry_attempt_qualification.py`) | independent mechanism (OD-AF-38 ruling 5); the R10 import check does not show derivation |
| `RetryBudget(retries_max)` | `intergrax/fastapi_core/execution/governance/contracts.py:41` | **no** (imports only `FailureInfo`) | `governance/defaults.py:11,47` | OPEN - D: a further retry-budget type that neither R10 nor ruling 5 names; its disposition is not ruled here (at the time of writing; ruled by OD-AF-41 ruling 5, 2026-12-21: independent mechanism, not consolidated) |

Result:

- Two budgets derive from the contract by import (the runtime local provider budget and the adapter-side provider budget).
- `StepRetryBudget` does not derive from it; under ruling 5 it is recorded as independent, so R10's "implementations of that
  contract" wording is not extended to it. Rows FRZ-REL-02 and FRZ-REL-07 may cite this record; whether they may count it as
  one owner is a D2 matter (D2 edits the matrix rows).
- OPEN - D: which three budgets R10 meant is not written in the record (title: "three retry budgets"). This record lists four
  distinct types found by grep. The Operator or auditor names the third or confirms the list. OD-AF-41 ruling 5 (2026-12-21)
  rules the fourth type only (`fastapi_core` `RetryBudget`); which three budgets R10 meant stays open.
- OPEN - D (superseded): the `fastapi_core` `RetryBudget` needs a ruling (contract-derived, independent, or dead code). Ruled by
  OD-AF-41 ruling 5 (Operator, 2026-12-21): `RetryBudget` in `intergrax/fastapi_core/execution/governance/contracts.py` is an
  independent mechanism and is not consolidated with the other budget or retry mechanisms. No row status changes.

## 2. FRZ-TEN tie-ins (control-plane rows)

Source for the tenant verdicts: `tests/qualification/control_planes/ctrl_x/catalog.py` (CTRL-X plane catalog). FRZ-TEN state at
M3'''': 10 of 12 rows PASS, FRZ-TEN-11 and FRZ-TEN-12 open (`AFS_W7_06_TEN_ROW_RECORD_M3PPPP.md`; TEN-11: OPEN - E,
PDC-D6-R017 / EX-D6-04; TEN-12: OPEN - T + D). State at `112a1eb9` (AFS-W7-05; candidate evidence, not final M3 evidence): TEN-11 is provisional (the MCP exposure run for PDC-D6-R017, `mcp_server_x`, passed 183; the repeat at final M3 is OPEN - E); TEN-12: `TENANT_X_DELTA_PIN_SHA` moved to `62568be1ca2cd33e0d5365ce842372a41a72ce04` (OD-AF-38 ruling 8), run at final M3 OPEN - E. Each tie-in states a fact; it does not turn the CTL row's tenant clause into a PASS.

- **FRZ-CTL-04 (CX-04 Evaluation).** The catalog verdict for the tenant clause is `NOT_APPLICABLE_WITH_EVIDENCE`. The cited nodes
  include `test_r2_eval_05_base_observation_tenant_id_contract` (`OnlineEvaluationObservation` carries an optional `tenant_id`;
  blank is rejected). The tenant surface of evaluation is checked under FRZ-TEN-01 and FRZ-TEN-07 (PDC-D5-R015:
  `online_evaluation_registry.py:68-100`, `evaluation_assembly_resolver.py:51-52`).
- **FRZ-CTL-06 (CX-06 Observability).** Tenant verdict `PASS`. Nodes:
  `test_otlp_transport_port_export_is_typed_observability_export_payload` and `test_instance_isolation_between_environments`.
  The tenant clause rests on FRZ-TEN (10 of 12 at M3'''').
- **FRZ-CTL-07 (CX-07 Diagnostics).** Tenant verdict `PASS`. Nodes: `test_record_without_active_execution_id_fails_closed` and
  `test_bridge_records_failure_evidence_without_changing_outcome`. The tenant clause rests on FRZ-TEN.
- **FRZ-CTL-09 (CX-09 Skills).** Tenant verdict `PASS`. Nodes are the PLUG-03 skill gateway tests. The tenant clause rests on FRZ-TEN.
- **FRZ-CTL-11 (CX-11 Capability Graph).** Tenant verdict `PASS`. Nodes: `test_validate_strict_capability_graph_deploy_blocks_experimental_agent`
  and `test_capability_graph_catalog_does_not_own_binding_identity_resolution`. The tenant clause rests on FRZ-TEN.
- For CX-06, CX-07, CX-09 and CX-11 the tenant clause depends on FRZ-TEN, which has two open rows (TEN-11 MCP exposure
  security, TEN-12 production delta). Until they close, the tie-in is "depends on", not "closed by". (State at `112a1eb9`: TEN-11 provisional, TEN-12 pin moved; see the paragraph above.)

Update 2026-12-21 (AFS-W7-05 row re-audit at M3 `026479a835588a281517cf302e390e6770b725bc`; this update changes no CTL row status): the statements above about "10 of 12" and TEN-11 and TEN-12 open describe M3'''' and are superseded as history. At M3 the local runs `mcp_server_x_0` (109 passed) and `mcp_server_x_1` (74 passed), the MCP exposure suites for PDC-D6-R017, and `tenant_x_0` (222 passed) are on record (`AFS_W7_05_M3_RUN_INDEX.md` section 3), and the independent row audit ([`RE_B_ROW_REAUDIT_VERDICT_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/RE_B_ROW_REAUDIT_VERDICT_M3.md)) reads the CTL line as: TEN-11 and TEN-12 PASS at M3, "10 of 12" in this document stale, TEN-10 still GAP. FRZ-TEN-10 had no run of its two nodes at M3 until now: `test_nt_ten_10_3_default_tenant_detector.py` (4 passed) and `test_rw_tenant_mcp_client_asserted_tenant.py` (5 passed) ran in a clean checkout at M3, exit 0 (digests in [`AFS_W7_05_M3_REAUDIT_RECORD.md`](AFS_W7_05_M3_REAUDIT_RECORD.md) section 3). That is evidence that exists, not a statement that the CTL tenant clauses pass; the auditor confirms afterwards. The tie-ins stay "depends on", not "closed by".

## 3. Catalog replay count (FRZ-CTL-05/08/10 text)

The checklist cited "proof replay 44/44". At M3'''' the catalog replay inventory asserts 46
(`tests/qualification/control_planes/ctrl_x/test_ctrl_x_proof_replay_gates.py:48`). The two added nodes are the R21e T-2 gate
(`catalog.py:195-196` and `:223-224`: `test_wa_13_agents_tree_uses_only_integration_contract_leaves` and its AST-bypass node).
Local P2: 79 passed, including `test_ctrl_x_exact_proof_replay_all_catalog_nodes_pass`. OD-AF-29 R21e ratifies the gate as the owner
decision. The checklist rows FRZ-CTL-08 and FRZ-CTL-10 now say so; rows FRZ-CTL-05, -06, -07, -09, -11 and -12 still read
"44/44"; D1 did not change them (outside the brief list; OPEN - D). Update (AFS-W7-13): the checklist rows FRZ-CTL-01 to
FRZ-CTL-12 now cite the 46-node inventory and no row reads "44/44"; the point is settled.

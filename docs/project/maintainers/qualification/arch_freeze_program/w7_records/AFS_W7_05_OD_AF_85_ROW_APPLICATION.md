# AFS-W7-05: application of OD-AF-85 to rows FRZ-REG-07, FRZ-DOC-01, FRZ-PLG-08, FRZ-SEC-05, FRZ-REG-05, FRZ-HRN-08 and the strict-posture sandbox fallback

**Prepared before the final pin; claims no outcome.**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05). Item: AFS-W7-05-P352.

Ruling record: [`OD-AF-85-DECISION-PACKAGE-T4-277D417A-2026-12-27.md`](../operator_decisions/OD-AF-85-DECISION-PACKAGE-T4-277D417A-2026-12-27.md). M3 candidate of the ruling: `277d417a70050850833c078bab1818be92d36145` (G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`). The final pins are `<G2>`, `<R>`, `<FCS>`, `<M3>` and are open.

Status after this record was written: the point 1 product fix was delivered by PR 2361, which is merged into `development` (merge commit `7f6de042208e7b643574bd4dbd73933fe78269f2`) and G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` is pinned ([`OD-AF-99`](../operator_decisions/OD-AF-99-G2-PIN-4d605cc0-2026-12-27.md)). The fix is not verified by a row auditor; this note rules no row.

This record applies rulings. It gives no PASS verdict, moves no row status, changes no requirement, acceptance criterion or exception status, and does not edit the known-red register. Verdicts named below are those of the T4 row verdict index [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](AFS_W7_T4_ROW_VERDICT_INDEX.md). Point 1 (cross-tenant read through `rag.retrieve`, DF-250) is a product fix and is not applied here; the rows it affects are re-ruled by the row auditors.

Every row below carries to the final pin only where the ruled evidence is unchanged. The "input files to diff" lists are the files the cited ruling names; they are a starting point, not proof that nothing else matters. Command form: `git diff --name-only 277d417a70 <M3> -- <files>`.

## FRZ-REG-07

- **Ruling (point 2), quoted:** "the unmatched red node `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py::test_the_shipped_context_entry_point_does_not_block_a_strict_catalog` is a known red of class OUT; repair after CLOSED (DF-242)." And: "Until CLOSED the record of the class of the node in point 2 is this decision."
- **Changed:** this record; the decision cell of DF-242 in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). No known-red register row.
- **Evidence:** [WP-K addendum 2](rows_m3_277d417a/WP_K_RERULING_T4_REG07.md) (run 52013211953, job `reg07-delta`, at T4).
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py`, `tests/unit/platform_plugins/test_reference_enterprise_plugin.py`, `tests/conftest.py`; the delta test list of the addendum (`git diff --name-only --diff-filter=AMR 026479a835 <M3> -- ':(glob)tests/**/test_*.py'`).
- **Limits:** one node. No other red node is covered.
- **Return conditions:** repair after CLOSED (DF-242).
- **Auditor still confirms:** (1) the only unmatched red at `<M3>` is this node, with the same cause; (2) the other seven points of the addendum hold for the delta at `<M3>`.

## FRZ-DOC-01

- **Ruling (point 3), quoted:** "**FRZ-DOC-01** (four documents show `interaction_surface` as current; DF-240; WP-J addendum section 2.2): RESIDUAL."
- **Changed:** this record; the decision cell of DF-240.
- **Evidence:** [WP-J addendum](rows_m3_277d417a/WP_J_RERULING_T4.md) section 2.2.
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md`, `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`, `docs/project/technical/guides/HARNESS_ENVIRONMENT.md`, `docs/project/architecture/satellites/LLM_ADAPTERS_providers_catalog.md`, `docs/project/architecture/INTEGRATIONS.md`, `intergrax/integrations/contracts/base.py`, `intergrax/integrations/providers/layout.py`, `intergrax/integrations/providers/notification_channel/slack/manifest.py`, `intergrax/integrations/providers/notification_channel/teams/manifest.py`.
- **Limits:** the defect named in the decision only; any other docs/code disagreement is not covered.
- **Return conditions:** none stated by the decision. DF-240 records "Remove the category from the four documents."
- **Auditor still confirms:** no further canonical document shows the category as current at `<M3>`, and no new docs/code disagreement exists under this row.

## FRZ-PLG-08

- **Ruling (point 4), quoted:** "**FRZ-PLG-08** (the reopen sentence is missing in `PLATFORM_PLUGINS.md`; DF-241; WP-J addendum section 5): RESIDUAL."
- **Changed:** this record; the decision cell of DF-241.
- **Evidence:** [WP-J addendum](rows_m3_277d417a/WP_J_RERULING_T4.md) section 5 (UPGRADE part only).
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `docs/project/architecture/PLATFORM_PLUGINS.md`, `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` (Q-RW-19), `docs/project/maintainers/qualification/arch_freeze_program/rw_plan_binding_record/RW_PLAN_v21.md`; the plugin lifecycle code of the reversible and scoped part, which the addendum carries from the M3 verdict (file list: not determined).
- **Limits:** the decision does not turn the UPGRADE part into PASS or N/A.
- **Return conditions:** none stated by the decision. DF-241 records "Add a reopen condition."
- **Auditor still confirms:** no plugin UPGRADE operation is added or composed on a supported product path at `<M3>`; the reversible and scoped part still holds.

## FRZ-SEC-05

- **Ruling (point 5), quoted:** "the three replays run, against one authorised by OD-AF-41 ruling 7, are accepted."
- **Changed:** this record; the decision cell of DF-247.
- **Evidence:** [WP-G addendum](rows_m3_277d417a/WP_G_RERULING_T4.md) point 4; runs 51959818443, 51960467859, 52013211953.
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `intergrax/runtime/sandbox/sandbox_runtime.py`, `intergrax/tools/providers/sandbox/service.py`, `tests/integration/runtime/sandbox/reference_substrate/test_reference_physical_egress_qualification.py`, `tests/integration/runtime/sandbox/reference_substrate/test_reference_substrate_lifecycle.py`; the full list of sandbox paths the WP-G ruling compared: not determined here.
- **Limits:** the three replays already run are accepted. A further replay at `<M3>` is not authorised by this decision. The E2B, Modal and Daytona part stays `NOT_CLAIMED` (OD-AF-18, X-2).
- **Return conditions:** none stated by the decision.
- **Auditor still confirms:** whether the T4 replay result carries to `<M3>` (identical relevant inputs or an equivalence record).

## FRZ-REG-05

- **Ruling (point 6), quoted:** "**FRZ-REG-05** (WP-K addendum): the reading that the class OUT nodes of OD-AF-79 are outside the row is confirmed."
- **Changed:** this record only (no deferred finding is named by the point).
- **Evidence:** [WP-K addendum](rows_m3_277d417a/WP_K_RERULING_T4.md) section 1.
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`, `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`, `tests/qualification/prod_q/test_prod_q_p0_integrity.py`, `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/build_campaign_b_closure.py` and the specification it reads, the impact map under `intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json`, and the three OD-AF-79 nodes under `tests/qualification/pdc_x/`.
- **Limits:** the class OUT nodes of OD-AF-79 only. The addendum's reading of OD-AF-45 is not named by this point.
- **Return conditions:** completing the impact map stays deferred until after CLOSED (OD-AF-79, DF-234).
- **Auditor still confirms:** the stale-inventory count at `<M3>` is zero outside the excluded sets; the inventory pins recompute.

## FRZ-HRN-08 (`EX-L-10` only)

- **Ruling (point 7), quoted:** "**FRZ-HRN-08, `EX-L-10`** (exception confirmation at M3; WP-E ruling after triage): RESIDUAL." And: "Point 7 covers the `EX-L-10` item only, not the other content of FRZ-HRN-08."
- **Changed:** this record only. The row's FAIL from DF-250 stays with point 1; the decision cell of DF-250 records point 1.
- **Evidence:** [exception confirmation at M3](AFS_W7_10_EXCEPTION_CONFIRMATION_M3.md) (`EX-L-10`); [WP-E ruling after triage](rows_m3_277d417a/WP_E_RERULING_T4_AFTER_TRIAGE.md).
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `intergrax/runtime/long_running/scheduler.py`; the hosts' recurrence configuration (file list: not determined).
- **Limits:** recurring tasks have no overlap guard; a one-shot can end unexecuted when the authority service fails; no shipped host enables recurrence (as recorded in the exception confirmation).
- **Return conditions:** none stated by the decision.
- **Auditor still confirms:** no shipped host enables recurrence at `<M3>`; the rest of FRZ-HRN-08 is ruled on its own evidence after the DF-250 fix.

## Strict-posture sandbox fallback (DF-249)

- **Ruling (point 8), quoted:** "**Strict-posture sandbox fallback** (DF-249, Low, no shipped host reaches it; established by reading, no probe; WP-G triage, reading B): RESIDUAL, recorded limitation."
- **Changed:** this record; the decision cell of DF-249.
- **Evidence:** [WP-G triage](rows_m3_277d417a/WP_G_TRIAGE_T4_TEN_SANDBOX.md), reading B.
- **Carry:** carries to the final pin only where the ruled evidence is unchanged.
- **Input files to diff:** `intergrax/runtime/nexus/agents/acp_uaep_shim.py`, `intergrax/runtime/workspace/exec_ctx_isolation.py`, `intergrax/tools/invocation_wiring.py`, `intergrax/applications/_shared/sandbox_wiring.py`, `intergrax/runtime/sandbox/sandbox_runtime.py`, `intergrax/tools/providers/sandbox/service.py`, `intergrax/runtime/nexus/agents/runtime_request_bridge.py`.
- **Limits:** library behaviour; no probe was run.
- **Return conditions:** none stated by the decision. The triage notes a later fix (refuse in strict posture when no manager is bound).
- **Auditor still confirms:** no shipped host reaches the path at `<M3>`.

## Closing statement

This record gives no PASS, moves no status and does not edit the known-red register. It decides nothing about ENTRY, admission or CLOSED.

# AFS-W6-03 independent audit package: TOOL-LIFE-X RA-1 and DIST-SCALE-X

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W6-03; acceptance: verdicts CLOSED per N3; evidence V-AUD)
Status: PACKAGE ONLY. No verdict is recorded here. No CLOSED claim, no PASS claim.
Prepared by: executor session (not an auditor). The audit must come from a session distinct from planner, implementer, executor and signer.

## 1. Existing-verdict check (result: no valid independent CLOSED verdict exists)

| Family | Existing record | Verdict | Valid for N3? |
| --- | --- | --- | --- |
| TOOL-LIFE-X | `iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE/AUDIT_REPORT.md` @ `1548640708c8` | CONDITIONAL / chain gate STOP | no |
| TOOL-LIFE-X | `iiac_evidence/TOOL-LIFE-X/audit/AUD-TOOLLIFE2/AUDIT_REPORT.md` | CONDITIONAL | no |
| TOOL-LIFE-X | `enterprise_campaign/ECS-S5-42/ds3_audit_20261214/RESULTS.md` @ `2765679a5e4e` (DS-3) | CONDITIONAL (C-4 open; F-03, F-04 out of reach; rerun needed if invoker.py changes) | no |
| DIST-SCALE-X | `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` (roadmap label) | CLOSED - OPERATOR SCOPED ACCEPTANCE, no external audit in repo (G-06) | no (not independent) |
| DIST-SCALE-X | `DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md` @ `1786a7fc7` | READY FOR INDEPENDENT AUDIT; never run | no |

Sources: RM499_ENTRY_MAP.md rows RM499-M14, RM499-M15; WP12_DAG.md PT-Q08, PT-Q09; W6_REQUAL_PREP_CHECKLIST.md (W6R-Q08, W6R-Q09 unticked); AFS_W5_05_DOC_AUDIT_VERDICT.md L22.
Consequence: a new independent verdict is required for each family.

## 2. Pin

| Item | Value |
| --- | --- |
| Audit pin (product tree) | `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` (FCS) |
| Checked from `18f8c0f3993c1473d2ff387123200807d3988619` | `git diff --stat bcb445293 HEAD -- intergrax agents applications` and the same against FCS: both empty, so the product tree at G2 (`bcb445293091656b47c22d6589b23398c0c23666`), FCS and that HEAD are identical |
| Ancestry | DS-3 pin `2765679a5`, G2 and FCS are ancestors of that HEAD (`merge-base --is-ancestor`, exit 0 each) |
| Accepted ENT baseline | `38db01540ecb797108ae6d9a054f23205f96f675` (reference only) |
| Prior TOOL-LIFE-X baseline | `1548640708c850b3fbfca3f2db0e5ecfee4274dd` |

The auditor re-verifies the pin and the empty product diff itself.

## 3. TOOL-LIFE-X RA-1 package

Scope: tool invocation lifecycle (deadline, cancel, retry, unknown outcome, abandoned, recovery) per roadmap section 3.0.5; architecture qualification only, durable recovery default-off.

Inputs:
- Closure record: `qualification/TOOL_LIFE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md`; roadmap L847 and L2272 in `plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`.
- Prior audits: AUD-TOOLLIFE, AUD-TOOLLIFE2 (FINDINGS.json each), DS-3 RESULTS.md and CRITERIA.md (G1-G11 are the reusable criteria set).
- Evidence docs: `qualification/TOOL_LIFE_X_*_EVIDENCE.md` (Batch A-E, L3 R1-R10, R4, TL11).
- AFS-W2-08 PT-V02 record (C-3 regression `test_tool_life_x_c0_no_boundary_submit_failure_terminal.py`): `qualification/AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md` L143.
- OD-EC7: `qualification/TOOL_LIFE_X_R4_OD_EC7_RECORD.md`.
- Test files: 29 `test_tool_life_x_*.py` files (list in appendix A); fixtures under `tests/fixtures/tool_life_x_*`.

Open conditions the audit must settle (from DS-3):
1. C-4 addendum (F-13): the reconciliation record has no disclosure addendum (commit `a5f813a2c`; four tests red from Batch C to the baseline; "63 passed" holds only at `60a3ad53b`); `test_tools_side_effect_safety.py` is not in the standing mandatory L2 inventory. The addendum is an ordinary documentation change; it is not made in this package (decision for the orchestrator: a separate item).
2. F-03: no external review artifact for the 2026-10-26 acceptance. Needs an Operator or auditor decision (waive, accept the new independent audit as the artifact, or keep open).
3. F-04: exit criteria 7/8 narrowed through OD-EC7. Needs an Operator or auditor decision.
4. DS-3 rerun condition: `invoker.py` (`intergrax/runtime/nexus/tools/invoker.py`) changed after the DS-3 pin by `45171b1349` (ECS-S5-42-P39, #2009) and `c0c9d75143` (ECS-S5-39-OPP, #2018). G3, G6, G8, G9 results at `2765679a5` therefore must be re-run at the audit pin.
5. F-12: the "17-module" L3/TL11 set is not enumerated.

Commands (auditor runs; each once, per package, no xdist, unique basetemp):
- `uv run --extra mcp pytest tests/unit/tools/test_tools_side_effect_safety.py` (path: confirm with `find`)
- `uv run --extra mcp pytest <the 12 F8 files named in DS-3 G6>` (DS-3 baseline 67 passed, 74 s)
- `uv run --extra mcp pytest tests/unit/applications/test_mcp_catalog_f3_streamable_http_physical_l3.py` (DS-3: 5 passed)
- `uv run pytest tests/unit/runtime/external_operations/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py` (DS-3: 6 passed; path: confirm)
- G9 drift: `git log --oneline 1548640708..<pin> -- intergrax/runtime/nexus/tools/invoker.py` and diff classification.
Heavy items (Docker PostgreSQL L3, family requalification, the full 29-file set if it exceeds the light budget) need Operator mode; they are not run here.

Executor light check (done in this package): `uv run --extra mcp pytest --collect-only -q` over the 29 files: 292 tests collected, no collection error. Collection only; no test was executed and no PASS is claimed.

Verdict form for the auditor: CLOSED / CONDITIONAL / NOT CLOSED per N3 (spec line 1341: CLOSED with RM@499 independence), with F-03, F-04 and C-4 each dispositioned and the auditor identity stated as distinct from the four roles.

## 4. DIST-SCALE-X independent audit package (scoped ceiling, no 14400 s soak)

Scope: SAC-DIST-SCALE-X-v1 (OD-03); capacity and failure envelopes (`DIST_SCALE_X_CAPACITY_ENVELOPE.md`, `DIST_SCALE_X_FAILURE_ENVELOPE.md`); WL-7 at the 1 h substitute (`DIST_SCALE_X_WL7_ENVELOPE_AMENDMENT_1H_RECORD.md`, run `wl07-soak-c8e86ebef60e` at `9a062322826de8444d430eed1556d7463a2cd2bf`). The 14400 s soak is explicitly out of scope per DP-62 / VBN Q8 (`DIST_SCALE_X_WL7_4H_DEFERRED_NON_BLOCKING_RECORD.md`); NOT PROVEN is stated, not waived.

Inputs:
- Handoff and checklist: `DIST_SCALE_X_L9_INDEPENDENT_AUDIT_HANDOFF.md`, `DIST_SCALE_X_L9_AUDITOR_CHECKLIST.md` (G-06 procedure; original AUDIT_BASELINE_SHA `1786a7fc7`, EXECUTION_SHA P5/P6 `9ac74ca38`).
- Closure: `DIST_SCALE_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md`, `DIST_SCALE_X_PARENT_QUALIFICATION_EVIDENCE.md`, evidence I-N, P5/P6 provenance, P7 readiness.
- Limits kept: C10/C15 (Docker PostgreSQL) per MEP-AF2 v2.1 A.3, DP-42, DP-62, FIND-AF2-17.
- DS-4 (AFS-W2-12) and PT-V02 inputs per the item's Depends line.
- Tests: `tests/qualification/dist_scale_x/` (14 test files, appendix B).

Note for the auditor: the checklist was written against `1786a7fc7`; re-state each row against the audit pin and cite the pin in the verdict. Rows 11 and 16 are PASS (SCOPED) only; the verdict must not extend them to the 14400 s run.

Commands (auditor): documentary and SHA verification per the checklist; plus targeted `uv run pytest tests/qualification/dist_scale_x/<file>` for the light L1/L2 files (`test_dist_scale_x_l1_catalog_integrity.py`, `test_dist_scale_x_l2_evidence_contract_gates.py`, `test_dist_scale_x_worker_dsn_not_in_argv.py`, `test_dist_scale_x_review_defects.py`). The P2-P6 qualification batches and any WL-7 run are physical or heavy: Operator mode only, not run here.

Executor light check: `uv run pytest --collect-only -q tests/qualification/dist_scale_x`: 194 tests collected, no error. Collection only; no PASS claimed.

## 5. Hand-back

BLOCKED: needs-independent-auditor. Required from an independent session: two verdict records (TOOL-LIFE-X RA-1, DIST-SCALE-X) with N3 dispositions; Operator input for F-03/F-04 if the auditor does not decide them; a separate documentation item for the C-4 addendum.

## Appendix A: TOOL-LIFE-X test files (29)

- tests/unit/applications/test_tool_life_x_r4_production_entry_e2e_qualification.py
- tests/unit/runtime/external_operations/test_tool_life_x_l3_r10_commit_authority_loss_decision.py
- tests/unit/runtime/external_operations/test_tool_life_x_l3_r6_tenant_safe_external_operation_foundation.py
- tests/unit/runtime/external_operations/test_tool_life_x_l3_r7_certified_owner_loss_issuer.py
- tests/unit/runtime/external_operations/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py
- tests/unit/runtime/external_operations/test_tool_life_x_l3_r9_authenticated_revocation_supervision.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_b1_authoritative_effect_class.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_b2_http_class_b_physical_qual.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_b2_mcp_class_c_fail_closed.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_class_b_http_provider_oracle_negatives.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_ext_l4_binding_adversarial.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_ext_l4_integrated_http_redrive_physical.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_f6_scenario_24_recovery.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_f8_redrive_dispatch_adversarial.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_f8_remediation.py
- tests/unit/runtime/external_operations/test_tool_life_x_r4_systemic_rca_authoritative_classification.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_batch_b_real_governance_authorization.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_batch_b_retry_idempotency_unknown_outcome.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_batch_c_stalled_abandoned_recovery.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_c0_no_boundary_submit_failure_terminal.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_independent_review_defects.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py
- tests/unit/runtime/nexus/tools/test_tool_life_x_r4_terminal_lifecycle_invoker.py
- tests/unit/tools/providers/test_tool_life_x_batch_d_provider_resource_lifecycle.py
- tests/unit/tools/providers/test_tool_life_x_batch_e_real_infrastructure_adversarial.py
- tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py
- tests/unit/tools/providers/test_tool_life_x_l3_r1_consolidated_qualification.py
- tests/unit/tools/providers/test_tool_life_x_l3_r2_mcp_host_lifecycle_qualification.py

## Appendix B: DIST-SCALE-X test files

- tests/qualification/dist_scale_x/test_dist_scale_x_l1_catalog_integrity.py
- tests/qualification/dist_scale_x/test_dist_scale_x_l2_evidence_contract_gates.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p1_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p2_e01_lkw_trace.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p2_l3_l4_qualification.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p2_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p3_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p4_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p5_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_p6_qualification_batch.py
- tests/qualification/dist_scale_x/test_dist_scale_x_review_defects.py
- tests/qualification/dist_scale_x/test_dist_scale_x_wl07_followup_defects.py
- tests/qualification/dist_scale_x/test_dist_scale_x_worker_dsn_not_in_argv.py
- tests/qualification/dist_scale_x/test_p4_wl5_gate_phase_seq.py

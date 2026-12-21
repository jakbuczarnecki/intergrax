# AFS-W7-17 residual qualification record (draft): EDER-D-0364, EDER-D-0296, EDER-D-0344

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Item: AFS-W7-05 (drafted before the M3^5 pin for AFS-W7-17). Date: 2026-12-21. Code read at `112a1eb9f4ca1ddab5e39f05280770dfce8f073a`.
Rewritten 2026-12-21 at M3 = `026479a835588a281517cf302e390e6770b725bc` (AFS-W7-05); the code facts below were re-read at M3 and the runs cited are M3 runs. The text marked as earlier text keeps the first draft, which was read at `112a1eb9`.

**Status (2026-12-21, after the independent acceptance review at M3; see section 5): EDER-D-0364: the review verdict is ACCEPT as the residual qualification content. EDER-D-0344: ACCEPT with a document correction (applied in sections 0 and 3). EDER-D-0296: REJECTED by the reviewer; an item-specific Operator ruling is outstanding. The register is not edited and no entry is closed by this record; the register disposition of each entry stays as listed below.**

Earlier status line, kept as history: **Status: PROPOSED, not accepted: a fresh independent acceptance is OPEN. The earlier independent review rejected the first draft; this rewrite answers its reasons and has not been accepted.**

This draft does not accept a residual, does not change a register row (`register.jsonl` is not edited), does not close any of the three entries and carries no PASS, closure or independence claim. The register rows carry their current dispositions: D-0296, D-0364, D-0344 and D-0393 are `EXCEPTION_ACCEPTED` (D-0364, D-0344 and D-0393 by the Operator under OD-AF-40; the earlier `TRIAGE_PENDING` state of D-0364 and D-0344 is superseded). D-0393 is not drafted here. Correction 2026-12-21 (OD-AF-44 ruling 2, which swaps the reasons and reopen triggers of D-0364 and D-0393 back): D-0364 is the trusted history-evidence inventory that is not implemented; D-0393 is the stable CREATE identity, which is implemented, with an independent audit of it missing (EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_C.md). The earlier text above named the trusted history-evidence inventory under D-0393; that text is superseded. The Operator's exception does not replace the independent acceptance this record needs: independent acceptance of this record stays OPEN and is not claimed. Whether to accept a residual instead of closing evidence is the independent acceptor's and the Operator's decision, not the author's. Every "implemented" statement below is a code fact read at the SHA above; no test was run for this record, so nothing here is run evidence (final M3 run: OPEN - E).

## 0. Position at M3 (2026-12-21)

Operator decisions that bear on each entry:

| Entry | Operator decision | What it covers | What it does not cover |
|---|---|---|---|
| EDER-D-0364 | OD-AF-40 group 1 (EXCEPTION_ACCEPTED); reason and reopen trigger as corrected by OD-AF-44 ruling 2 | A recorded limitation: the trusted history-evidence inventory is not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record). Reopen if a trusted history-evidence claim is made | It does not replace the independent acceptance of this record, and it does not extend to a claim of anti-rollback protection for legacy PIS-only identities |
| EDER-D-0296 | None. OD-AF-40 does not list D-0296 | The register row carries `EXCEPTION_ACCEPTED`, but no OD-AF-40 ruling covers it; this record states no Operator acceptance for it | The residual route for D-0296 needs its own independent acceptance and, if the Operator is to accept it, an Operator decision that is not in the repository at M3 |
| EDER-D-0344 | OD-AF-40 group 1, among the live-environment-only rows (X-1 / PROD-Q); OD-AF-27 | A live-only limitation: OD-D03-A-02..10 are not ratified. Exact status: 03, 04 and 05 are accepted policy, 08 is an accepted architectural direction, none is infrastructure proof and none is ratified; 06 and 07 are open; 02 is a preferred choice only; 09 and 10 have no disposition. Ratification stays with PROD-Q | The non-author confirmation was performed by the independent acceptance review (section 5); it does not ratify any item |

Positions of this record (propositions for the acceptor, not decisions):

1. D-0364: the code at M3 shows the continuity contract, composition and adapters but no use of them by the CREATE dispatch gate (section 1). The residual route fits the facts: legacy-history CREATE admission is not enforced by trusted history evidence. The first alternative of the closure condition is not shown by the code.
2. D-0296: the facts support a scoped residual (single node, single writer, one process; stream-close-only termination for Bedrock and Ollama; no exactly-once claim). No Operator decision covers it; this is open.
3. D-0344: a live-only residual under OD-AF-40 and OD-AF-27. The non-author confirmation of the OD-01 class row, the parent row and the register status of 03/04/05/08 was not performed by the author of this record or by the earlier reviewer. It was performed afterwards by the independent acceptance review and passed (section 5).

M3 runs that bear on the entries (local JUnit, explicit paths, 0 failures, 0 errors):

- `prod_q_0`: 233 passed (strict HTTP host path); `prod_q_1`: 261 passed, 2 skipped, including `test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied` (D-0296 re-entry). JUnit sha256: `prod_q_0` `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e`, `prod_q_1` `1986b5b4a7df1f8d45412e32255928d660778669d0505798c10d93975da42052`.
- Full gate run 50854742120 (success, taken from the order): selects the gate-marked tests `test_impl01_*` (5 nodes, `tests/unit/applications/governed_contractor/test_prod_q_r1_r7_q_impl_01_stable_create_invocation_identity.py`) and `test_q2_*` (7 nodes, `..._dual_sqlite_restart_qualification_q2.py`) that bear on D-0393. Update 2026-12-21: these 12 nodes also ran locally in a clean checkout at M3 (`hv_gca`, 12 passed, 0 failed, JUnit sha256 `2eaddd50a1a4cb0e3a56ac55e56adaef663dfabd310bc872148c4353d795c932`): `test_impl01_orchestrator_create_mints_stable_invocation_id`, `test_impl01_same_create_retry_no_second_provider_dispatch`, `test_impl01_sqlite_pis_restart_same_create_no_second_dispatch`, `test_impl01_different_execution_id_admits_second_create`, `test_impl01_legacy_random_invocation_id_preserved_when_ger_survives`, and the seven `test_q2_*` nodes.

Residual-specific test: `tests/unit/architecture/test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` (l.194), with `::test_nt_prd_08_2_bound_creates_and_other_operations_pass` (l.218) and `::test_nt_prd_08_2_unreadable_history_fails_without_creating_it` (l.236), drives `scripts/qualification/pis_create_provenance_inventory.py` and shows that legacy PIS-only CREATE identifiers are listed by an offline inventory and that the inventory exits 1. This is detection after the fact, not admission-time enforcement, so it supports the stated boundary and does not close D-0364. The module is gate-marked, so the full gate run selects it. Update 2026-12-21: it also ran locally in a clean checkout at M3 (`hv_ntprd08`, 9 passed, 0 failed, JUnit sha256 `b0af8c0cdbef19601b0eab9be7dcb08ef3992965424bb3083352d6650a751b91`), including the three `test_nt_prd_08_2_*` nodes named above. A pass shows the inventory detects legacy identifiers; it does not change the boundary.

For D-0296 and D-0344 no test is specific to the residual: for D-0296 the re-entry node above covers one same-invocation re-entry only; for D-0344 the entry is a ratification state, not code, and no test exists for it.

Acceptance: see section 5 for the independent review of 2026-12-21. Nothing here is closed or marked PASS.

## 1. EDER-D-0364: implementation blocked on trusted history-evidence inventory

Closure condition (`register.jsonl`, `closure_condition`): "Closes when the AFS-W7-17 evidence either shows the trusted history-evidence inventory extended beyond PIS-only with the CREATE gate using it (tracked record audited independently), or carries an ACCEPTED-RESIDUAL disposition for legacy-history CREATE admission backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it."

Implemented (code facts, re-read at M3; the line numbers are unchanged from `112a1eb9`):
- A history-continuity contract exists: `intergrax/contracts/governance/history_continuity.py` (activation policy `HistoryContinuityActivation` l.234, admission check `history_continuity_activation_is_admitted` l.291, `ContinuityHead` l.376, `WitnessSeal` l.395, `ContinuityResult` l.425).
- A composition function exists: `intergrax/applications/_shared/history_continuity_composition.py:44` `compose_history_continuity_authority`; its docstring states it "does not open a cloud session and does not call the CREATE dispatch gate" and returns a deny-only authority when identity binding, credential or offline transport is missing.
- Local and offline continuity adapters exist: `intergrax/runtime/governance/local_history_continuity.py`, `offline_history_continuity.py`; provider adapters `intergrax/runtime/governance/continuity_providers/spanner_sdk.py`, `azure_sdk.py`, `primary_register.py`, `witness_log.py`.
- The CREATE dispatch gate is `GovernedProviderInvocationDispatchGate` (`applications/governed_contractor_application/host/provider_invocation_lifecycle.py:146`); an equivalent intent already recorded denies dispatch (`:164`, error text `provider_invocation_intent_already_recorded_dispatch_not_admitted`; surfaced at `host/orchestrator.py:957`).

What remains:
- No reference to the continuity contract or authority was found in `applications/governed_contractor_application/host/` (search for `history_continuity` and `HistoryContinuity` returns nothing there), and the dispatch gate reads only the `ProviderInvocationStore`. So the first alternative (inventory extended beyond PIS-only with the CREATE gate using it) is not shown by the code read.
- Legacy-history CREATE admission (a PIS-only random ID with unproven provenance, the in-scope blocker named in the 2026-10-18 ratification cited in the checklist rows FRZ-SEC-01 and FRZ-REL-03) has no recorded evidence-based admission path in the files above.

Boundary of a residual, if one is proposed: the repository can claim only that legacy-history CREATE admission is not enforced by trusted history evidence; it may not claim anti-rollback protection for legacy PIS-only identities. Live cloud continuity (Spanner, Azure witness) is a live part under X-1 (PROD-Q) and is outside this residual. Acceptance needs a non-author reviewer and a residual-specific test or an explicit statement that none exists.

## 2. EDER-D-0296: P09-B tracked freeze debt (HTTP duplicate-POST cardinality, exactly-once, etc.)

Closure condition: "Closed when AFS-W7-17 records either the closing evidence or an ACCEPTED-RESIDUAL backed by a residual qualification record." The roadmap text (as cited in the register, `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md@ef4d216c:2240`) names five parts: HTTP duplicate-POST cardinality, global exactly-once, physical provider termination, timeout/shutdown/recovery end to end, and F02 recovery beyond proven depth.

Implemented (per part):
- HTTP duplicate-POST / re-entry: `tests/qualification/prod_q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py::test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied` (`AFS_PRD05_HOOK_DURABILITY_S2B_RECORD.md` section 3: real strict ASGI harness, second dispatch denied with `dispatch_not_admitted`, one provider create call). The gate is `provider_invocation_lifecycle.py:146-164`. This covers one same-invocation re-entry in one process; it is not a duplicate-POST cardinality measure across requests.
- Timeout, shutdown and recovery: hook durability after store reopen (`test_hook_runtime_guard_error_timeout_durable.py`) and S2b same-process strict reopen refusal (`test_afs_prd05_s2b_same_process_strict_reopen_after_close.py`), both in the S2b record. These are two scoped paths, not an end-to-end timeout/shutdown/recovery suite.
- Physical provider termination: per-provider cancellation inventory `ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_D_PROVIDER_CANCELLATION_INVENTORY.md`; Bedrock and Ollama have no native cancel (`supports_native_cancel=False`), so termination there is stream close only.
- Global exactly-once: OD-AF-28 R9 limits the claim to in-repo single-node, single-writer; multi-instance behaviour is part B under X-1.

What remains: the global exactly-once claim beyond single node and single writer; end-to-end timeout, shutdown and recovery across processes; physical termination for providers without native cancel; F02 recovery beyond the depth the existing tests prove (the depth is not enumerated by a record located for this draft).

Boundary of a residual, if one is proposed: single node, single writer, one process for the re-entry test; stream-close-only termination for Bedrock and Ollama; multi-instance and live-provider behaviour excluded (X-1, PROD-Q). The residual must not be worded as exactly-once.

## 3. EDER-D-0344: OD-D03-A-02..10 not fully ratified

Closure condition: "Closes when the AFS-W7-17 evidence records OD-D03-A-02, 06 and 07 either ratified by the Operator or as an ACCEPTED-RESIDUAL live-only disposition backed by a residual qualification record produced in AFS-W7-17, and a non-author reviewer confirms that the OD-01 class row and the parent row agree and that the status of 03/04/05/08 in the register matches the direction record."

Implemented (code facts): the continuity contract and adapters listed in section 1, including the Spanner and Azure provider adapters (`continuity_providers/spanner_sdk.py`, `azure_sdk.py`) behind the activation policy (`history_continuity.py:193-291`). The ratification state of the decision items is not code; the checklist row FRZ-SEC-01 records OD-D03-A-01 (mechanism class ELCR-IIRW) as ratified on 2026-10-18 and OD-D03-A-02 as a preferred service choice only, with OD-D03-A-03..08 not ratified (exact status: 03, 04 and 05 accepted policy, 08 accepted architectural direction, none infrastructure proof and none ratified; 06 and 07 open; 02 a preferred choice only; 09 and 10 no disposition).

What remains: an Operator ratification of OD-D03-A-02, 06 and 07, or a live-only residual disposition; the non-author reviewer confirmation that the OD-01 class row and the parent row agree and that the register status of 03/04/05/08 matches the direction record. Neither was located or performed for this draft. This draft does not assert that any of those OD items is ratified.

Boundary of a residual, if one is proposed: live-only (cloud account, IAM independence, retention, cost, SLO, adapter and disaster-recovery evidence); the repository claims only the offline and local mechanism and the activation policy gate. A live-only residual is part B under X-1 (OD-AF-27) and is not a closing of the decision.

## 4. What an acceptor needs to decide

1. For each entry, whether the closing evidence route or a residual route is taken. Earlier text: "this draft proposes no choice". Superseded 2026-12-21: section 0 states the positions; the acceptor still decides.
2. Whether the boundary text above is sufficient for each residual.
3. Whether the open Operator items (OD-D03-A-02, 06, 07) are put to the Operator.

Until an independent acceptance record exists (acceptance: OPEN), EDER-D-0364, EDER-D-0296 and EDER-D-0344 are unchanged.

## 5. Independent acceptance review at M3 (2026-12-21)

The review is published as [`W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md`](AFS_W7_05_M3_REAUDIT_evidence/W7_17_RESIDUAL_ACCEPTANCE_REVIEW_M3.md) (digest in [`AFS_W7_05_M3_REAUDIT_RECORD.md`](AFS_W7_05_M3_REAUDIT_RECORD.md) section 5). The reviewer wrote none of the documents, changed no tracked file, and ran nine test nodes (4 + 5, 0 failed, 0 skipped). Its limits are in its section 6 (the text of the earlier rejection was not available to it; the cited M3 runs were not re-checked).

| Entry | Reviewer verdict | Core reason |
|---|---|---|
| EDER-D-0364 | ACCEPT as the residual qualification content | code facts and test verified; the boundary does not overclaim; OD-AF-40 group 1 as corrected by OD-AF-44 ruling 2 covers it. The register change to the accepted-residual disposition is a separate applying step and is not made here |
| EDER-D-0296 | REJECT | the only acceptance behind its `EXCEPTION_ACCEPTED` is a delegated, non-row-specific ruling whose recorded scope text concerns another subject; the cited test belongs to EDER-D-0380 and states that duplicate-POST is out of scope; the exactly-once limit cites an OD scoped to other rows; the F02 depth and end-to-end timeout, shutdown and recovery have no evidence and no defined limit |
| EDER-D-0344 | ACCEPT with a document correction | OD-AF-40 group 1 covers it; the non-author confirmation passes; the two statements about OD-D03-A-03..08 and the confirmation are corrected in sections 0 and 3 |

EDER-D-0296: an item-specific Operator ruling is outstanding. The question the reviewer proposes: whether the Operator accepts EDER-D-0296 (HTTP duplicate-POST cardinality, no global exactly-once, stream-close-only provider termination for Bedrock and Ollama, single node, single writer) as an accepted residual for the freeze, or schedules proofs. This record does not decide it, does not edit the register, and does not treat the 2026-12-17/18 delegation as a row-specific acceptance. The reviewer's document corrections for EDER-D-0296 (state the true source of the exception and its scope-text mismatch, re-home the IG-F01 test as EDER-D-0380 adjacent evidence, cite OD-AF-28 R9 only as an analogy, enumerate or declare unbounded the F02 depth, state per part evidenced or not evidenced, name the Bedrock capability-flag inconsistency) are not applied in this package; section 2 above stands as written and is superseded by the verdict above where they differ.

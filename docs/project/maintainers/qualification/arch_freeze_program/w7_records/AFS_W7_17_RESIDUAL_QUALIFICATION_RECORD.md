# AFS-W7-17 residual qualification record (draft): EDER-D-0364, EDER-D-0296, EDER-D-0344

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Item: AFS-W7-05 (drafted before the M3^5 pin for AFS-W7-17). Date: 2026-12-21. Code read at `112a1eb9f4ca1ddab5e39f05280770dfce8f073a`.

**Status: PROPOSED, not accepted: needs independent acceptance.**

This draft does not accept a residual, does not change a register row (`register.jsonl` is not edited), does not close any of the three entries and carries no PASS, closure or independence claim. The register rows carry their current dispositions: D-0296, D-0364, D-0344 and D-0393 are `EXCEPTION_ACCEPTED` (D-0364, D-0344 and D-0393 by the Operator under OD-AF-40; the earlier `TRIAGE_PENDING` state of D-0364 and D-0344 is superseded). D-0393 (trusted history-evidence inventory, LOW) is not drafted here; its independent audit is recorded as missing (EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_C.md). The Operator's exception does not replace the independent acceptance this record needs: independent acceptance of this record stays OPEN and is not claimed. Whether to accept a residual instead of closing evidence is the independent acceptor's and the Operator's decision, not the author's. Every "implemented" statement below is a code fact read at the SHA above; no test was run for this record, so nothing here is run evidence (final M3 run: OPEN - E).

## 1. EDER-D-0364: implementation blocked on trusted history-evidence inventory

Closure condition (`register.jsonl`, `closure_condition`): "Closes when the AFS-W7-17 evidence either shows the trusted history-evidence inventory extended beyond PIS-only with the CREATE gate using it (tracked record audited independently), or carries an ACCEPTED-RESIDUAL disposition for legacy-history CREATE admission backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it."

Implemented (code facts):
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

Implemented (code facts): the continuity contract and adapters listed in section 1, including the Spanner and Azure provider adapters (`continuity_providers/spanner_sdk.py`, `azure_sdk.py`) behind the activation policy (`history_continuity.py:193-291`). The ratification state of the decision items is not code; the checklist row FRZ-SEC-01 records OD-D03-A-01 (mechanism class ELCR-IIRW) as ratified on 2026-10-18 and OD-D03-A-02 as a preferred service choice only, with OD-D03-A-03..08 not ratified.

What remains: an Operator ratification of OD-D03-A-02, 06 and 07, or a live-only residual disposition; the non-author reviewer confirmation that the OD-01 class row and the parent row agree and that the register status of 03/04/05/08 matches the direction record. Neither was located or performed for this draft. This draft does not assert that any of those OD items is ratified.

Boundary of a residual, if one is proposed: live-only (cloud account, IAM independence, retention, cost, SLO, adapter and disaster-recovery evidence); the repository claims only the offline and local mechanism and the activation policy gate. A live-only residual is part B under X-1 (OD-AF-27) and is not a closing of the decision.

## 4. What an acceptor needs to decide

1. For each entry, whether the closing evidence route or a residual route is taken; this draft proposes no choice.
2. Whether the boundary text above is sufficient for each residual.
3. Whether the open Operator items (OD-D03-A-02, 06, 07) are put to the Operator.

Until an independent acceptance record exists, EDER-D-0364, EDER-D-0296 and EDER-D-0344 are unchanged.

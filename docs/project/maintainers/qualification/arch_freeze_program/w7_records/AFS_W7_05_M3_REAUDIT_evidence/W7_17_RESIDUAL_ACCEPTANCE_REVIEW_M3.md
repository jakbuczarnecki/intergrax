# AFS-W7-17 residual qualification record: independent acceptance review

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md (AFS-W7-17, family REL; AFS-W2-03 residual rule; N7).
Subject: docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_17_RESIDUAL_QUALIFICATION_RECORD.md (EDER-D-0364, EDER-D-0296, EDER-D-0344).
Reviewer: independent acceptor; wrote none of the documents; changed no tracked file.
M3 = 026479a835588a281517cf302e390e6770b725bc. Review branch `afs-w7-17-acceptance` = `afs-w7-05-m3-harness-vbn` at 5ca8693a97872b44090f85b912ec28bdfb96455c; M3 is an ancestor.
Code check: `git diff --stat 026479a8 HEAD -- intergrax applications agents tests scripts pyproject.toml uv.lock` is empty (product code, tests and lock equal M3). The 56 changed files in the full diff are documents and coordination files only.

## Verdicts

| Entry | Verdict | Core reason |
|---|---|---|
| EDER-D-0364 | ACCEPT (as the residual qualification content) | Code facts and test verified; boundary is stated and does not overclaim; Operator exception OD-AF-40 group 1 as corrected by OD-AF-44 ruling 2 covers it |
| EDER-D-0296 | REJECT | The only acceptance behind its EXCEPTION_ACCEPTED is a non-row-specific delegation whose recorded scope text is about another subject; the record misses this; the cited test does not prove the claimed part; boundary parts are unevidenced or mis-cited |
| EDER-D-0344 | ACCEPT with a document correction | OD-AF-40 group 1 (live-only) covers it; the non-author confirmation performed here passes; two statements in the record need a precise wording fix |

## 1. Requirements (what makes a row a residual)

- AFS-W2-03 (spec l.216-222, N7 l.1345): each row is FIXED, ACCEPTED-RESIDUAL with qualification, or N/A with evidence; "residual qualification accepted". The register rows bind closure to AFS-W7-17.
- EDER-D-0364 `closure_condition`: either the inventory extended beyond PIS-only with the CREATE gate using it (independently audited), or an ACCEPTED-RESIDUAL for legacy-history CREATE admission "backed by a residual qualification record produced in AFS-W7-17 and accepted independently. A scoped exception without that record does not close it."
- EDER-D-0296: "Closed when AFS-W7-17 records either the closing evidence or an ACCEPTED-RESIDUAL backed by a residual qualification record."
- EDER-D-0344: records OD-D03-A-02, 06, 07 either ratified or as an ACCEPTED-RESIDUAL live-only disposition backed by a residual qualification record, "and a non-author reviewer confirms that the OD-01 class row and the parent row agree and that the status of 03/04/05/08 in the register matches the direction record."
- All three rows are EXCEPTION_ACCEPTED in `register.jsonl`; each row states "Not a closure"; the exception does not replace the independent acceptance this record needs.
- Operator-decision facts: 4c51ddc41d (OD-AF-40 application) and 3e1a49f3fe (W2-03 final delegated rulings) are both ancestors of HEAD.

## 2. EDER-D-0364 (trusted history-evidence inventory not implemented)

Evidence opened:
- Register row: `exception_scope_ref` and `accepting_authority` = OD-AF-40 option A, group 1 (OD-AF-40 l.21 lists EDER-D-0364 among the 16 rows; the row table l.40 carries the OD-AF-44 erratum). OD-AF-44 l.26-27 states the corrected reason ("trusted history-evidence inventory is not implemented; Operator Q2 decided it scoped, no code before G2 (P26 record). Reopen if a trusted history-evidence claim is made"). The register row text equals the corrected text. Coverage: yes. Limit: it does not cover an anti-rollback claim for legacy PIS-only identities; the record says the same.
- Code at M3 (line citations in the record match):
  - `intergrax/contracts/governance/history_continuity.py`: `HistoryContinuityActivationPolicy` l.193, `HistoryContinuityActivation` l.234, `history_continuity_activation_is_admitted` l.291, `ContinuityHead` l.376, `WitnessSeal` l.395, `ContinuityResult` l.425.
  - `intergrax/applications/_shared/history_continuity_composition.py:44` `compose_history_continuity_authority`; docstring: "does not call the CREATE dispatch gate".
  - Non-test callers of `compose_history_continuity_authority`: none (only the definition and a message string in `intergrax/runtime/governance/local_history_continuity.py:7,348`).
  - A search for `history_continuity` and `HistoryContinuity` under `applications/governed_contractor_application/host/` returns nothing. The CREATE gate `GovernedProviderInvocationDispatchGate` (`provider_invocation_lifecycle.py:146`) denies on `EQUIVALENT_NOOP` (`:164`, error `provider_invocation_intent_already_recorded_dispatch_not_admitted`), surfaced at `host/orchestrator.py:955-959`. It reads only the provider-invocation store. The first closure alternative is therefore not met; the record says so.
- Tests: opened `tests/unit/architecture/test_rw_gates_production_only_bypass.py` l.194-245. `test_nt_prd_08_2_pis_only_create_fails_provenance_inventory` seeds PIS-only CREATE intents, runs `scripts.qualification.pis_create_provenance_inventory.main`, asserts exit 1 and the exact listed identifiers (`gca-pinv:orphan`, `inv-legacy-no-outcome`, `inv-legacy-unknown`). `..._bound_creates_and_other_operations_pass` asserts exit 0 and empty output when CREATEs are bound by GCA. `..._unreadable_history_fails_without_creating_it` (2 parametrized nodes) asserts exit 2 and that the missing database is not created. They prove offline after-the-fact detection of legacy identifiers, which is what the record claims, and no admission-time enforcement; the record states this limit.

Commands and results:
- `uv sync --locked` (ok).
- `uv run --no-sync python -m pytest tests/unit/architecture/test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_pis_only_create_fails_provenance_inventory tests/unit/architecture/test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_bound_creates_and_other_operations_pass tests/unit/architecture/test_rw_gates_production_only_bypass.py::test_nt_prd_08_2_unreadable_history_fails_without_creating_it -q -rs -p no:randomly -o cache_dir=<pytest cache dir>` -> 4 passed in 25.99 s, 0 skipped.

Verdict: ACCEPT. The residual wording ("legacy-history CREATE admission is not enforced by trusted history evidence; no anti-rollback claim for legacy PIS-only identities; live cloud continuity is X-1 / PROD-Q") is supported by code and test, and the Operator exception covers the same scope with the right reopen trigger.
Smallest correction (document only, at acceptance time): replace the header "Status: PROPOSED, not accepted" with the acceptance record reference and SHA binding. The register change from EXCEPTION_ACCEPTED to the ACCEPTED-RESIDUAL disposition is a separate applying step (a register edit, not made here). Optional: name the P26 record file; the record cites it only through the register.

## 3. EDER-D-0296 (P09-B: HTTP duplicate-POST cardinality, exactly-once, termination, timeout/shutdown/recovery, F02 depth)

Where its EXCEPTION_ACCEPTED really comes from (the record says "None" and stops at OD-AF-40; that is true for OD-AF-40 but incomplete):
- Register row: `accepting_authority` = "Operator by delegation (chat lines of 2026-12-17 and 2026-12-18 ...); effective only on the Operator's merge of the PR that adds that record"; `acceptance_record` = `enterprise_debt_register/OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md#eder-d-0296@3e1a49f3fe` (table row l.280); `closed_by` = the AFS-W2-03 final application session; triage source `eder_triage/w2_03_final/b1.jsonl` l.33 (outcome RESIDUAL).
- That record's "Delegation" section states: "neither line names an EDER row. They delegate the choice of the recommended option; they are not a row-specific acceptance. No row below was put to the Operator as an item-specific question." It becomes the Operator's decision only by the merge of its PR.
- Content mismatch: the residual text, `exception_scope_ref` and `residual_risk` of D-0296 are "IMPL-01, R7-Q and trust-anchor/history-continuity gates are open; G2 has no non-test caller of compose_history_continuity_authority". The same string is applied to D-0289 and D-0297 (l.280 and neighbours). None of the five D-0296 parts (duplicate-POST, exactly-once, physical termination, timeout/shutdown/recovery, F02 depth) is named. The existing exception therefore covers a different subject than the row title.
- Other rulings searched: OD-AF-27 (X-1 extension) names FRZ-REG/SEC/REL/PRD rows, not EDER rows. OD-AF-28 R9 is scoped to REL-03, SEC-01, SEC-09 / Decision-03 (see below). OD-AF-40, 41, 44, 45, 46: no mention of D-0296 (a search for `0296` over `operator_decisions/` hits none of them for this row). `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` AF-PKG2-EDER (2026-12-13) makes the Operator the owner of D-0296 (with D-0325, D-0327, D-0380) but states "No EDER register row is edited here"; `OPERATOR_DELEGATED_RULINGS_2026-12-15.md` l.46 offers options (explicit exclusion recommended, or schedule proofs) and is also delegated. `AFS_PRD05_HOOK_DURABILITY_S2B_RECORD.md` l.30 says "Duplicate-POST idempotency (EDER-D-0296) is not covered and not added (Operator decision)", but no Operator decision record naming this was found (search for "duplicate-POST" in `operator_decisions/` and the decision register: none).
- Conclusion: no item-specific Operator acceptance of a D-0296 residual with its true scope exists in the repository.

Code and test facts:
- Gate `provider_invocation_lifecycle.py:146-164`: confirmed.
- Provider termination: `intergrax/llm_adapters/providers/registrations/external_operation_seams.py` sets `supports_native_cancel=False` for Ollama and Bedrock (l.17-27), as the record says. But Bedrock also has `supports_remote_termination=True` (l.26) while `aws_bedrock/cancellation.py` says "stream abort only" and `terminate` returns `transport_closed` (l.25-28), and the inventory document (`ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_D_PROVIDER_CANCELLATION_INVENTORY.md` l.14-15) says stream abort only. The record's "stream close only" is right for behavior, but the capability flag claims more; the record should name the inconsistency or not rely on the flag.
- Test opened: `tests/qualification/prod_q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py`. Its own docstring: "No live provider, no duplicate-POST idempotency (not in scope)." The body patches the inner delegate to call `adapter.create_and_map` twice with the same invocation inside one POST, and asserts the second `used is False` with `dispatch_not_admitted` and `create_calls == 1`. The S2b record (l.25-30) attributes this node to EDER-D-0380 (IG-F01), not D-0296. It proves that the CREATE gate denies a same-invocation re-entry in one process. It does not measure duplicate-POST cardinality across requests and does not exercise product re-entry (the S2b record says no product surface re-enters), so it supports no D-0296 part except as a narrow adjacent fact. The record lists it under "Implemented" for D-0296; the caveat is present but the placement overstates.
- `test_afs_prd05_s2b_same_process_strict_reopen_after_close.py` (one node: same-process strict reopen right after close is refused; its docstring says no restart and no sanctioned recovery is simulated) and `test_hook_runtime_guard_error_timeout_durable.py::test_hook_error_and_timeout_durable_after_store_reopen` (hook error/timeout rows persist across store reopen) are narrow, hook-level and session-level. The record calls them "two scoped paths"; that is accurate, and they are not end-to-end timeout/shutdown/recovery proofs.
- OD-AF-28 R9 (l.61-63) rules an "in-repo single-node, single-writer claim" for REL-03, SEC-01, SEC-09 / Decision-03 / D03-A (the history-continuity architecture part). The record uses it as the limit for D-0296's global exactly-once claim. The text mentions neither exactly-once nor D-0296. That use is an extension by analogy, not a ruling.
- F02 depth: the record admits the depth "is not enumerated by a record located"; the part-5 boundary is therefore undefined.

Commands and results:
- `uv run --no-sync python -m pytest tests/qualification/prod_q/test_afs_prd05_ig_f01_http_reentry_dispatch_denied.py::test_ig_f01_http_request_reentry_same_invocation_second_dispatch_denied tests/qualification/prod_q/test_afs_prd05_s2b_same_process_strict_reopen_after_close.py tests/unit/runtime/middleware/test_hook_runtime_guard_error_timeout_durable.py -q -rs -p no:randomly -o cache_dir=<pytest cache dir>` -> 5 passed, 1 warning (Starlette httpx deprecation), 98.54 s, 0 skipped. The tests pass; they do not cover the claim.

Verdict: REJECT.
Reasons: (a) the record says "no Operator decision" correctly for OD-AF-40 but omits that the register's EXCEPTION_ACCEPTED rests on the delegated, non-row-specific W2-03 final ruling with mismatched scope text; (b) the cited test belongs to D-0380 and states that duplicate-POST is out of scope; (c) the exactly-once limit cites an OD scoped to other rows; (d) F02 depth and end-to-end timeout/shutdown/recovery have no evidence and no defined limit; (e) the record does not give a complete five-part residual statement that a reader could accept.

Smallest corrections, separated:
- Document edit (fixes the record): state the true source of the exception and its mismatch; re-home the IG-F01 test as D-0380 adjacent evidence; cite OD-AF-28 R9 only as analogy or drop it; enumerate the F02 depth from the existing tests or declare it unbounded; state per part "evidenced / not evidenced"; name the Bedrock flag inconsistency; reword the residual as: no duplicate-POST cardinality proof, no exactly-once claim, scope = single node, single writer, one process, stream-close-only termination for Bedrock and Ollama.
- Operator decision needed: an item-specific ruling on D-0296 (accept the five-part residual as worded, or schedule proofs), and replacement of the mismatched `exception_scope_ref` / `residual_risk` text in the register. The 2026-12-17/18 delegation is stated by its own record not to be row-specific; this review does not treat it as an Operator acceptance of the real D-0296 scope.
- Code would be needed only if the Operator refuses the residual: duplicate-POST idempotency, cross-process recovery proofs, native or remote termination for Ollama and Bedrock. Not needed for acceptance under a residual.

## 4. EDER-D-0344 (OD-D03-A-02..10 not fully ratified; live-only)

Operator coverage: OD-AF-40 l.21 lists EDER-D-0344 among the five live-environment-only X-1 / PROD-Q rows; row l.46 reads "OD-D03-A-02..10 not ratified; D03-A/B/C blocked; live-only (PROD-Q, OD-AF-27) | ratification stays with PROD-Q". Register fields match (`accepting_authority`, `acceptance_record`, `reopen`). The ruling does not ratify 02/06/07 and does not itself supply the residual qualification record, which this record provides. Covered.

Non-author confirmation (performed here; quotes from files at HEAD):
1. OD-01 class row (`docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` l.2238, "PROD-Q-R1-R7-Q-D03-A-OD-01-ELCR-IIRW-CLASS"): "RATIFIED CLASS ONLY - NO BACKEND/IMPLEMENTATION ... OD-D03-A-02..10 not fully ratified by this class decision. Successor: conditional preferred-service direction; D03-B and D03-C remain independently BLOCKED."
2. Parent row (l.2237, "...D03-A-CONDITIONAL-INFRASTRUCTURE-DIRECTION"): "CONDITIONAL DIRECTION ACCEPTED - FULL RATIFICATION BLOCKED ... OD-D03-A-02 is a preferred service choice, not full ratification ... 03, 04, and 05 are accepted policy, 08 is an accepted architectural direction, and none is infrastructure proof ... production retention duration, budget, capacity, achieved SLO ... remain unresolved. OD-D03-A-01 unchanged. D03-B and D03-C remain independent BLOCKED stages." The readiness row (l.2235) adds: 06 "leaves production duration unresolved", 07 "leaves prices, capacity, and achieved SLO unresolved". Result: the class row and the parent row agree (the parent refines and does not amend 01; the same blocked state; no conflict).
3. Register status of 03/04/05/08: the register has no separate row per item. The EDER rows naming the items are D-0331 (02), D-0337 and D-0353 (06/07), D-0369 (02..08): all SUPERSEDED, survivor D-0344 or D-0341. D-0339 (parent D03-A), D-0340 (D03-B/C), D-0341 (06/07) and D-0344 are EXCEPTION_ACCEPTED. D-0344's `current_head_evidence` carries "roadmap@ef4d216c:2228 '03/04/05 accepted policy, 08 direction, 06/07 open'", which equals the parent and readiness rows above. Result: the register status of 03/04/05/08 as carried matches the direction record; the match is carried by evidence text, not by item rows.
4. Inconsistency found: the direction decision file `PROD_Q_R1_R7_Q_D03_A_CONDITIONAL_INFRASTRUCTURE_DIRECTION_OPERATOR_DECISION.md` l.46 says "OD-D03-A-03 through OD-D03-A-08 are not ratified", and the checklist FRZ-SEC-01 cell repeats it; the later readiness gate classifies 03/04/05 as accepted policy and 08 as accepted direction. The record repeats "03..08 not ratified" without the readiness refinement. Both hold only if "accepted policy" is read as not "ratified"; the record must say so. Also OD-D03-A-09 and 10 "receive no disposition" (same file l.46); the register title says 02..10; the record does not mention 09/10.

Code facts: the record's references (adapters under `intergrax/runtime/governance/continuity_providers/`: `spanner_sdk.py`, `azure_sdk.py`, `primary_register.py`, `witness_log.py`; `local_history_continuity.py`, `offline_history_continuity.py`; activation policy `history_continuity.py:193-291`) exist at M3. No test targets the ratification state; the record says so.

Verdict: ACCEPT, with a document correction.
Smallest correction (document only): in section 3 replace "OD-D03-A-03..08 not ratified" by the exact status ("03/04/05 accepted policy, 08 accepted architectural direction, none infrastructure proof and none ratified; 06 and 07 open; 02 a preferred choice only; 09 and 10 no disposition"), and replace "was not performed" in sections 0 and 3 by the result of this confirmation once the accepting step records it.
Operator decision: none for acceptance as live-only (already given by OD-AF-40). Ratification of 02, 06, 07 stays an Operator / PROD-Q item.

## 5. Were the earlier rejection reasons answered?

The text of the earlier rejection was not provided to me and I found no review file for it in the repository, so I could not check item by item. From the record itself: it states it answers the reasons and lists these changes: M3 re-read of code facts (verified true above), M3 runs of the residual-specific nodes (I re-ran them: pass), correction of the D-0364/D-0393 swap (consistent with OD-AF-44), a statement that no OD-AF-40 ruling covers D-0296, and an open non-author check for D-0344 (performed here). Not answered: the D-0296 evidence and acceptance basis (section 3), and the exact status wording for D-0344. I cannot certify that every earlier reason is answered.

## 6. What I did not check

- The text and individual reasons of the earlier rejection.
- The M3 runs the record cites (`prod_q_0`, `prod_q_1`, run 50854742120, `hv_gca`, `hv_ntprd08` and their JUnit hashes) and EDER-D-0393's IMPL-01/Q2 tests; D-0393 is out of scope.
- The roadmap line numbers in the register's `current_head_evidence` (they point at `ef4d216c`; the lines have moved in the working copy; content matched by text).
- The P26 record cited for Operator Q2 (not located by name).
- Whether the Operator accepted the PRs that carry OD-AF-40 and the W2-03 final rulings, beyond their commits being ancestors of HEAD.
- Live cloud, multi-instance, F02 recovery depth and provider behavior (no live runs).
- Full-gate or broad suites; only nine test nodes were run (4 + 5, 0 failed, 0 skipped).

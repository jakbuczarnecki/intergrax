# EDER final application evidence (AFS-W2-03)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-03).

This note records the application of the final disposition buckets (`docs/project/maintainers/qualification/arch_freeze_program/eder_triage/w2_03_final/`: B1..B6, 572 rows) to `register.jsonl` and `partial_inventory.jsonl`, under `OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md`. Base: development at `3e1a49f3fe56c0a48ad836ee10ca61341123e85a`. G2: `bcb445293091656b47c22d6589b23398c0c23666`. The rulings take effect only on the Operator's merge of this PR. Nothing here is an independent verdict; the PR's independent review-run is the reviewer of record for rows marked `independent_review_required`.

## Counters (`python -m scripts.qualification.eder_freeze_counters`)

| Counter | Before | After |
|---|---|---|
| UNDISPOSED | 572 | 32 (see below) |
| DEFERRED | 0 | 0 |
| ACCEPTED-RESIDUAL | 244 | 598 |
| FIXED | 82 | 249 |
| N/A-EVIDENCED | 175 | 194 |
| N/A-UNEVIDENCED | 0 | 0 |
| PARTIAL | NOT_ESTABLISHED (375 assessed, 10 partial, 698 unassessed) | ESTABLISHED_NONZERO (1073 assessed, 33 partial, 0 unassessed) |
| freeze_ready | false | false (PARTIAL must reach 0 first) |

Outcomes applied (bucket proposals): RESIDUAL 354 (352 proposed plus EDER-D-0191/D-0192 and D-0190, see rulings record), FIXED 165, DOCFIX 2, PARTIAL-BOUND 32 (31 plus EDER-D-0023), NA 19. EDER-D-0190..D-0192 are HIGH duplicates; a standing Operator rule forbids superseding HIGH rows, so they are accepted residual bound to AFS-W7-17. Two NA rows with no surviving row named (EDER-D-0076, D-0078) are WITHDRAWN with evidence instead of SUPERSEDED. Six rows with `frz_arch_freeze_impact` UNKNOWN were set to CONDITIONS as the exception schema requires: EDER-F-0187, F-0189, F-0237, D-0038, D-0079, D-0082.

## UNDISPOSED 32 explained

The 32 UNDISPOSED rows are exactly the non-terminal PARTIAL-BOUND rows (33 PARTIAL rows; EDER-D-0024 is SUPERSEDED and counted N/A). `classify()` in `scripts/qualification/eder_freeze_counters.py` has no PARTIAL class, so a non-terminal row counts as UNDISPOSED. The order required both "keep the PARTIAL row non-terminal" and "UNDISPOSED 0"; these conflict under the current classifier, and `scripts/` is held. Every one of the 32 carries a disposition (`TRIAGE_PENDING` and similar), an authored closure condition naming its task, and is bound to one of AFS-W6-11, AFS-W6-13, AFS-W7-04, AFS-W7-17. Whether the classifier should report them as PARTIAL is a decision for a scripts change outside this item.

## Checks

- `python -m scripts.governance.check_enterprise_debt_register`: `OK: enterprise debt register check`.
- Targeted tests (`--basetemp .tmp/pt/w203final/f`): `test_eder_freeze_counters`, `test_check_enterprise_debt_register`, `test_rw_gates_partial_inventory`, `test_pt_r02_eder_workflow`, `test_eder_p27_register_edits`, `test_eder_p28_second_operator_package`, `test_eder_p30_agent_edits`, `test_eder_p30_followup_edits`, `test_eder_p30_operator_register`, `test_ec_register_triage`: 135 passed, 1 failed.
- The one failure, `test_eder_p30_followup_edits.py::test_edits_only_append_one_evidence_line_and_leave_pr2020_rows_alone` (EDER-D-0011 `current_head_evidence`), is pre-existing: the edit line is absent from `current_head_evidence` in the base register for 15 of the 20 rows, and this PR does not touch that field. Not repaired here.
- Test edits (assertions that snapshot the earlier register state, relaxed to allow rows disposed by this application, identified by `w2_03_final` in `closure_evidence`): `test_check_enterprise_debt_register.py`, `test_eder_p27_register_edits.py`, `test_eder_p30_agent_edits.py`, `test_eder_p30_followup_edits.py`, `test_eder_p30_operator_register.py`.

## Review

Rows closed with `needs_independent_audit` yes carry `independent_audit_ref` `BOUND:AFS-W2-03-FINAL-APPLICATION|...|verdict=PENDING_REVIEW_RUN|re_audit_on_freeze_sha=true`; the independent review-run of this PR must check them. D-0473 and D-0573 are unchanged.

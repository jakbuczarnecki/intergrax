# Audit record - EQOA-A2-029 - E01-PRE-01, E02-AUD-01, B6

| Field | Value |
| --- | --- |
| Order | OPD-06, `OPERATOR_DECISIONS_2026-12-14.md` line 29 |
| Pinned SHA (origin/development) | `2765679a5e4e388e7de27a083a99325bbfc08d89` |
| Audited acceptance SHA | `f27bfaf2fa42eba1e114b30982d4682cf1578df7` (TEST_EXECUTION_SHA); publication `3c8e6122d48f61651494d17e3163cb036d757b4e`; both ancestors of the pinned SHA (exit 0) |
| Auditor | Separate AI agent session, not the producer of any audited material |
| Date | 2026-12-14 |
| Criteria / commands | `AUDIT_CRITERIA.md`, `AUDIT_COMMANDS.md` |

## Independence basis and limits
- Basis: new session; no part in producing EBH-6 material; criteria fixed before inspection; results from my own commands; I did not try to identify or reconstruct the earlier auditor.
- Limits: same model family and same orchestrator as the campaign sessions; this is not external. I ran one targeted pytest file only; I did not re-run the 275/10/11-test replay (not needed to decide E7 and too large for the budget).

## Result per criterion
| ID | Result | Basis |
| --- | --- | --- |
| E1 | MET (internal consistency only) | `final-b5-replay-attestation.json`: 19 bundles, 25 unique primary gates all PASS, 275 / 10 / 11 passed in the three transcripts at `f27bfaf2f`. All 19 bundle rows say `independent_disposition: PENDING - independent auditor`; the file's own `independent_acceptance` is `PENDING - auditor B6 only`. The bundle is the producer's replay; it carries no auditor work product. |
| E2 | MET | Both SHAs exist and are ancestors of the pinned SHA. |
| E3 | MET | Attestation sums to 19 bundles and 133 A-J pairs. |
| E4 | MET | Register lists `EBH6-DEBT-APP-TYP-01..11`, all proposed category A; the SSOT `_contracts_typing_qualification.py` has the same 11 ids and symbols (scripted comparison: 0 differences). Per-item "Independent" column stays PENDING (12 PENDING hits) and is only superseded by the header note; no per-item auditor disposition exists. |
| E5 | NOT MET at the pinned SHA | `test_ebh_6_contracts_typing_qualification.py` exit 1: 3 failed, 8 passed. (a) `test_ebh6_contracts_layer_frz_typ_surface_purity_passes`: `intergrax/contracts/frozen_exception.py:36-37` two `type: ignore` on the contracts surface; that file did not exist at `f27bfaf2f` and arrived with PR #1962 (2026-12-14). (b) `..._application_services_production_seam_typing_passes` and `..._debt_registry_covers_head`: 6 of the 11 debt entries (01, 02, 03, 04, 08, 09) are stale because the matching key includes the line number and the code moved; the same six symbols are reported unregistered at new lines. No new symbol outside the 11 was reported, so the "no new unregistered seam" intent still holds at symbol level, but the gate that enforces it is red. This is the gate behind the E01-PRE-01 primary gates and the E02-AUD-01 condition. Not reachable from this audit's diff (docs only); pre-existing at the pinned SHA. |
| E6 | NOT VERIFIABLE (independent content) / MET (form) | Form: ACCEPTANCE_SHA = TEST_EXECUTION_SHA and B1-B6 are stated. The B6 record holds a verdict and a label only; it contains no checks, commands, transcript or finding by the auditor, and nothing in the bundle was produced by an auditor. |
| E7 | NOT MET | E01-PRE-01 and E02-AUD-01 records have no auditor, session or independence field at all. The B6 record's field is "Independent auditor - Protocol 03 ECAP B1-B6", and its own limitation note (2026-12-12) says identity and basis are not evidenced. Register line 75 only names a role. |
| E8 | NOT MET (substance consistent, process not independent on its face) | Commit `8245b7471` (2026-10-29 11:33) added the E01-PRE-01, E02-AUD-01 and B6 records, the OD-EBH6-08 closure text, the roadmap CLOSED status and edits to three qualification test files and one export helper in one commit; evidence commits were 11:14 (`f27bfaf2f`) and 11:27 (`3c8e6122d`). The commit carries a `Co-authored-by: Cursor` trailer. The test edits flip `"PARTIAL"` assertions to `"CLOSED"` (`test_ebh_6_mechanical_exit_gates.py`, `test_ebh_6_p03_exact_findings_reconciliation.py`, `test_ebh_6_scope_reconciliation_integrity.py`) after the execution SHA, so those tests at their final form were not part of the 275-test run at `f27bfaf2f`. Six minutes between evidence publication and acceptance, and one commit for acceptance plus gate edits, do not show an independent review step. Dates and SHAs across register, records and bundle are otherwise consistent. |

## Verdict
**NOT ESTABLISHED (negative on independence; substance partly confirmed).**
- E01-PRE-01: evidence consistent (E1-E3 MET) but independence unproven (E7, E8) and a primary gate behind it is red at the pinned SHA (E5).
- E02-AUD-01: the 11-seam register is consistent with the SSOT (E4), but the enforcing gate is red (E5), per-item auditor dispositions do not exist, independence unproven.
- B6: form present, independent content NOT VERIFIABLE, identity and basis not evidenced (E6, E7).
This audit does not provide the missing fact (auditor identity, session, independence basis): it cannot, because it audits anew and does not reconstruct the earlier auditor.

## Defects found
1. Debt-matching key includes the line number; the 11-entry registry went stale (6 entries) and `test_ebh6_application_services_production_seam_typing_passes` plus `..._debt_registry_covers_head` are red at the pinned SHA.
2. `intergrax/contracts/frozen_exception.py:36-37` unregistered `type: ignore` makes `test_ebh6_contracts_layer_frz_typ_surface_purity_passes` red (introduced by #1962 after acceptance; the contracts surface rule in this gate is one of the 25 primary gates).
3. Acceptance records contain no auditor work product and no identity/basis; the replay bundle labels every bundle "PENDING - independent auditor".
4. Tests edited in the acceptance commit after the execution SHA.
5. The register matrix still shows `Independent = PENDING` per item next to a header that says accepted (documented by a currency note, but not itemised).

## What this audit does NOT establish
- Who the earlier auditor was, whether it was a separate session, or whether the earlier acceptance was substantively sound; none is reconstructed.
- That EBH-6 closure (`OD-EBH6-08`) is invalid: it is an Operator decision, untouched. The audited acceptance SHA `f27bfaf2f` was green when it was run per the transcripts; I did not re-run it.
- That the 275/10/11 replay passes at the pinned SHA (not run).
- Any status change; no register, accounting row or record was edited.

## Proposed row changes and Operator facts (not made here)
- A2-029 stays BLOCKED/open for the missing fact. Exactly the Operator facts needed: (1) identity or session label of the auditor behind E01-PRE-01, E02-AUD-01 and B6 (if the Operator knows it) and the independence basis; or (2) a decision to re-accept using this audit's findings, or to downgrade the three records to "accepted by Operator, not independent".
- Technical follow-up for the owner (not Operator-only): re-key or refresh APP-TYP debt lines and resolve `frozen_exception.py` type-ignores or register them, so the EBH-6 gate is green again; the file path is under `tests/` and `intergrax/`, outside this audit's write scope.

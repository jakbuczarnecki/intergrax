# EDER signature record D: Recorded stage decisions and limits signed in tracked records (group D)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: D. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Eleven decisions and scope statements of PDC-X, EBH-5, EBH-6, EBH-7 and DUP-X (impact NONE) that are recorded in tracked stage registers are accepted as stated residuals. The seven delegated rows of this range are not here; they are in the ratification record.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: the recorded decision or limit). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Each row points at its tracked stage decision record, which was re-read on the tree.
- Review trigger: A cited evidence path changes, the stage is requalified, or the stage decision is amended.
- If the Operator refuses: The 11 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Rows (11)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0643"></a>`EDER-D-0643` | EBH6-DEBT-Q2-D2: class F typed-seam debt, REQUIRES ARCHITECTURE DECISION, status RATIFIED | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:48@db1b95e58 EBH6-DEBT-Q2-D2 still "REQUIRES ARCHITECTURE DECISION / RATIFIED"; no ADR link in the row; ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:110 (OD-AF-CLOSE-B3) concerns the FRZ-TYP gate inversion, its effect on the seam was not traced | NONE / LOW | OPERATOR (CONFIRMED) |
| <a id="eder-d-0644"></a>`EDER-D-0644` | EBH6-DEBT-BND-COMPAT-R3: lab-only compat mechanism ALLOWED - internal non-extensible (class H), RATIFIED | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_6_CORE_HARDCODING_FINDINGS_REGISTER.md:49@db1b95e58 EBH6-DEBT-BND-COMPAT-R3 "ALLOWED, INTERNAL NON-EXTENSIBLE MECHANISM, RATIFIED", lab-only; same fence as D-0633 (dup_x authority gates test passed @db1b95e58) | NONE / INFO | EBH-6 (CONFIRMED) |
| <a id="eder-d-0645"></a>`EDER-D-0645` | B6-F11: final dossier/traceability sync PASS (SCOPED), aligned with independent B6 pass record | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_7_B6_BLOCKER_REGISTER.md:16@db1b95e58 B6-F11 "PASS (SCOPED)"; independent pass record exists: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md (634 tests, 625 passed, 9 ACCEPTED_NA skips, 0 failed) | NONE / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0647"></a>`EDER-D-0647` | GAP-WL7-4H: WL7 4h item N/A, deferral verified by Operator | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_7_GAP_REGISTER.md:15@db1b95e58 "GAP-WL7-4H / LOW / Operator / N/A - deferral verified / W8"; the line does not show who verified or when, and no tracked record of the verification was found | NONE / LOW | OPERATOR (CONFIRMED) |
| <a id="eder-d-0648"></a>`EDER-D-0648` | aud-030a: PASS_SCOPED (conditions C-1/C-2 only; does not close TOOL-LIFE-X; OD-TLX-A/C authority not verifiable from the repo) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/historical_certification_campaign/HISTORICAL_INDEPENDENT_AUDIT_REGISTER.md:12@db1b95e58 aud-030a PASS_SCOPED; report tracked at audits/aud-030a/AUDIT_REPORT.md (implementation SHA 683f955727fb, tests only); OD-TLX-A/C authority is stated as not verifiable from the repo | NONE / INFO | HIST-CAMPAIGN (CONFIRMED) |
| <a id="eder-d-0690"></a>`EDER-D-0690` | Skip W9 dossier gate test_ebh7_w9_proof_staging_dir_exists: ACCEPTED_NA, not mandatory, local .tmp staging only | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:19@db1b95e58 skip 9 ACCEPTED_NA; tests/qualification/ebh_7/test_ebh_7_w9_dossier_gates.py:23 test still exists; EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 "9 ACCEPTED_NA, 0 unregistered, 0 stale" | NONE / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0691"></a>`EDER-D-0691` | OD-DUPX-02: independent audit of final parent closure master plan | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/DUP_X_OPERATOR_DECISION_REGISTER.md:9@db1b95e58 OD-DUPX-02 "APPROVED - 2026-10-29". The register records the approval; who signed is not shown in the line | NONE / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0693"></a>`EDER-D-0693` | OD-EBH5-02: approve SAC-EBH-5-v1 freeze | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_5_OPERATOR_DECISION_REGISTER.md:10@db1b95e58 OD-EBH5-02 APPROVED 2026-10-28 with phrase "OPERATOR APPROVED - EBH-5 SAC FREEZE"; packet EBH_5_OD_EBH5_02_SAC_FREEZE_PACKET.md exists. Record names the Operator; signer authenticity is process-level | NONE / INFO | EBH-5 (CONFIRMED) |
| <a id="eder-d-0701"></a>`EDER-D-0701` | OD-EBH6-02: accept EBH-6 plan/scope (L9 evidence execution); not code acceptance or Protocol 03 PASS | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_6_OPERATOR_DECISION_REGISTER.md:11@db1b95e58 OD-EBH6-02 APPROVED 2026-10-28, phrase "OPERATOR APPROVED - EBH-6 L9 EVIDENCE EXECUTION", states it is not code acceptance or Protocol 03 PASS | NONE / INFO | EBH-6 (CONFIRMED) |
| <a id="eder-d-0705"></a>`EDER-D-0705` | OD-EBH7-01: program entry @ 81679e672 (canonical roadmap + qualification; stage gates + arch controls) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md:7@db1b95e58 OD-EBH7-01 APPROVED; entry readiness record EBH_7_OD_EBH7_01_ENTRY_READINESS_RECORD.md exists | NONE / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0706"></a>`EDER-D-0706` | W0-RC04-D: TEN-04 route integrate-test-first vs ADR | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/EBH_7_OPERATOR_DECISION_REGISTER.md:8@db1b95e58 W0-RC04-D recorded as "integrate-test-first", ADR only if the integrated test fails | NONE / INFO | EBH-7 (CONFIRMED) |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card D accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)

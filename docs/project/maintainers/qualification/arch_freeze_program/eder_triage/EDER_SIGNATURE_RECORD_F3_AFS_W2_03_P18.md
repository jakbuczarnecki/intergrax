# EDER signature record F3: Scope limits of closed stages (group F3)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: F3. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Twenty-four notes of closed stages that FRZ rows stay open, that a closure is scoped, or that a separation is process-enforced are accepted as residual scope limits. The row text lives in an untracked file; each claim was checked against the tree or tests.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: the stated limit of the closed stage). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: Each claim was re-checked on the tree (FRZ matrix rows still open, scope notes present in the stage records, tests run).
- Review trigger: The stage is requalified or the FRZ row closes.
- If the Operator refuses: The 24 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Rows (24)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0711"></a>`EDER-D-0711` | FRZ rows remain OPEN | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md @fc279448f: 109 of 225 FRZ rows are OPEN (grep of the status column), no FRZ row names HARNESS-W5 as owner; no global FRZ PASS exists. The stated limit holds. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself wa... | CONDITIONS / INFO | DOMAIN:OBSERVABILITY (CONFIRMED) |
| <a id="eder-d-0714"></a>`EDER-D-0714` | FRZ rows remain OPEN | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md @fc279448f: 109 of 225 FRZ rows OPEN, no FRZ row names HARNESS-W6 as owner; the stated limit holds. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself was checked against the tree as stated. | CONDITIONS / INFO | HARNESS (CONFIRMED) |
| <a id="eder-d-0725"></a>`EDER-D-0725` | Scoped to local CE tenant evidence; not global TENANT-X | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/HARNESS_RESIDUAL_CE_01_CURRENT_HEAD_RECERTIFICATION.md:124,:166,:376@fc279448f "PASS (local CE contribution - not TENANT-X promotion)", global FRZ PASS delta = 0, full tenant matrices remain TENANT-X global owners. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository);... | CONDITIONS / INFO | DOMAIN:CONTEXT-ENGINEERING (CONFIRMED) |
| <a id="eder-d-0728"></a>`EDER-D-0728` | Security labels D/Q/Z scoped by PDC-D6-R025; FRZ-SEC open | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:116-118@fc279448f FRZ-SEC-01..10 are OPEN; platform_domain_completeness/PDC_DOMAIN_REQUIREMENTS_MATRIX.md:147 (PDC-D6-R025) and HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md:85 scope the HARNESS-FINAL security labels. Row source is the untracked ws:A2/cer... | CONDITIONS / INFO | HARNESS (CONFIRMED) |
| <a id="eder-d-0730"></a>`EDER-D-0730` | Known gate failure at certified SHA (EQOA-A4-003/004) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | scripts/maintenance/check_intergrax_no_applications_imports.py exit 0 and check_agent_registry_bypass.py exit 0 @db1b95e58; EDER-F-0112 and EDER-F-0113 are still TRIAGED, no exact-SHA log or independent audit tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cann... | CONDITIONS / LOW | HARNESS (CONFIRMED) |
| <a id="eder-d-0732"></a>`EDER-D-0732` | FRZ-TRC/TEN/TYP not closed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md @fc279448f: FRZ-TYP-01..06 OPEN (6 rows); FRZ-TRC and FRZ-TEN are PASS from other owners; GOV-X2 (GOV_X2_GOVERNANCE_EXECUTION_E2E_CERTIFICATION.md) does not close them. The limit is true for TYP, and the TRC/TEN closure sits elsewhere. Row source is the... | CONDITIONS / INFO | DOMAIN:GOVERNANCE (CONFIRMED) |
| <a id="eder-d-0734"></a>`EDER-D-0734` | Known gate failure at certified SHA (EQOA-A4-003/004) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | same gates exit 0 @db1b95e58; EDER-F-0112/F-0113 still TRIAGED; no exact-SHA log or independent audit at b233c61b1 tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. | CONDITIONS / LOW | DOMAIN:GOVERNANCE (CONFIRMED) |
| <a id="eder-d-0737"></a>`EDER-D-0737` | No tenant/state/trace global claims | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/CTRL_X_ENTERPRISE_CONTROL_PLANE_RECERTIFICATION.md:5,:37@fc279448f "TENANT-X: NOT ENTERED - no global FRZ-TEN-* promotion"; "Not claimed: ... global trace complete ... global tenant isolation complete". Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim it... | CONDITIONS / INFO | CTRL-X (CONFIRMED) |
| <a id="eder-d-0739"></a>`EDER-D-0739` | Known gate failure at certified SHA (EQOA-A4-003/004) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | same gates exit 0 @db1b95e58; EDER-F-0112/F-0113 still TRIAGED; no exact-SHA log or independent audit at 318a4d835 tracked. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. | CONDITIONS / LOW | CTRL-X (CONFIRMED) |
| <a id="eder-d-0746"></a>`EDER-D-0746` | Surface changed after fac9a43f (llm_provider_registry, integrations, config_x tests re-edited) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | tests/qualification/config_x (test_config_x_adversarial_cx_gates.py, _final_reconciliation_gates.py, _qualification_gates.py, _r1_r1_provider_surface_gates.py): 59 passed @fc279448f (main venv). The suite is green at the current SHA, but the closure condition asks for the log or JUnit to be committed, which it is not. Row sourc... | CONDITIONS / LOW | CONFIG-X (CONFIRMED) |
| <a id="eder-d-0747"></a>`EDER-D-0747` | 3 pre-existing pyright errors on execution_bound_integration_resolution.py accepted as out of scope | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | pyright on intergrax/integrations/execution_bound_integration_resolution.py @fc279448f: 3 errors, at lines 170, 251 and 262 (251 and 262: Cannot access attribute "provider_id" for class "ExternalWorkIntegration"). Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself was checked against the... | CONDITIONS / LOW | CONFIG-X (CONFIRMED) |
| <a id="eder-d-0754"></a>`EDER-D-0754` | Population A only; global FRZ-REG-01..10 OPEN | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:161@fc279448f FRZ-REG-01 OPEN (FRZ-REG-01..10 all OPEN, owner QUAL-X); no global FRZ-REG PASS. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself was checked against the tree as stated. | CONDITIONS / INFO | QUAL-X (CONFIRMED) |
| <a id="eder-d-0756"></a>`EDER-D-0756` | Delegated acceptance is process_enforced, not recognised by IIAC | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58 and CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md:7: delegated acceptance is process_enforced and has no tracked Operator ratification; IIAC does not recognise it. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re... | CONDITIONS / LOW | QUAL-X (CONFIRMED) |
| <a id="eder-d-0764"></a>`EDER-D-0764` | 67 passed/1 skipped is historical at 33ecf19cc; suite and matrix changed after the pin | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | tests/qualification/ebh_5 (test_ebh_5_l2_integrity_gates.py, _mechanical_exit_gates.py, _g06_enterprise_integrity_gates.py): 26 passed @fc279448f. The full EBH-5 suite was not run (a whole-directory run is Operator-mode) and no re-run log is committed, so the 67 passed / 1 skipped result at 33ecf19cc is still historical only. R... | CONDITIONS / LOW | EBH-5 (CONFIRMED) |
| <a id="eder-d-0765"></a>`EDER-D-0765` | OD-EBH5-03/05/06 remain OPEN/RECOMMENDED/TRACKED at baseline | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | EBH_5_OPERATOR_DECISION_REGISTER.md:11,:16,:17@db1b95e58 still OPEN / RECOMMENDED / TRACKED DEBT (rows EDER-D-0159..0161 verified above). Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tree. | CONDITIONS / LOW | EBH-5 (CONFIRMED) |
| <a id="eder-d-0766"></a>`EDER-D-0766` | Scoped closure only; global FRZ PASS not claimed | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md @fc279448f: 109 of 225 FRZ rows OPEN; no global FRZ PASS is claimed from EBH-5. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself was checked against the tree as stated. | CONDITIONS / INFO | EBH-5 (CONFIRMED) |
| <a id="eder-d-0770"></a>`EDER-D-0770` | Scoped closure only | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md @fc279448f: 109 of 225 FRZ rows OPEN; no global FRZ PASS is claimed from DUP-X. tests/qualification/dup_x (4 files): 34 passed @fc279448f. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim itself was checked against th... | CONDITIONS / INFO | DUP-X (CONFIRMED) |
| <a id="eder-d-0771"></a>`EDER-D-0771` | Implementer session id HISTORICAL_UNRECORDED (operator exception); implementer separation not verifiable | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | the string HISTORICAL_UNRECORDED appears on the tree only in the register, the triage list and this packet (git grep @db1b95e58); there is no tracked record of the Operator exception or of a verified implementer separation. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itsel... | CONDITIONS / LOW | EVOL-X (CONFIRMED) |
| <a id="eder-d-0772"></a>`EDER-D-0772` | process_enforced: no cryptographic session proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | CERT_CAMPAIGN_DELEGATED_DECISIONS_2026-11-07.md (process_enforced, no cryptographic session proof) and HIST04_EARLY_AUTHORITY_NOTE.md:10@fc279448f: session separation is declared process_enforced, and no signing mechanism exists on the tree. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository); the claim it... | CONDITIONS / INFO | EVOL-X (CONFIRMED) |
| <a id="eder-d-0773"></a>`EDER-D-0773` | FRZ-EVOL-07 qualification-layer only (LIM-05); M-09H NOT_MEASURED (LIM-02); EVOL_CONSERVATIVE_FULL only (LIM-01) | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/iiac_evidence/EVOL-X/audit/EVOL_X_IIAC_INDEPENDENT_AUDIT_PASS_RECORD.md:54-56@fc279448f FRZ-EVOL-06 PASS-SCOPED (LIM-01..04), FRZ-EVOL-07 PASS-SCOPED (LIM-05, qualification layer only), FRZ-EVOL-08 PASS-SCOPED (LIM-02, M-09H not measured). Row source is the untracked ws:A2/cert_rows.jsonl... | CONDITIONS / LOW | EVOL-X (CONFIRMED) |
| <a id="eder-d-0775"></a>`EDER-D-0775` | Operator lines are plain 'operator @' written by delegated sessions | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58 states that no campaign delegation carries an operator-signed line; no tracked Operator ratification of the plain "operator @" lines found (canonical row EDER-D-0065 not closed). Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself... | CONDITIONS / LOW | EVOL-X (CONFIRMED) |
| <a id="eder-d-0780"></a>`EDER-D-0780` | OD-ENT-08 signer session differs from delegation's designated session; delegation pin is a blob hash | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | HIST04_EARLY_AUTHORITY_NOTE.md:10@db1b95e58; the delegation record is untracked and no tracked Operator ratification of the OD-ENT-08 line was found. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re-read; the verdict rests on the closure condition and the tr... | CONDITIONS / LOW | ENT-AUDIT-X (CONFIRMED) |
| <a id="eder-d-0781"></a>`EDER-D-0781` | FRZ-AUD promotion SCOPED in roadmap vs plain PASS rows 01..09 | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:214-216@db1b95e58 FRZ-AUD-01..03 read "PASS" while PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:579 reads "Formal IIAC closure (SCOPED)" for ENT-AUDIT-X; the two still differ. Row source is the untracked workspace file ws:A2/cert_rows.jsonl (not on the tree), so the row text itself cannot be re... | CONDITIONS / LOW | ENT-AUDIT-X (CONFIRMED) |
| <a id="eder-d-0784"></a>`EDER-D-0784` | Ledger family parses CLOSED: misreading risk | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:2252@fc279448f the Wave 5 matrix ledger row reads "NOT STAGE CLOSURE ... campaign NOT CLOSED", but the string CLOSED appears inside it, so a naive token parser can still read CLOSED. Row source is the untracked ws:A2/cert_rows.jsonl (not in the repository)... | CONDITIONS / LOW | PRE-ENT (CONFIRMED) |

## Source identifiers of the rows

Identifiers only, added with the recorded decision so that the register's decision-record check (ECS-S3-14) can find the row's origin in this tracked record. No term above changed.

| Row | origin id | entry id |
|---|---|---|
| `EDER-D-0711` | G4-0336 | A2-LIM-0337 |
| `EDER-D-0714` | G4-0339 | A2-LIM-0340 |
| `EDER-D-0725` | G4-0377 | A2-LIM-0378 |
| `EDER-D-0728` | G4-0380 | A2-LIM-0381 |
| `EDER-D-0730` | G4-0382 | A2-LIM-0383 |
| `EDER-D-0732` | G4-0384 | A2-LIM-0385 |
| `EDER-D-0734` | G4-0386 | A2-LIM-0387 |
| `EDER-D-0737` | G4-0389 | A2-LIM-0390 |
| `EDER-D-0739` | G4-0391 | A2-LIM-0392 |
| `EDER-D-0746` | G4-0401 | A2-LIM-0402 |
| `EDER-D-0747` | G4-0402 | A2-LIM-0403 |
| `EDER-D-0754` | G4-0419 | A2-LIM-0420 |
| `EDER-D-0756` | G4-0421 | A2-LIM-0422 |
| `EDER-D-0764` | G4-0439 | A2-LIM-0440 |
| `EDER-D-0765` | G4-0440 | A2-LIM-0441 |
| `EDER-D-0766` | G4-0441 | A2-LIM-0442 |
| `EDER-D-0770` | G4-0450 | A2-LIM-0451 |
| `EDER-D-0771` | G4-0460 | A2-LIM-0461 |
| `EDER-D-0772` | G4-0461 | A2-LIM-0462 |
| `EDER-D-0773` | G4-0462 | A2-LIM-0463 |
| `EDER-D-0775` | G4-0464 | A2-LIM-0465 |
| `EDER-D-0780` | G4-0469 | A2-LIM-0470 |
| `EDER-D-0781` | G4-0470 | A2-LIM-0471 |
| `EDER-D-0784` | G4-0497 | A2-LIM-0498 |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card F3 accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)

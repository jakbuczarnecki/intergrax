# EDER signature record F2C: EBH-7 skip dispositions with an executed equivalent (group F2c)

Status: ACCEPTED by the recorded chat decision of the Operator, 2026-12-14. Exact words: "Akceptuję rekomendowane karty EDER, kontynuuj autonomicznie scaliłem 1985" (English: "I accept the recommended EDER cards, continue autonomously, I merged 1985"). Card: F2C. This decision is recorded by the orchestrating session; it is a chat decision, not a handwritten signature. The terms below (rows, limits, owners, compensating controls, review triggers) are exactly those prepared before the decision; none was changed.

Prepared by implementer session local_a107a227-4b62-4408-a894-686a2b04748a (AFS-W2-03-P18). Source: `EDER_RESIDUAL_DECISION_PACKET_AFS_W2_03_P10.md` (per-row verdicts at the checked tree, STILL TRUE AS RESIDUAL unless stated); every row below was re-read against the current register (all rows TRIAGED, none closed, none changed since the packet).

## What the Operator accepts, in plain words

Eight EBH-7 scenarios (TEN-E2E-04, 07, 11, 14, XDM-010, 016, 017, 029) are skipped as not applicable because an executed equivalent test covers them. The signer of the skip register is the independent audit of EBH-7 Protocol 03, not the Operator.

## Terms

- Resulting register state of every row: EXCEPTION_ACCEPTED (scoped: ACCEPTED_NA with an equivalent proof). Severity, FRZ impact, the independent-audit need and the existing closure and reopen conditions stay as they are (nothing is lowered or rewritten).
- Kind: accepted residual.
- Expiry: none; the acceptance lasts until a review trigger below fires.
- Compensating control: All eight equivalent nodes passed on the checked tree (TEN-E2E-14 and XDM-016 with duckdb 1.5.6 in the main environment).
- Review trigger: An equivalent node fails or is removed, or the skip register changes.
- If the Operator refuses: The 8 rows stay ACCEPTED_AS_STATED_RECORD_REQUIRED (undisposed).

## Rows (8)

| Row | Residual (register title) | State now -> after | Why it is still true (evidence at the checked tree) | Impact / severity | Owner |
|---|---|---|---|---|---|
| <a id="eder-d-0682"></a>`EDER-D-0682` | Skip EBH7-TEN-E2E-04 (Exec->Tool DENY cross-tenant tool scope): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:11@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_ten_e2e_04_exec_tool_tenant_boundary_tool_runtime; node passed @db1b95e58 (37 tests of the two platform files, 35 passed). Signer of the disposition: EBH_7_PROTOCOL_03_I... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0683"></a>`EDER-D-0683` | Skip EBH7-TEN-E2E-07 (Persistence->Cache DENY cross-tenant durable load): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:12@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w6_tenant_e2e_scenario_07_durable_cross_tenant; node passed @db1b95e58 (3 passed). Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (inde... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0684"></a>`EDER-D-0684` | Skip EBH7-TEN-E2E-11 (Trace->Evidence REJECT cross export): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:13@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_ten_e2e_11_trace_attribution_cross_tenant_rejected; node passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0685"></a>`EDER-D-0685` | Skip EBH7-TEN-E2E-14 (Provider->Persistence PRESERVE tenant on backend switch): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:13 ACCEPTED_NA, routed to test_ebh7_ten_e2e_14_backend_switch_preserves_tenant: node PASSED with duckdb 1.5.6 (PYTHONPATH=. main venv python -m pytest -k "ten_e2e_14 or xdm_016", 2 passed in 57.7s @fc279448f). The equivalent p... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0686"></a>`EDER-D-0686` | Skip EBH7-XDM-010 (Backend x Persistence REJECT sqlite bleed): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:15@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w7_cross_domain_xdm_010_sqlite_behavioral and test_ebh7_xdm_010_backend_persistence_sqlite_behavioral; both passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0687"></a>`EDER-D-0687` | Skip EBH7-XDM-016 (VBN x Composition REJECT hardcoded slug): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:15 ACCEPTED_NA, routed to test_ebh7_xdm_016_vbn_composition_factory_behavioral: node PASSED with duckdb 1.5.6 (same run, 2 passed @fc279448f). | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0688"></a>`EDER-D-0688` | Skip EBH7-XDM-017 (Failure x Diagnostics REJECT tenant leak): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:17@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_xdm_017_failure_diagnostics_tenant_leak; node passed @db1b95e58. Signer of the disposition: EBH_7_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md:73 (independent audit, 9 A... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |
| <a id="eder-d-0689"></a>`EDER-D-0689` | Skip EBH7-XDM-029 (Integration x External DENY DI bypass): ACCEPTED_NA, mandatory, routed to equivalent proof | TRIAGED (ACCEPTED_AS_STATED_RECORD_REQUIRED) -> EXCEPTION_ACCEPTED | docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md:18@db1b95e58 ACCEPTED_NA, mandatory, routed to test_ebh7_w7_cross_domain_xdm_029_integration_external_di_boundary and test_ebh7_xdm_029_integration_external_di_boundary; both passed @db1b95e58. Signer of the disposition: EBH_7... | CONDITIONS / INFO | EBH-7 (CONFIRMED) |

## Operator decision

The Operator's chat decision accepts this card as stated. The register edit is applied only from this line (`apply_eder_signed_records_p18.py`).

OPERATOR DECISION: card F2C accepted as stated | Date: 2026-12-14 | Operator: the Operator's chat decision of 2026-12-14, recorded by the orchestrating session (not a handwritten signature)

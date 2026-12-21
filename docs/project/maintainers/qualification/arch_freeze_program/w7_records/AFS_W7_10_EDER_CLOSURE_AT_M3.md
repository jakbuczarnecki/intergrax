# AFS-W7-10 EDER closing proposal at M3 (six rows and the D-0024 partial marker)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).

**Status:** proposal only. It changes no register row and no `partial_inventory.jsonl` line. It is not a verdict and it names no reviewer. The register edits in the last section are applied only after an independent review of this record exists. Publication of this record is not evidence.

## Subject

M3 = `026479a835588a281517cf302e390e6770b725bc` (ratified by the Operator, chat 2026-12-21T18:07:33Z). The rows are the six that OD-AF-40 group 4 left open (`operator_decisions/OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A-2026-12-21.md`, "Rows left for the M3^5 certifying run"), plus the partial marker of EDER-D-0024. Rulings read: OD-AF-40 and OD-AF-41 (OD-AF-41 names none of these rows; it rules FRZ scope questions only).

Two facts that frame every section:

- `ARCH_FREEZE_SHA_LADDER.md` and `ebh_7_p03_independent_replay/MANIFEST.json` in the tree at M3 still pin FREEZE_CERTIFICATION_SHA, TEST_EXECUTION_SHA and IMPLEMENTATION_SHA at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; `026479a8` is not written in any file under `qualification/` yet. The product delta M3' to M3 is 48 files under `intergrax/`, `agents/`, `applications/` (`git diff --name-only 4ca3faaa HEAD -- intergrax agents applications`).
- The only independent verdict on the VBN replay (`w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md`, 7/7 PASS) is bound to M3', and the only L3 replay is run `50340215596` at M3' (`ebh_7_p03_independent_replay/L3_REPLAY_RECORD.md`).

## Evidence executed at M3

CI (all success at M3, artifacts in `.tmp/proof/w7-05/m3final-ci/`): Regression gate 50853932454, ci full 50854742120, pt_b01 50854163421, pt_b02 50854169213, pt_v03 50854175555, ENT-AUDIT FULL 50854181566, FREEZE 50854187977.

- ENT-AUDIT FREEZE (`ent-freeze/.../enterprise_audit_report.json`): status PASS, exit 0, mode FREEZE, certifying_run true, current_sha `026479a8`, 91 planned / 91 executed / 0 skipped, findings 0. ENT-AUDIT FULL: status PASS, exit 0, certifying_run true, current_sha `026479a8`, findings 0.
- `vbn_domains.v1.json` (both modes): qualification_sha `026479a8`, 31 domains: 25 QUALIFIED, 6 NA_WITH_EVIDENCE, limitations 0.

Local runs at M3 (worktree HEAD `026479a8`, extras `dev-ci` and `dev-ci-rag`, as `enterprise-audit-nightly.yml`):

- `.tmp/session/w7/ev_m3/x_vbn.log`/`.xml` (sha256 of the xml `54cb8092501ca0178a4f6ae0e2ed5401254e446ee71f8168680123b74f14c098`): 12 passed, 0 skipped, the 12 ENT VBN acceptance modules (`test_ent_a_ent_a_vbn_01..03`, `test_ent_a_vbn_contract_leakage`, `_core_hardcoding`, `_inventory_drift`, `_obs_ops_coupling`, `_reachability`, `_replaceability_matrix`, `_shadow_selection`, `_silent_fallback`, `_sqlite_effective`).
- `.tmp/session/w7-10/ebh5.log` (sha256 `97279d4ba6765ad46e4ec36310abc26e9a23e1471d663d59d3ab238872fd3324`): `test_ebh_5_reachability_gates.py`, `test_ebh_5_behavioral_proofs.py`, `test_ebh_5_behavioral_package_c.py`: 74 passed, 0 skipped, exit 0. A first attempt without the extras failed (duckdb missing, the same environment failure W7-04 recorded at M3'); it is superseded.
- `.tmp/session/w7-10/f10.log` (sha256 `a93e6f8d8283b5768c3bbca69a7a2c06c2a59c5b590e8c129030f64fff5544d5`): `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py`: 3 passed (`test_b6_f11_dossier_replay_profile_current`, `test_b6_f11_traceability_effective_sha_roles`, `test_b6_f11_handoff_links_resolve`), 2 FAILED: `test_b6_f10_normative_certification_computed` (message: "EBH-7 B6-F10 BLOCKED / EXACT MISSING OBLIGATIONS: C1-FAMILY-ID-IDENTITY ... executed tree differs from TEST_EXECUTION_SHA: .claude/settings.json, .cursor/rules/intergrax-core.mdc, AGENTS.override.md ...") and `test_b6_f10_matrix_markdown_matches_generated` (the committed matrix says "NORMATIVELY QUALIFIED", the matrix generated at M3 says "BLOCKED"). These two failures are evidence against closing D-0568, not for it. The local run cannot see the L3 replay environment; the failure reason is the tree identity against the M3' pin, which a re-pin would change.
- The same `.tmp/session/w7/ev_m3/` set also holds the EDER and counter runs: `eder_0` 87 passed 1 skipped, `eder_1` 57 passed, `eder_2` 121 passed, `x_qualification_ebh_6` 8 passed, `eder_counters.log` (`freeze_ready` false, UNDISPOSED 6, partial 7). The one skipped case (`test_evol_x_b6_local_custody_guards.py:58`, R2 session report not present locally) is not evidence and is not cited.

The `.tmp` logs are not in Git. They must be copied into a preserved location before a register row cites them (as `AFS_W7_04_evidence/` was for M3').

## EDER-D-0010 (FIND-VBN-PARTIAL, FRZ-RPL-01..04, BLOCKER)

Condition quoted: "Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 (W204:93,122); closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA." `needs_independent_audit` = yes; `independent_audit_ref` is a BOUND placeholder with verdict PENDING_FREEZE_AUDIT and `re_audit_on_freeze_sha=true`.

Evidence at M3: the replays of the M3' verdict, repeated at M3 and green: EBH-5 reachability/behavioral 74 passed; ENT VBN semantic 12/12; ENT FREEZE 91/91 with 0 findings; 31 domains (25 QUALIFIED, 6 N/A with evidence) as at M3'.

Conclusion: the replays are present, the independent acceptance at the M3 freeze SHA is not. The M3' verdict does not bind M3 (its own `re_audit_on_freeze_sha=true`), and the 48-file product delta has no classified verdict for the seven ECAP 2.x artefacts. Closable only if the independent review confirms 2.1-2.7 at M3 on the evidence above (it must also judge the M3' to M3 delta) and records the verdict with its auditor and SHA. If the review gives that verdict, the row closes with `independent_audit_ref` = that verdict; if not, it stays open. I do not propose closing it on the M3' verdict alone.

## EDER-D-0218 (T-B7-VBN-INDEPENDENT-ACCEPT, LOW)

Condition quoted: "Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA." `needs_independent_audit` = yes.

Evidence at M3: as for D-0010 (the same replay set).

Conclusion: the condition is about an independent verdict at FREEZE_CERTIFICATION_SHA. The ladder still names M3', not M3, so the condition text itself needs the Operator's M3 pin to be recorded in the ladder, or the reviewer must state which SHA it re-verifies. Closable on the same terms as D-0010: only on an independent verdict PASS at M3 for the VBN replay re-verification. Not closable on the executed evidence alone.

## EDER-D-0567 (MANIFEST re-pinned to 146e7acf, replay PENDING, MEDIUM)

Condition quoted: "The final pin replay (AFS-W6-11) passes and MANIFEST current TEST_EXECUTION_SHA equals the replayed pin; last_replay is FAILED_NOT_B6_PASS at HEAD."

Evidence at M3: none that meets it. `MANIFEST.json` at M3 has TEST_EXECUTION_SHA `4ca3faaa` (M3'), not `026479a8`; the only passing replay (run 50340215596, 757 passed, 9 skipped, 0 failed) ran at M3'. No `ebh7_p3_l3` replay was dispatched at M3 (not among the seven CI runs). The local F10 test at M3 fails on exactly the tree-identity check against the M3' pin.

Conclusion: NOT MET. Missing: re-pin MANIFEST (TEST_EXECUTION_SHA and EVIDENCE_PUBLICATION_SHA) to the M3 value, an L3 replay at M3 with a PASS result and committed log, and the MANIFEST `last_replay` updated to that result. All edits are under `qualification/ebh_7_p03_independent_replay/`; the replay is a `workflow_dispatch` of `unit-tests.yml` (profile `ebh7_p3_l3`) and changes no file. No closing proposed.

## EDER-D-0568 (F10 normative matrix BLOCKED at the re-pin, MEDIUM)

Condition quoted: "Closes on the AFS-W6-11 F10 normative matrix recomputed at the freeze pin (render AFS-W5-06) with C1 and C4 PASS; verified at AFS-W7-10."

Evidence at M3: the committed `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` shows C1 30 PASS + 2 N/A, C4 11/11, but it is bound to `4ca3faaa`. Recomputed at M3 the matrix is BLOCKED (see `f10.log` above); `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated` both fail at M3.

Conclusion: NOT MET. Missing: the MANIFEST re-pin to M3, re-render with `scripts/qualification/render_ebh7_f10_normative_matrix.py`, and a green F10 test at M3 with C1 and C4 PASS. The matrix file is under `qualification/`. No closing proposed.

## EDER-D-0569 (auditor did not re-execute the suite, GHA run external, LOW, independent audit required)

Condition quoted: "Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10."

Evidence at M3: none that is an independent B6 re-execution including the replay dispatch. The CI runs at M3 are not the L3 replay and no independent party re-executed the suite at M3. The independent B6 audit on file (`w6_audits/AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME.md`) is PASS WITH CONDITIONS at M3'.

Conclusion: NOT MET. Missing: the L3 replay at M3 (see D-0567) and an independent B6 audit at M3 that re-executes the suite, recording the verdict as `independent_audit_ref`. No closing proposed.

## EDER-D-0571 (98 product commits after the accepted pin, LOW)

Condition quoted: "Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10."

Evidence at M3: the pin that would absorb the commits is M3, but it is not recorded as a pin in MANIFEST or the ladder, and no re-pinned replay exists at M3.

Conclusion: NOT MET. Missing: the same re-pin and the L3 replay at M3 (D-0567), then the product-commit count recomputed against the new pin and written in the closure evidence. No closing proposed.

## EDER-D-0024 (partial marker only)

Basis quoted from `OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md` l.28: "Superseded row whose partial basis is the DG-001 status that D-0023 carries | Follows D-0023; decide it there, then the marker is cleared". The inventory line reads `"partial": true`, basis "DIAGNOSTIC_GAP_LEDGER.md@77c245cd...: DG-001 Status is PARTIALLY ADDRESSED / ROOT CAUSE LOCALIZED".

Evidence: OD-AF-40 group 1 rules EDER-D-0023 EXCEPTION_ACCEPTED (limitation of DG-001 recorded; review trigger AFS-W7-17 typed-diagnostic test); the register row of D-0023 already carries lifecycle EXCEPTION_ACCEPTED with that record and `partial_inventory.jsonl` has no `partial: true` line for D-0023. The D-0024 register row stays SUPERSEDED with its `closure_evidence` (P30 record), unchanged.

Conclusion: the condition for clearing the marker is met (D-0023 is decided). This is a recorded limitation, not a pass: the new basis must say so.

## What this means for `eder_freeze_counters.py --check`

Only the D-0024 marker can be cleared now. Four rows (D-0567, D-0568, D-0569, D-0571) cannot close honestly at M3 and D-0010 and D-0218 close only on an independent verdict at M3. The counters therefore cannot exit 0 from this step: after the edits below the best case is UNDISPOSED 4 and partial 4 (D-0567, D-0568, D-0569, D-0571) if the reviewer confirms D-0010 and D-0218 and D-0024 is cleared; without that verdict UNDISPOSED stays 6 and partial 6. To reach 0 the missing chain, all inside `qualification/`, is: (1) re-pin MANIFEST and ladder rows to M3, (2) dispatch the L3 replay at M3 (no file change), (3) re-render the F10 matrix and run the F10 test at M3, (4) independent B6 audit at M3 re-executing the suite, (5) then close D-0567, D-0568, D-0569, D-0571. No edit outside `qualification/` is needed. The register and test files are frozen after M3 (I-2 of `AFS_W7_04_PT_VBN_VERDICT_RECORD.md`), but these register, MANIFEST, matrix and ladder files are under `qualification/` and are not the held code paths; whether the freeze allows these edits is for the reviewer to confirm.

## Register edits to apply after an independent review (not applied now)

1. `partial_inventory.jsonl`, EDER-D-0024: `"partial": false`, basis "OD-AF-40 (2026-12-21) rules EDER-D-0023 EXCEPTION_ACCEPTED (recorded limitation of DG-001, not a pass); EDER-D-0024 follows D-0023 per OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md l.28". Register row D-0024 unchanged.
2. Only if the review records a PASS verdict at M3 for the VBN replay (2.1-2.7), for EDER-D-0010 and EDER-D-0218 in `register.jsonl`: `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closure_evidence` = this record plus the preserved copies of `x_vbn`, `ebh5.log`, ENT FREEZE/FULL artifacts (digests above) plus the reviewer's verdict path, `closed_at_sha` = the SHA the reviewer binds (M3 `026479a8` or the merge SHA of the evidence PR as the reviewer requires), `closed_by` = "AFS-W7-10 implementer session (this record)", `reviewed_by` = the reviewer identity as the review record states it (different from `closed_by`), `independent_audit_ref` = the verdict reference for both rows. Matching `partial_inventory.jsonl` lines: `partial` false with the closure record as basis.
3. EDER-D-0567, D-0568, D-0569, D-0571: no edit. After the chain in the previous section, the same field set; D-0569 also needs `independent_audit_ref`.
4. `register.jsonl` line count and any pin of the row set (row pin test) are unchanged because no row is added.

# AFS-W7-10 EDER closing proposal at M3 (six rows and the D-0024 partial marker)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).

**Status:** proposal only. It changes no register row and no `partial_inventory.jsonl` line. It is not a verdict and it names no reviewer. The register edits in the last section are applied only after an independent review of this record exists. Publication of this record is not evidence.

## Subject

M3 = `026479a835588a281517cf302e390e6770b725bc` (ratified by the Operator, chat 2026-12-21T18:07:33Z). The rows are the six that OD-AF-40 group 4 left open (`operator_decisions/OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A-2026-12-21.md`, "Rows left for the M3^5 certifying run"), plus the partial marker of EDER-D-0024 and, from the review of this record, EDER-D-0070. Rulings read: OD-AF-40 and OD-AF-41. OD-AF-41 ruling 3 (l.19) rules on FRZ-PRD-07 / EDER-D-0070 (OD-HIST03-B): the item closes when the P2-C HTTP admission test passes at M3 with a committed log or JUnit, plus an independent audit; the ruling does not close the row. Correction: the first version of this record said OD-AF-41 names none of these rows; that was untrue.

Two facts that frame every section:

- `ARCH_FREEZE_SHA_LADDER.md` and `ebh_7_p03_independent_replay/MANIFEST.json` in the tree at M3 still pin FREEZE_CERTIFICATION_SHA, TEST_EXECUTION_SHA and IMPLEMENTATION_SHA at M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412`; `026479a8` is not written in any file under `qualification/` yet. The product delta M3' to M3 is 48 files under `intergrax/`, `agents/`, `applications/` (`git diff --name-only 4ca3faaa HEAD -- intergrax agents applications`).
- The independent verdict in the tree (`w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md`, 7/7 PASS) is bound to M3'. Correction: an independent VBN verdict at M3 exists and is being committed as the AFS-W7-04 record (branch `afs-w7-04-pt-vbn-record`); it is not in this tree and I have not read it, so this record does not rely on it or state its content. The only L3 replay in the tree is run `50340215596` at M3' (`ebh_7_p03_independent_replay/L3_REPLAY_RECORD.md`); the M3 re-pin of the replay is on branch `afs-w7-02-ebh7-repin` (see next bullet).
- EBH-7 re-pin to M3: branch `afs-w7-02-ebh7-repin` (commits `84901af81e` re-pin, replay PENDING, and `c18840a622` ARTIFACT_DIGESTS), not merged into this tree. I read its `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md`: TEST_EXECUTION_SHA `026479a8`, disposition NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE, C1 30 PASS + 2 N/A, C2 43/43, C3 99 PASS + 6 N/A, C4 11/11, C5 3/3, FAIL 0. That is the render by the re-pin, not a test I executed on that branch. Companion files changed by the re-pin (all under `docs/project/maintainers/qualification/`): `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md`, `EBH_7_ECAP_CURRENT_HEAD_AUDIT_REPORT.md`, `EBH_7_SHA_LADDER.md`, and in `ebh_7_p03_independent_replay/`: `ARTIFACT_DIGESTS.json`, `B6_EVIDENCE_CONSISTENCY_MATRIX.md`, `EBH_7_CLOSURE_EVIDENCE_AUDIT_MATRIX.md`, `EBH_7_P03_GITHUB_ACTIONS_REPLAY_RECORD.md`, `L3_REPLAY_RECORD.md`, `MANIFEST.json`. `ARCH_FREEZE_SHA_LADDER.md` is not among them.

## Evidence executed at M3

CI (all success at M3, artifacts in `.tmp/proof/w7-05/m3final-ci/`): Regression gate 50853932454, ci full 50854742120, pt_b01 50854163421, pt_b02 50854169213, pt_v03 50854175555, ENT-AUDIT FULL 50854181566, FREEZE 50854187977.

- ENT-AUDIT FREEZE (`ent-freeze/.../enterprise_audit_report.json`): status PASS, exit 0, mode FREEZE, certifying_run true, current_sha `026479a8`, 91 planned / 91 executed / 0 skipped, findings 0. ENT-AUDIT FULL: status PASS, exit 0, certifying_run true, current_sha `026479a8`, findings 0.
- `vbn_domains.v1.json` (both modes): qualification_sha `026479a8`, 31 domains: 25 QUALIFIED, 6 NA_WITH_EVIDENCE, limitations 0.

Local runs at M3 (worktree HEAD `026479a8`, extras `dev-ci` and `dev-ci-rag`, as `enterprise-audit-nightly.yml`):

- `.tmp/session/w7/ev_m3/x_vbn.log`/`.xml` (sha256 of the xml `54cb8092501ca0178a4f6ae0e2ed5401254e446ee71f8168680123b74f14c098`): 12 passed, 0 skipped, the 12 ENT VBN acceptance modules (`test_ent_a_ent_a_vbn_01..03`, `test_ent_a_vbn_contract_leakage`, `_core_hardcoding`, `_inventory_drift`, `_obs_ops_coupling`, `_reachability`, `_replaceability_matrix`, `_shadow_selection`, `_silent_fallback`, `_sqlite_effective`).
- `.tmp/session/w7-10/ebh5.log` (sha256 `97279d4ba6765ad46e4ec36310abc26e9a23e1471d663d59d3ab238872fd3324`): `test_ebh_5_reachability_gates.py`, `test_ebh_5_behavioral_proofs.py`, `test_ebh_5_behavioral_package_c.py`: 74 passed, 0 skipped, exit 0. A first attempt without the extras failed (duckdb missing, the same environment failure W7-04 recorded at M3'); it is superseded.
- `.tmp/session/w7-10/f10.log` (sha256 `a93e6f8d8283b5768c3bbca69a7a2c06c2a59c5b590e8c129030f64fff5544d5`): `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py`: 3 passed (`test_b6_f11_dossier_replay_profile_current`, `test_b6_f11_traceability_effective_sha_roles`, `test_b6_f11_handoff_links_resolve`), 2 FAILED: `test_b6_f10_normative_certification_computed` (message: "EBH-7 B6-F10 BLOCKED / EXACT MISSING OBLIGATIONS: C1-FAMILY-ID-IDENTITY ... executed tree differs from TEST_EXECUTION_SHA: .claude/settings.json, .cursor/rules/intergrax-core.mdc, AGENTS.override.md ...") and `test_b6_f10_matrix_markdown_matches_generated` (the committed matrix says "NORMATIVELY QUALIFIED", the matrix generated at M3 says "BLOCKED"). The failure reason is the tree identity against the M3' pin in the MANIFEST of this tree, which the re-pin branch changes (its matrix is bound to M3 and shows C1 PASS and C4 PASS 11/11, see above). So these two failures show that the tree as it stands cannot close D-0568; they do not show that the re-pin fails. D-0568 closes on the re-pin merged, the F10 test green at M3 and the independent review.
- The same `.tmp/session/w7/ev_m3/` set also holds the EDER and counter runs: `eder_0` 87 passed 1 skipped, `eder_1` 57 passed, `eder_2` 121 passed, `x_qualification_ebh_6` 8 passed, `eder_counters.log` (`freeze_ready` false, UNDISPOSED 6, partial 7). The one skipped case (`test_evol_x_b6_local_custody_guards.py:58`, R2 session report not present locally) is not evidence and is not cited.

The `.tmp` logs are not in Git. They must be copied into a preserved location before a register row cites them (as `AFS_W7_04_evidence/` was for M3').

## EDER-D-0010 (FIND-VBN-PARTIAL, FRZ-RPL-01..04, BLOCKER)

Condition quoted: "Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 (W204:93,122); closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA." `needs_independent_audit` = yes; `independent_audit_ref` is a BOUND placeholder with verdict PENDING_FREEZE_AUDIT and `re_audit_on_freeze_sha=true`.

Evidence at M3: the replays of the M3' verdict, repeated at M3 and green: EBH-5 reachability/behavioral 74 passed; ENT VBN semantic 12/12; ENT FREEZE 91/91 with 0 findings; 31 domains (25 QUALIFIED, 6 N/A with evidence) as at M3'.

Conclusion: the replays are present. The M3' verdict in this tree does not bind M3 (its own `re_audit_on_freeze_sha=true`); the independent VBN verdict at M3 that is being committed as the AFS-W7-04 record is the missing element and is not in this tree. Closable when that record is committed with auditor and SHA, records PASS for 2.1-2.7 at M3 and the independent review accepts it. Then the row closes with `independent_audit_ref` = that verdict, `independent_audit_binding` updated (see register edits), and the gap register row FIND-VBN-PARTIAL updated (see register edits). I do not propose closing it on the M3' verdict alone.

## EDER-D-0218 (T-B7-VBN-INDEPENDENT-ACCEPT, LOW)

Condition quoted: "Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA." `needs_independent_audit` = yes.

Evidence at M3: as for D-0010 (the same replay set).

Conclusion: the condition is about an independent verdict at FREEZE_CERTIFICATION_SHA. `ARCH_FREEZE_SHA_LADDER.md` in this tree still names M3', not M3, so the ladder must record the M3 pin or the verdict must state which SHA it re-verifies. Closable on the same terms as D-0010: on the M3 VBN verdict being committed as the AFS-W7-04 record and accepted by the independent review. Not closable on the executed evidence alone.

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

Evidence at M3: none that is an independent B6 re-execution including the replay dispatch. The CI runs at M3 are not the L3 replay and no independent party re-executed the suite at M3. The independent B6 audit on file (`w6_audits/AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME.md`) is PASS WITH CONDITIONS at M3'; its auditor had read-only tools and read the replay log and files without re-executing the suite (the row's own text: the auditor did not fully re-execute the suite), so a repeat of that audit at M3 would not meet this condition. The row needs an auditor who re-executes the suite at M3, including the replay dispatch.

Conclusion: NOT MET. Missing: the L3 replay at M3 (see D-0567) and an independent B6 audit at M3 that re-executes the suite, recording the verdict as `independent_audit_ref`. No closing proposed.

## EDER-D-0571 (98 product commits after the accepted pin, LOW)

Condition quoted: "Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10."

Evidence at M3: the pin that would absorb the commits is M3, but it is not recorded as a pin in MANIFEST or the ladder, and no re-pinned replay exists at M3.

Conclusion: NOT MET. Missing: the same re-pin and the L3 replay at M3 (D-0567), then the product-commit count recomputed against the new pin and written in the closure evidence. No closing proposed.

## EDER-D-0024 (partial marker only)

Governing ruling: OD-AF-40 group 1 (EDER-D-0023 EXCEPTION_ACCEPTED, 2026-12-21). The earlier delegated ruling `OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md` l.28 only says that D-0024 follows D-0023 and is cited as history, not as the ruling; it reads: "Superseded row whose partial basis is the DG-001 status that D-0023 carries | Follows D-0023; decide it there, then the marker is cleared". Applied by the review's instruction: D-0023 is an accepted limitation under OD-AF-40, not a pass, the row stays SUPERSEDED and its closure_condition is not claimed met. The inventory line read `"partial": true`, basis "DIAGNOSTIC_GAP_LEDGER.md@77c245cd...: DG-001 Status is PARTIALLY ADDRESSED / ROOT CAUSE LOCALIZED".

Evidence: OD-AF-40 group 1 rules EDER-D-0023 EXCEPTION_ACCEPTED (limitation of DG-001 recorded; review trigger AFS-W7-17 typed-diagnostic test); the register row of D-0023 already carries lifecycle EXCEPTION_ACCEPTED with that record and `partial_inventory.jsonl` has no `partial: true` line for D-0023. The D-0024 register row stays SUPERSEDED with its `closure_evidence` (P30 record), unchanged.

Conclusion: the condition for clearing the marker is met (D-0023 is decided). This is a recorded limitation, not a pass: the new basis must say so.

## What this means for `eder_freeze_counters.py --check`

Only the D-0024 marker can be cleared now. Four rows (D-0567, D-0568, D-0569, D-0571) cannot close honestly at M3 and D-0010 and D-0218 close only on an independent verdict at M3. The counters therefore cannot exit 0 from this step: after the edits below the best case is UNDISPOSED 4 and partial 4 (D-0567, D-0568, D-0569, D-0571) if the reviewer confirms D-0010 and D-0218 and D-0024 is cleared; without that verdict UNDISPOSED stays 6 and partial 6. To reach 0 the missing chain, all inside `qualification/`, is: (1) merge the EBH-7 re-pin of branch `afs-w7-02-ebh7-repin` (MANIFEST, matrix and the other companion files listed above) and record the M3 pin in `ARCH_FREEZE_SHA_LADDER.md`, (2) dispatch the L3 replay at M3 (no file change), (3) run the F10 test at M3 against the merged re-pin (C1 and C4 PASS; the re-pin matrix already reads C4 11/11), (4) independent B6 audit at M3 re-executing the suite, (5) then close D-0567, D-0568, D-0569, D-0571. No edit outside `qualification/` is needed. The register and test files are frozen after M3 (I-2 of `AFS_W7_04_PT_VBN_VERDICT_RECORD.md`), but these register, MANIFEST, matrix and ladder files are under `qualification/` and are not the held code paths; whether the freeze allows these edits is for the reviewer to confirm.

## Register edits (item 1 applied in the second commit of this branch; items 2 to 4 not applied, they wait for the independent review)

1. APPLIED. `partial_inventory.jsonl`, EDER-D-0024 (the register has no partial field; the register row got only the text correction of "open" in its `closure_evidence`, with `closure_condition`, `closed_by`, `reviewed_by` and the SUPERSEDED state unchanged; the test `test_eder_p30_operator_register.py` pins that field to the P30 text, so the triple B / EDER-D-0024 / closure_evidence is listed in `eder_triage/EDER_P30_EDITS_SUPERSEDED_BY_P67.json` with a note that it is an AFS-W7-10 re-set): `"partial": false`, basis "OD-AF-40 (2026-12-21) rules EDER-D-0023 EXCEPTION_ACCEPTED (recorded limitation of DG-001, not a pass); EDER-D-0024 follows D-0023 per OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md l.28". Register row D-0024 unchanged.
2. Only if the independent M3 VBN verdict (the AFS-W7-04 record) is committed with PASS for the VBN replay (2.1-2.7), for EDER-D-0010 and EDER-D-0218 in `register.jsonl`: `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closure_evidence` = this record plus the preserved copies of `x_vbn`, `ebh5.log`, ENT FREEZE/FULL artifacts (digests above) plus the reviewer's verdict path, `closed_at_sha` = M3 `026479a835588a281517cf302e390e6770b725bc`, `independent_audit_binding` updated to the M3 verdict (audit node PT-VBN, existing_audit_ref = the AFS-W7-04 M3 record, verdict PASS at M3, `re_audit_required_on_freeze_sha` satisfied), the canonical-source update of the gap register `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` row FIND-VBN-PARTIAL (l.24 status and l.66 closing text: independent acceptance at M3 recorded) as a companion edit in the same PR, `closed_by` = "AFS-W7-10 implementer session (this record)", `reviewed_by` = the reviewer identity as the review record states it (different from `closed_by`), `independent_audit_ref` = the verdict reference for both rows. Matching `partial_inventory.jsonl` lines: `partial` false with the closure record as basis.
3. EDER-D-0567, D-0568, D-0569, D-0571: no edit. After the chain in the previous section, the same field set; D-0569 also needs `independent_audit_ref`.
4. `register.jsonl` line count and any pin of the row set (row pin test) are unchanged because no row is added.

## EDER-D-0070 (OD-HIST03-B, PROD-Q P2-C HTTP admission, lifecycle EXCEPTION_ACCEPTED)

Added on the review's instruction. Condition quoted: "Keep with update: P2-C HTTP admission tests pass at an exact SHA with the log or JUnit committed (green at HEAD, 7 passed, log not yet committed), and the OD-HIST03-B ruling on the dependent PRD/SEC/REL rows is recorded; independent audit confirms." `needs_independent_audit` = yes. OD-AF-41 ruling 3 states the same path for FRZ-PRD-07 and does not close the row.

Evidence at M3: `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`, 7 cases, all passed, none skipped, in `.tmp/session/w7/ev_m3/prod_q_0.xml` (233 passed in the run, sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e`): `test_p2c_g00_qualification_baseline_ancestor`, `test_p2c_01_positive_http_admission_continuity`, `test_p2c_02_admission_deny_prevents_inner_execution`, `test_p2c_03_release_after_successful_execution`, `test_p2c_04_release_after_inner_execution_failure`, `test_p2c_05_identity_and_scope_continuity`, `test_p2c_06_request_tenant_mismatch_skips_execution_seam`. The run sha is `026479a8` (`runs.txt`).

Conclusion: the test part is met by execution at M3, but the JUnit is not committed or bound to M3 in Git, no independent audit exists, and the row is not one of the six the Operator left for this step. Path: (1) commit the JUnit (or a log) for those 7 cases under `qualification/` with the M3 SHA and digest; (2) the OD-HIST03-B ruling is recorded by OD-AF-41 ruling 3; (3) an independent audit confirms; (4) then a register edit with `closed_at_sha` M3. Per the review, no other row is closed now; D-0070 stays as it is.

## Update after the L3 replay at M3 (EDER-D-0567, D-0568, D-0571)

Development now holds the L3 replay record at M3 (PR #2277, merge `dc4d4faeca772520fb09c9c4550aa36491a34499`). This branch merged it (`67c12734ab`). The earlier "NOT MET" conclusions for these three rows above are superseded by the facts below; D-0010, D-0218, D-0569 and D-0070 are not touched.

Committed evidence, all under `arch_freeze_program/w7_records/AFS_W7_10_evidence/` (copied from `.tmp/proof/w7-02/l3-50872814980/ebh7-p03-l3-026479a8.../` and from the local F10 run at the merged tree; sha256 of the committed bytes):

| file | sha256 |
|---|---|
| l3_50872814980_meta.txt | 2e44f7b5395afaa1868f6746e23e38f627c3cadf71a7b302e6d6b8c4eddf97e4 |
| l3_50872814980_junit-summary.json | dba51ff22363bb5665c104097811e0fb6c9b5780259072ab71238c7af5282eb1 |
| l3_50872814980_junit.xml | cfb36fda800c988afaa39c9637259b11dea16224cf63091873407fc0d7ac71c0 |
| l3_50872814980_pytest.log | f233968be420234b4b8535f9fd369eafd082ace642c614aefdac4402ecdd2d12 |
| l3_50872814980_skip-disposition.json | b8f431b47fdf64f508862ad99eede8fc1e662cc2b4ae7b76eb9331ccee3d310a |
| l3_50872814980_f10-attestation.json | 3313775cb4aaf51951882e5d5e367da733c5568ab96fdf8e5476671edb3e7fea |
| l3_50872814980_executable-identity.txt | 0ab1e3fe24bae2597551f838da18d2795cd00058ece592abd46a60c60b5a3e8f |
| f10_test_at_m3.log | 3c04c00dfd2de13ba86f7bfb64472bdc7642412f04948cd91c79d749aea95db2 |
| f10_test_at_m3.xml | 96c2afe211edba7ec422238eb2c8c8684c6decbf5b42e403cbed1df9bf075744 |

What I opened: `meta.txt` (run 50872814980, test_execution_sha = evidence_publication_sha = `026479a8`, replay head `4b1d8d91`, pytest_exit_code 0, junit 766 tests / 757 passed / 0 failed / 0 errors / 9 skipped, skip_disposition PASS with 9 records, `qualification_status=COMPLETED_PASS`); `pytest.log` ("757 passed, 9 skipped"); `executable-identity.txt` (`executable_tree_identity=PASS`, 9 allowlisted docs paths, `RESULT=PASS`); `f10-attestation.json` (computed disposition NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE). The 9 skips are ACCEPTED_NA by the skip register, not evidence.

### EDER-D-0567

Condition: "The final pin replay (AFS-W6-11) passes and MANIFEST current TEST_EXECUTION_SHA equals the replayed pin; last_replay is FAILED_NOT_B6_PASS at HEAD." Met on the facts: the replay at M3 passed (above) and `MANIFEST.json` at the merged tree has TEST_EXECUTION_SHA = EVIDENCE_PUBLICATION_SHA = `026479a835588a281517cf302e390e6770b725bc`; `last_replay` is no longer present, so it no longer reads FAILED_NOT_B6_PASS.

### EDER-D-0568

Condition: "F10 normative matrix recomputed at the freeze pin (render AFS-W5-06) with C1 and C4 PASS; verified at AFS-W7-10." Met on the facts: `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` is bound to `026479a8` with C1 30 PASS + 2 N/A and C4 11/11 (C1 to C5 all PASS); the replay's F10 attestation agrees; and I ran `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py` at the merged tree (product tree = M3): 5 passed, 0 skipped (`f10_test_at_m3.log`), including `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated`, which failed before the re-pin.

### EDER-D-0571

Condition: "Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10." Met on the facts: the pin is M3 and the replay at it is recorded. Recomputed with `git rev-list --count <range> -- intergrax agents applications`: accepted pin `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` to M3: 914 commits touching product paths (775 without merge commits), all absorbed by the pin; M3 to the merged tree: 0 product commits (12 commits, all outside those paths; `git diff --name-only M3 HEAD` over product, scripts, tests, testing_support and prompts paths is empty). The register title's "98" has no recorded definition and I could not reproduce it; the count above is my stated definition.

### Why none of the three is closed here

The coordinator asked me to close a row only if a real review covers it and to quote it. I found no such review. The text of the settlement record l.58 ("rows close by a follow-up register edit after the replay") is the implementer's own proposal, not a review; the independent review relayed for this record found errors in it and accepted only the D-0024 change; it did not judge these rows. The L3 replay record itself says "independent B6 audit PENDING". The settlement record rule is that `reviewed_by` names the concrete independent record that verified the closure, and a row without such a record is not closed. So D-0567, D-0568 and D-0571 stay open and their conditions are met on the facts.

Register edit to apply when a review record exists, for each of the three rows: `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closure_evidence` = this section plus the files above, `closed_at_sha` = `026479a835588a281517cf302e390e6770b725bc`, `closed_by` = AFS-W7-10 implementer session (this record), `reviewed_by` = the concrete independent review record (not written by me), and the matching `partial_inventory.jsonl` lines `partial` false with this record as basis.

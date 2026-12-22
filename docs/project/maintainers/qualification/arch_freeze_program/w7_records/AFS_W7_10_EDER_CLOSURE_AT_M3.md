# AFS-W7-10 EDER closing proposal at M3 (six rows and the D-0024 partial marker)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).

**Status (2026-12-21, after the independent reviews):** D-0567, D-0568, D-0571 (first review) and D-0010, D-0218 (second review) and D-0070 (independent audit) are closed in the register as the reviews and the audit allow (sections "Closure applied", "Closures of D-0010 and D-0218 applied" and "EDER-D-0070"). D-0569 and every other EXCEPTION_ACCEPTED row are untouched. This record is not a verdict; the verdicts are in `arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_CLOSURE_REVIEW_AT_M3.md` and `.../EDER_D0010_D0218_REVIEW.md` (with `.../EDER_D0010_D0218_REVIEW_CONFIRMATION.md`) and, for D-0070, `.../EDER_D0070_AUDIT.md`, all committed unchanged as evidence. The first review was run without changes to tracked files, with a dry run in a scratch worktree outside the repository. Publication of this record is not evidence.

## Subject

M3 = `026479a835588a281517cf302e390e6770b725bc` (ratified by the Operator, chat 2026-12-21T18:07:33Z). The rows are the six that OD-AF-40 group 4 left open (`operator_decisions/OD-AF-40-W7-EDER-ROW-RULINGS-OPTION-A-2026-12-21.md`, "Rows left for the M3^5 certifying run"), plus the partial marker of EDER-D-0024 and, from the review of this record, EDER-D-0070. Rulings read: OD-AF-40 and OD-AF-41. OD-AF-41 ruling 3 (l.19) rules on FRZ-PRD-07 / EDER-D-0070 (OD-HIST03-B): the item closes when the P2-C HTTP admission test passes at M3 with a committed log or JUnit, plus an independent audit; the ruling does not close the row. Correction: the first version of this record said OD-AF-41 names none of these rows; that was untrue.

Two facts that frame every section:

- Historical, superseded by development: at the time of the first proposal the ladder and MANIFEST still pinned M3'. On development now `ARCH_FREEZE_SHA_LADDER.md` locks FREEZE_CERTIFICATION_SHA = M3 (lock commit `e6708ab76c`, OD-AF-46), the MANIFEST pins `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` = M3, and the re-pin and the L3 replay at M3 are recorded (PR 2277). The product delta M3' to M3 is 48 files under `intergrax/`, `agents/`, `applications/`.
- The M3 VBN verdict record is on development (`w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md`, PR 2279); I read it for this update.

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

## EDER-D-0010 (FIND-VBN-PARTIAL, FRZ-RPL-01..04, BLOCKER): CLOSED in the register

Condition quoted: "Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 (W204:93,122); closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA." `needs_independent_audit` = yes; before closure `independent_audit_ref` was a BOUND placeholder (PENDING_FREEZE_AUDIT, `re_audit_on_freeze_sha=true`); the binding is unchanged.

Evidence: `w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md` (on development) states the independent verdict at M3: 7/7 PASS for 2.1-2.7 and the SQLite annex PASS scoped by OD-AF-26, with the pt_v03 digests. The record now names the auditor and the dossier and record authors (section "Independent auditor", added in this branch: auditor agent `a82d388d1645469e7`, type `igx-reviewer`, read-only, no shell, dispatched 2026-12-21T18:12:15Z; dossier author `a5535b56876d78d6c`; record author `ae55836ae472c901e`; the auditor wrote neither). Nothing more about the auditor is claimed. The independent review (`EDER_CLOSURE_REVIEW_AT_M3.md` section 8) re-checked the inputs: runs 50854175555, 50854742120, 50854181566 and 50854187977 succeeded at M3; the pt_v03 digests equal those in the record; ENT-AUDIT FREEZE and FULL PASS with 0 findings; 86 tests passed with the extras.

Limits the closing text must keep: FRZ-RPL-01..04 stay OPEN in the acceptance matrix by the verdict's own statement and are not promoted; the pt_v03 and full-gate results reached the auditor from the brief; the 48/17/4 concern split and the versioning of the 39 older SQLite rows were not recounted; the SQLite PASS does not cover multi-process use or the 14400 s soak.

Conclusion: MET at M3. The second independent review (`EDER_D0010_D0218_REVIEW.md`) judged this row CLOSABLE WITH CORRECTIONS C1 to C6; C2 to C6 are applied and C1 (the binding object) is not applied (section "Closures of D-0010 and D-0218 applied"). The auditor wrote neither the dossier nor the record; no Operator ruling on independence exists; distinctness from the ECAP-2C and W8 auditors is not shown, and Q2 is not claimed as met.
## EDER-D-0218 (T-B7-VBN-INDEPENDENT-ACCEPT, LOW): CLOSED in the register

Condition quoted: "Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA." `needs_independent_audit` = yes; the row has no `independent_audit_ref` and no `independent_audit_binding`.

Evidence: `ARCH_FREEZE_SHA_LADDER.md` on development locks FREEZE_CERTIFICATION_SHA = M3 (OD-AF-46). The M3 verdict record (see D-0010) records PASS for 2.1-2.7 at that SHA. The earlier statement of this record that the ladder still names M3' is withdrawn (review section 9).

Conclusion: MET at M3 (literal condition). Closed on the second review, corrections C2, C4 and C6 applied; C1 (binding) not applied.
## EDER-D-0567 (MANIFEST re-pinned to 146e7acf, replay PENDING, MEDIUM): CLOSED in the register

Condition quoted: "The final pin replay (AFS-W6-11) passes and MANIFEST current TEST_EXECUTION_SHA equals the replayed pin; last_replay is FAILED_NOT_B6_PASS at HEAD."

Evidence at M3: run 50872814980 (`workflow_dispatch`, profile `ebh7_p3_l3`, conclusion success): 766 tests, 757 passed, 0 failed, 0 errors, 9 skipped (all registered ACCEPTED_NA), `executable_tree_identity=PASS`. `MANIFEST.json` has `TEST_EXECUTION_SHA` = `EVIDENCE_PUBLICATION_SHA` = `026479a8`, and `pytest_profile.last_replay` is present and reads PASS (run 50872814980, role `AFS_W7_02_M3_RATIFIED_REPLAY`); the M3' run 50340215596 is kept under `historical_replays`. Files and digests: section "Evidence copied for the register". My earlier sentence that `last_replay` is no longer present was wrong and is withdrawn.

Conclusion: MET. The replay was dispatched under AFS-W7-02, not AFS-W6-11; the row's words name the replay of the final pin, which this is (review section 4). Review verdict: CLOSABLE.
## EDER-D-0568 (F10 normative matrix BLOCKED at the re-pin, MEDIUM): CLOSED in the register

Condition quoted: "Closes on the AFS-W6-11 F10 normative matrix recomputed at the freeze pin (render AFS-W5-06) with C1 and C4 PASS; verified at AFS-W7-10."

Evidence at M3: `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` is bound to `026479a8` with C1 30 PASS + 2 N/A and C4 11/11 (C1 to C5 PASS); the replay's F10 attestation says NORMATIVELY QUALIFIED. I ran `tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py` at the merged tree (product tree = M3): 5 passed, 0 skipped, including `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated`; the reviewer re-ran it: 5 passed, 0 skipped. The title's "C1 2 FAIL, C4 2 FAIL" describes the old re-pin state; no residue remains.

The committed copies `f10_test_at_m3.log` and `f10_test_at_m3.xml` were redacted: the machine host name (the `hostname` attribute of the JUnit root) is now `REDACTED` and the local worktree path in the log's "generated xml file" line is now `<REDACTED-LOCAL-PATH>`. Nothing else was changed; the digests below are of the redacted bytes. Review verdict: CLOSABLE.
## EDER-D-0569 (auditor did not re-execute the suite, GHA run external, LOW, independent audit required)

Condition quoted: "Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10."

Evidence at M3: none that is an independent B6 re-execution including the replay dispatch. The CI runs at M3 are not the L3 replay and no independent party re-executed the suite at M3. The independent B6 audit on file (`w6_audits/AFS_W6_11_B6_AUDIT_VERDICT_M3PRIME.md`) is PASS WITH CONDITIONS at M3'; its auditor had read-only tools and read the replay log and files without re-executing the suite (the row's own text: the auditor did not fully re-execute the suite), so a repeat of that audit at M3 would not meet this condition. The row needs an auditor who re-executes the suite at M3, including the replay dispatch.

Update 2026-12-21: the L3 replay at M3 now exists (run 50872814980, see D-0567), and the review (section 7) judges that a B6 audit verdict under `.tmp` substantively answers the row, but it is not closable yet: the Operator's ruling on the auditor's independence is open, the verdict is not committed as a record with digests, and the auditor did not dispatch the replay itself (the closing text must say so). Conclusion: NOT MET. The row is not touched. Update 2026-12-22: the independence question is ruled (OD-AF-47 ruling 5, `docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`: an AI auditor may be the independent auditor of the B6 audit of the EBH-7 rerun at this M3). The statement that the auditor did not dispatch the replay still applies; this note closes no row. Under OD-AF-48 that M3 is not final: what this record states from it is observed at 026479a8, to be repeated at the new M3.

## EDER-D-0571 (98 product commits after the accepted pin, LOW): CLOSED in the register

Condition quoted: "Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10."

Definition of the count (review section 6): `git rev-list --count <P>..<target> -- intergrax agents applications`, merge commits included, P = `dc18e36d971c93c8f631fbc86f73149d1b81b4d7` (the accepted pin, `INDEPENDENT_ACCEPTANCE_BASELINE_SHA`). The title's 98 is `P..258bbf6a` (the register baseline). Same command: `P..ef4d216c` 902, `P..4ca3faaa` (M3') 902, `P..M3` 914 (775 with `--no-merges`), `M3'..M3` 12 (all non-merge), `M3..origin/development` 0. My earlier statement that 98 could not be reproduced was wrong and is withdrawn.

Evidence: the count at the pin is 914, the product delta after M3 is 0, P is an ancestor of M3, and the re-pinned replay is recorded (D-0567). Absorption by the pin does not mean the commits were independently accepted; that belongs to EDER-D-0569, which stays open. Review verdict: CLOSABLE.
## EDER-D-0024 (partial marker only)

Governing ruling: OD-AF-40 group 1 (EDER-D-0023 EXCEPTION_ACCEPTED, 2026-12-21). The earlier delegated ruling `OPERATOR_DELEGATED_RULINGS_2026-12-15_RESIDUAL.md` l.28 only says that D-0024 follows D-0023 and is cited as history, not as the ruling; it reads: "Superseded row whose partial basis is the DG-001 status that D-0023 carries | Follows D-0023; decide it there, then the marker is cleared". Applied by the review's instruction: D-0023 is an accepted limitation under OD-AF-40, not a pass, the row stays SUPERSEDED and its closure_condition is not claimed met. The inventory line read `"partial": true`, basis "DIAGNOSTIC_GAP_LEDGER.md@77c245cd...: DG-001 Status is PARTIALLY ADDRESSED / ROOT CAUSE LOCALIZED".

Evidence: OD-AF-40 group 1 rules EDER-D-0023 EXCEPTION_ACCEPTED (limitation of DG-001 recorded; review trigger AFS-W7-17 typed-diagnostic test); the register row of D-0023 already carries lifecycle EXCEPTION_ACCEPTED with that record and `partial_inventory.jsonl` has no `partial: true` line for D-0023. The D-0024 register row stays SUPERSEDED. Its `closure_evidence` text was corrected, not left unchanged: the words "(open, same subject...)" now say that D-0023 was ruled EXCEPTION_ACCEPTED on 2026-12-21 as an accepted limitation, not a pass, and an "Amendment AFS-W7-10" sentence follows; `closure_condition`, `closed_by`, `reviewed_by` and `superseded_by` were not changed.

Conclusion: the condition for clearing the marker is met (D-0023 is decided). This is a recorded limitation, not a pass: the new basis must say so.

## What this means for `eder_freeze_counters.py --check`

After the D-0024 marker clearance and the closure of D-0567, D-0568 and D-0571 the counters were UNDISPOSED 3 and partial 3 (D-0010, D-0218, D-0569). With the closure of D-0010 and D-0218 they are UNDISPOSED 1 and partial 1 (D-0569), `freeze_ready` false (the runs are in the final report). Remaining chain: D-0569 needs the Operator's ruling on the B6 auditor's independence, the committed audit record with digests, and the statement that the auditor did not dispatch the replay (review section 7). EDER-D-0070 is EXCEPTION_ACCEPTED, outside the open counters, and still lacks the committed JUnit, the ruling on the dependent rows and an independent audit (review section 10).
## EDER-D-0070 (OD-HIST03-B, PROD-Q P2-C HTTP admission): CLOSED in the register on an independent audit (the paragraphs up to "Closure of D-0070" are the earlier proposal text, kept as history)

Added on the review's instruction. Condition quoted: "Keep with update: P2-C HTTP admission tests pass at an exact SHA with the log or JUnit committed (green at HEAD, 7 passed, log not yet committed), and the OD-HIST03-B ruling on the dependent PRD/SEC/REL rows is recorded; independent audit confirms." `needs_independent_audit` = yes. OD-AF-41 ruling 3 states the same path for FRZ-PRD-07 and does not close the row.

Evidence at M3: `tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py`, 7 cases, all passed, none skipped, in `.tmp/session/w7/ev_m3/prod_q_0.xml` (233 passed in the run, sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e`): `test_p2c_g00_qualification_baseline_ancestor`, `test_p2c_01_positive_http_admission_continuity`, `test_p2c_02_admission_deny_prevents_inner_execution`, `test_p2c_03_release_after_successful_execution`, `test_p2c_04_release_after_inner_execution_failure`, `test_p2c_05_identity_and_scope_continuity`, `test_p2c_06_request_tenant_mismatch_skips_execution_seam`. The run sha is `026479a8` (`runs.txt`).

Conclusion: the test part is met by execution at M3, but the JUnit is not committed or bound to M3 in Git, no independent audit exists, and the row is not one of the six the Operator left for this step. Path: (1) commit the JUnit (or a log) for those 7 cases under `qualification/` with the M3 SHA and digest; (2) the OD-HIST03-B ruling is recorded by OD-AF-41 ruling 3; (3) an independent audit confirms; (4) then a register edit with `closed_at_sha` M3. Per the review, no other row is closed now; D-0070 stays as it is.

### Closure of D-0070

Independent audit: `arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0070_AUDIT.md`, committed unchanged (sha256 `4b44b900859c90965fb5594edc2ceb5a0065d956aa8e37f2eeab9d517be38de0`), verdict CLOSABLE WITH CORRECTIONS (auditor: an independent read-only session; it produced none of the evidence). I checked the report before committing it for host names, user names and absolute local paths: none. Its JUnit is committed as `AFS_W7_10_evidence/EDER_D0070_p2c.xml` with the `hostname` attribute value replaced by `REDACTED` and nothing else changed: original sha256 `18eb5d21e5887762529d6b9f3844c42adb30ee7349b13da6f3b177b308ea1064`, redacted file sha256 `925f7edecf8a91e72de857eca7d7dbed9848bc2d871d71aa0880210e206c5205`. The audit's own run at a clean checkout of M3: 7 passed, exit 0, no skips. The committed M3 shard JUnit `AFS_W7_05_M3_evidence/prod_q_0.xml` (sha256 `907a6059c0fa28bceb4377a0d0d63d1dff0a0a29d532989381c76364905a8d2e`, 233 passed) contains the same 7 cases; its tie to M3 rests on `AFS_W7_05_M3_ROW_CLOSING_RECORD.md` section 1, and the audit's own run is the independent confirmation.

Ruling half of the condition: met only in the narrow reading the audit states. OD-AF-41 ruling 3 (Operator) is the recorded ruling on OD-HIST03-B and sets what closes it; DR-6 of `OPERATOR_DECISION_RECORDS_W0.md` (delegate) is the route. No tracked text rules on FRZ-SEC-04, FRZ-PRD-08 or FRZ-PRD-09 (the finding's own dependent rows) or on any REL row. This closure claims no ruling on them: they and FRZ-PRD-07 stay OPEN under their own conditions, and closing this register row sets no FRZ status and no PASS. The linked rows EDER-F-0197, F-0202 and F-0214 are not touched.

Limits named by the audit: the P2-C file does not exercise two callers of `resolve_skill_execution_pinning_wiring`: the `research_application` factory (`factory.py`, which Q-11 asked to include) and `queue_worker_wiring.py`. The six admission cases patch the inner delegate and the LLM, so they prove admission and wiring, not production-provider behaviour. The audit did not rerun the 233-test shard and did not audit the other P2-C modules.

Register edit (applied in the commit that follows this one): `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closed_at_sha` M3, `closed_by` the AFS-W7-10 application session, `reviewed_by` the audit by path (differs from `closed_by`), `independent_audit_ref` = audit path@commit that adds it, `independent_audit_binding` unchanged (this is a row audit at M3, not the ARCH-FREEZE:W8-PROMOTE-ADM node), `current_head_status` RESOLVED with the JUnit digests added to `current_head_evidence`, the old exception text kept inside `closure_evidence` as history (it still contains `w2_03_final`, which `test_eder_p30_followup_edits.py` requires). `partial_inventory.jsonl` already has `partial: false` for D-0070; no change. The row was outside the open counters, so the counters do not move.

## Evidence copied for the register

Development holds the L3 replay record at M3 (PR 2277). Committed evidence, all under `arch_freeze_program/w7_records/AFS_W7_10_evidence/` (copied from `.tmp/proof/w7-02/l3-50872814980/ebh7-p03-l3-026479a8.../` and from the local F10 run at the merged tree; sha256 of the committed bytes; LF):

| file | sha256 |
|---|---|
| l3_50872814980_meta.txt | 2e44f7b5395afaa1868f6746e23e38f627c3cadf71a7b302e6d6b8c4eddf97e4 |
| l3_50872814980_junit-summary.json | dba51ff22363bb5665c104097811e0fb6c9b5780259072ab71238c7af5282eb1 |
| l3_50872814980_junit.xml | cfb36fda800c988afaa39c9637259b11dea16224cf63091873407fc0d7ac71c0 |
| l3_50872814980_pytest.log | f233968be420234b4b8535f9fd369eafd082ace642c614aefdac4402ecdd2d12 |
| l3_50872814980_skip-disposition.json | b8f431b47fdf64f508862ad99eede8fc1e662cc2b4ae7b76eb9331ccee3d310a |
| l3_50872814980_f10-attestation.json | 3313775cb4aaf51951882e5d5e367da733c5568ab96fdf8e5476671edb3e7fea |
| l3_50872814980_executable-identity.txt | 0ab1e3fe24bae2597551f838da18d2795cd00058ece592abd46a60c60b5a3e8f |
| f10_test_at_m3.log (redacted) | 7962b5ff0d5d050f7a065880def0073a10dc3bb46d12fa8523db360fdc99a985 |
| f10_test_at_m3.xml (redacted) | cb40b5fc0a78a29dd67c533bef81449de3e619fedb59f6f2d18c9977ebffd28e |
| EDER_CLOSURE_REVIEW_AT_M3.md (independent review) | 551c8813b915239e12d20db6555ef0fed8ca78d84726aacf2bae35493bc17357 |

The two F10 copies were redacted (host name and local path removed, nothing else changed); the digests of their unredacted bytes (`3c04c00d...`, `96c2afe2...`) are withdrawn. The `.tmp` logs cited in "Evidence executed at M3" are not in Git; the closed rows cite only the files above.

What I opened: `meta.txt` (run 50872814980, test_execution_sha = evidence_publication_sha = `026479a8`, replay head `4b1d8d91`, pytest_exit_code 0, junit 766 tests / 757 passed / 0 failed / 0 errors / 9 skipped, skip_disposition PASS with 9 records, `qualification_status=COMPLETED_PASS`); `pytest.log` ("757 passed, 9 skipped"); `executable-identity.txt` (`executable_tree_identity=PASS`, 9 allowlisted docs paths, `RESULT=PASS`); `f10-attestation.json` (NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE). The 9 skips are ACCEPTED_NA by the skip register, not evidence.
## Closure applied (D-0567, D-0568, D-0571) and D-0024

1. APPLIED earlier. `partial_inventory.jsonl`, EDER-D-0024: `"partial": false` (OD-AF-40 rules D-0023 EXCEPTION_ACCEPTED as an accepted limitation, not a pass; D-0024 follows it). The register row D-0024 got only the text correction in `closure_evidence`; the triple B / EDER-D-0024 / closure_evidence is listed in `eder_triage/EDER_P30_EDITS_SUPERSEDED_BY_P67.json` as an AFS-W7-10 re-set.
2. APPLIED. `register.jsonl`, rows EDER-D-0567, D-0568, D-0571: `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closed_at_sha` = `026479a835588a281517cf302e390e6770b725bc`, `closed_by` = "AFS-W7-10 implementer application session (agent acc2ae242f84a5679)", `reviewed_by` = the review record `docs/project/maintainers/qualification/arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_CLOSURE_REVIEW_AT_M3.md` (reviewer: agent a2026b04f4ffb9a84, igx-implementer type, read-only, not an author of this proposal), `closure_evidence` = this record's section for the row, the evidence files below and the review, with the commit that carries them. `needs_independent_audit` is "no" for the three rows, so no `independent_audit_ref` is added. `partial_inventory.jsonl`: `partial` false with the closure record as basis.
3. Not applied at that step: D-0010, D-0218 (applied later, below), D-0569, D-0070 (applied on the audit, section "Closure of D-0070") and every other EXCEPTION_ACCEPTED row.
4. The register has 1073 rows before and after; no row is added.

## Closures of D-0010 and D-0218 applied

State shipped in the register (`register.jsonl`, `partial_inventory.jsonl`), on the second independent review (`arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0010_D0218_REVIEW.md`, reviewer agent a2026b04f4ffb9a84, not the auditor, not an author of the proposal; verdicts CLOSABLE WITH CORRECTIONS, C1 to C6). Both rows: `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closed_at_sha` = `026479a835588a281517cf302e390e6770b725bc`, `closed_by` = "AFS-W7-10 implementer application session (agent acc2ae242f84a5679)", `independent_audit_ref` = `arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md@2000d77c189934d12e5a9f42b24d9ed48f21b363` (full repository path in the register), `closure_evidence` with the limits of C4, partial lines false. `reviewed_by` states that the review judged both rows closable, that its correction C1 (binding object) is NOT applied, that the binding keeps its pre-existing state, and that the M3 PT-VBN verdict cited in `independent_audit_ref` is the independent re-audit on the freeze SHA (FREEZE_CERTIFICATION_SHA = M3).

Applied from the review: C2 (the verdict record carries "Source SHA: `026479a8...`"), C3 (record text on comparison by identifier; D-0010 `closure_evidence` wording on the auditor), C4 (limits in both `closure_evidence` texts), C5 (gap register l.24 and l.66: T-B7-VBN-INDEPENDENT-ACCEPT satisfied at M3, the BLOCKER kept until T-B7-PROMOTE-RPL; no status value changes), C6 (the review is cited in `reviewed_by` and committed with the change).

The `independent_audit_ref` was first written as `<record>@026479a8...` (M3). The record was written after M3, so that pin cannot be opened at that revision. It is `<record>@2000d77c189934d12e5a9f42b24d9ed48f21b363`, the commit that holds the record (with its "Source SHA" line and the C3 text), the closing record and the review; M3 stays in `closed_at_sha` and the `closure_evidence`. The reviewer accepted the pin in `arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0010_D0218_REVIEW_CONFIRMATION.md`, committed unchanged. That confirmation also discusses the binding object; it applies to the binding proposal below, which is not shipped.

Other rows with a binding, counted from `register.jsonl` at `9cde277e72`: 127 rows carried `historical_verdict` = PENDING_FREEZE_AUDIT in `independent_audit_binding` (D-0010 was the one PLANNED row; D-0218 had none). Of the 126 others, 58 are CLOSED and 64 are EXCEPTION_ACCEPTED (122 together), and 4 are WITHDRAWN. None of them is changed here. `ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` ECS-S7-07 (l.1096) lists "freeze-SHA re-audits of the debt rows whose `independent_audit_ref` is bound to an ARCH-FREEZE freeze audit (C05)". Nothing more is claimed about those rows.

Confirmation of the shipped state (final register state of both rows, VERDICT: CONFIRMED): `arch_freeze_program/w7_records/AFS_W7_10_evidence/EDER_D0010_D0218_FINAL_STATE_CONFIRMATION.md`, committed unchanged.

### Not applied: binding update proposed for an Operator decision

`independent_audit_binding` is changed only by the Operator (the merge gate refuses any change of it as not agent-recorded). The register keeps the pre-existing state, identical to `9cde277e72`: EDER-D-0010 carries its original BOUND placeholder (`audit_node_id` ARCH-FREEZE:PT-VBN, `audit_campaign` ARCH-FREEZE, `existing_audit_ref` "tbd", `historical_verdict` PENDING_FREEZE_AUDIT, `re_audit_required_on_freeze_sha` true); EDER-D-0218 has no binding key.

Proposal (not in the register): for both rows a binding with `audit_node_id` ARCH-FREEZE:PT-VBN, `audit_campaign` ARCH-FREEZE (kept, not renamed, because the audit belongs to that campaign; the reviewer's C1 asked for another campaign only to change the output of the report-only `enterprise_campaign/ECS-S3-13/derive_audit_refs.py`), `existing_audit_ref` = the record path, `historical_verdict` PASS, `re_audit_required_on_freeze_sha` false (the audit was made at M3 = FREEZE_CERTIFICATION_SHA). Resolver output on that edit, run before it was withdrawn: `FREEZE_BLOCKER` for both rows ("named ARCH-FREEZE audit has no exact revision: ladder rungs  are NOT SET", `settled_in` ECS-S7-07; the detail text is stale, a defect of the report). With the shipped state the resolver reports the placeholder or `REF_WITHOUT_BINDING`.

Open items for the Operator (fields this session may not change, left stale after the closures):
- EDER-D-0010 `independent_audit_binding`: `existing_audit_ref` "tbd", `historical_verdict` PENDING_FREEZE_AUDIT, `re_audit_required_on_freeze_sha` true. EDER-D-0218: no binding.
- EDER-D-0010 `reopen_condition`: still reads "n/a (open); BLOCKER until T-B7-VBN-INDEPENDENT-ACCEPT @ FREEZE_SHA" (the merge gate refuses a rewrite: a changed criterion is the Operator's).
- EDER-D-0070 `residual_risk`: still reads "The green P2-C HTTP admission run has no committed log/JUnit at an exact SHA." The run is now committed as `AFS_W7_10_evidence/EDER_D0070_p2c.xml` (redacted); the field is not agent-recorded.

Expected counters: UNDISPOSED 1 (D-0569), partial 1. Closing D-0070 does not change them (it was ACCEPTED-RESIDUAL, now FIXED: ACCEPTED-RESIDUAL 613, FIXED 264).

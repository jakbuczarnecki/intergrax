# AFS-W7-10 independent review of the EDER closing proposal at M3

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).
Date: 2026-12-21. M3 = `026479a835588a281517cf302e390e6770b725bc` (the certification pin ratified by OD-AF-46).

Reviewer: independent reviewer. I wrote none of the register rows, the proposal or the evidence, I changed no tracked file and I committed nothing. Working copy: branch `afs-w7-10-eder-review` at `f344880eaf17e5c80a925e9f975ccba46e4e1ec4` (the implementer's proposal, `w7_records/AFS_W7_10_EDER_CLOSURE_AT_M3.md` and `w7_records/AFS_W7_10_evidence/`). That branch is behind `origin/development` (`ffc5442399`). A throw-away worktree outside the repository was used for the dry run in section 2 and is not part of the record.

## 0. Results

| Row | Verdict |
|---|---|
| EDER-D-0567 | CLOSABLE (one correction to the proposal text) |
| EDER-D-0568 | CLOSABLE (one correction to the evidence copy) |
| EDER-D-0571 | CLOSABLE (the definition of the count must be corrected) |
| EDER-D-0569 | NOT CLOSABLE yet (acceptance of the B6 audit and a committed record are missing) |
| EDER-D-0010 | NOT CLOSABLE yet (M3 VBN verdict not on development, auditor not named) |
| EDER-D-0218 | NOT CLOSABLE yet (M3 VBN verdict not on development, no `independent_audit_ref`) |
| EDER-D-0070 | NOT CLOSABLE; not an open-counter row (section 10) |

## 1. Which rows are UNDISPOSED and which are partial

Commands: `uv run --no-sync python -m scripts.qualification.eder_freeze_counters` at the proposal branch, and a direct read of `register.jsonl` and `partial_inventory.jsonl`.

- UNDISPOSED = 6: EDER-D-0010 (PLANNED / DOC_PATCH_PENDING), EDER-D-0218 (PLANNED / CURRENCY_UNVERIFIED), EDER-D-0567, D-0568, D-0569, D-0571 (all TRIAGED / TRIAGE_PENDING). `freeze_ready` is false.
- Partial = 6 on the proposal branch: the same six rows. On `origin/development` it is 7, because EDER-D-0024 is still `partial: true` there. The proposal clears that marker (basis: OD-AF-40 rules EDER-D-0023 EXCEPTION_ACCEPTED; D-0024 follows D-0023). I read the basis text and the diff: it is acceptable as a recorded limitation, not a pass, and the register row of D-0024 stays SUPERSEDED. The tests that pin the P30 text pass with it (section 2).
- EDER-D-0070 is neither UNDISPOSED nor partial. Its row is EXCEPTION_ACCEPTED (counted ACCEPTED-RESIDUAL, 614 rows in that class) and its inventory line says `partial: false`. It is a seventh row to look at only because its own condition still names evidence that is not committed.

## 2. Validator and schema rules for the closing fields

Read: `docs/project/maintainers/qualification/enterprise_debt_register/register_schema.json`, `scripts/governance/check_enterprise_debt_register.py`.

- Lifecycle CLOSED, EXCEPTION_ACCEPTED, SUPERSEDED or WITHDRAWN requires `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by`.
- For lifecycle CLOSED, `reviewed_by` must differ from `closed_by` (checker, `_check_closure_and_owner`).
- Lifecycle CLOSED with `needs_independent_audit` = "yes" requires `independent_audit_ref`. D-0010, D-0218 and D-0569 say "yes"; D-0567, D-0568 and D-0571 say "no" (so they need no audit ref, which matches the proposal). D-0010 carries a BOUND placeholder (verdict PENDING_FREEZE_AUDIT). D-0218 and D-0569 carry no `independent_audit_ref` and no `independent_audit_binding` at all; their closing edit must add both.
- Precedent for the two fields: closed rows use `closed_by` = the applying session and `reviewed_by` = a concrete independent record (`eder_triage/EDER_SETTLEMENT_RECORD_AFS_W7_10.md` l.13: a row without such a record is not closed).

Own dry run (scratch worktree at the proposal commit, nothing committed): D-0567, D-0568 and D-0571 set to CLOSED / CLOSED_VERIFIED with `closed_at_sha` = M3, `closed_by` "AFS-W7-10 implementer session", a different `reviewed_by` string, placeholder `closure_evidence`, and `partial: false` in the inventory. Results:

- `uv run --no-sync python -m scripts.governance.check_enterprise_debt_register`: OK.
- `scripts.qualification.eder_freeze_counters`: UNDISPOSED 6 -> 3, partial 6 -> 3, FIXED 258 -> 261, `freeze_ready` false (D-0010, D-0218, D-0569 remain).
- Tests: `tests/unit/governance/test_check_enterprise_debt_register.py`, `test_ecs_s3_15_disposition.py`, `test_ecs_s3_13_audit_refs.py`, `test_eder_freeze_counters.py`, `tests/unit/qualification/test_eder_p27_register_edits.py`, `test_ec_register_triage.py`, `test_eder_p30_operator_register.py`: 119 passed. The row pin tests accept a later closure of these rows.
- The proposed field values for these three rows are therefore valid. The row count stays 1073, so no reconciliation change is needed.

## 3. Evidence checks that apply to several rows

All run by me at M3 or against the artifacts of M3.

1. Product tree. `git diff --name-only 026479a8 origin/development -- intergrax agents applications scripts tests testing_support prompts` is empty, and `git diff --quiet 026479a8 HEAD -- tests intergrax agents applications scripts` exits 0 at the proposal tree. The M3 tree id is `a3487483837c9bbbac4b5aabcacaf42b5dbca9ac`, as in OD-AF-46. G2 `a07699795568a1778e1e7a49528eaccc4d3ee721` is an ancestor of M3 and `git diff --quiet G2 M3 -- intergrax agents applications scripts .github pyproject.toml uv.lock` exits 0.
2. L3 replay, GitHub run 50872814980. `gh run view`: conclusion success, event workflow_dispatch, headSha `4b1d8d912ffdc69bf80f1b7966f51dd38ced9d3b`, job `ebh7-p03-l3-qualification` success. Artifact `ebh7-p03-l3-026479a835588a281517cf302e390e6770b725bc`, digest `sha256:4db7c408464169bfdb71120a61383c3e6b2e57876368dec3eb1b9f686b617715`, not expired (`gh api` read of the run's artifacts); it equals the digest in `MANIFEST.json`. The seven proof files under `.tmp/proof/w7-02/l3-50872814980/` have sha256 values identical to the committed copies in `w7_records/AFS_W7_10_evidence/` (meta, junit-summary, junit.xml, pytest.log, skip-disposition, f10-attestation, executable-identity). I parsed `junit.xml` myself: 766 testcases, 0 failures, 0 errors, 9 skipped; the 9 skipped ids are the 9 recorded dispositions (`skip-disposition.json`: status PASS, 0 unregistered). `meta.txt`: test_execution_sha = evidence_publication_sha = M3, pytest exit 0, `qualification_status=COMPLETED_PASS`. `executable-identity.txt`: RESULT=PASS with 9 allow-listed documentation paths.
3. MANIFEST at the proposal tree (the same as on development for these files): `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` = M3. `pytest_profile.last_replay` = status PASS, role `AFS_W7_02_M3_RATIFIED_REPLAY`, run 50872814980, replay checkout `4b1d8d91`. The M3' run 50340215596 is kept under `historical_replays`.
4. F10 test, my run at the proposal tree (executable paths equal M3): `uv run --no-sync python -m pytest tests/qualification/ebh_7/test_ebh_7_b6_f10_f11_corrective_gates.py -q -rs -p no:randomly -o cache_dir=.tmp/pc` gives 5 passed, 0 skipped (120 s). It includes `test_b6_f10_normative_certification_computed` and `test_b6_f10_matrix_markdown_matches_generated`.

## 4. EDER-D-0567: CLOSABLE

Condition (register): "The final pin replay (AFS-W6-11) passes and MANIFEST current TEST_EXECUTION_SHA equals the replayed pin; last_replay is FAILED_NOT_B6_PASS at HEAD." Source finding: EQOA-A7-034 (limitation of EBH-7). `needs_independent_audit` = no.

Evidence opened: `ebh_7_p03_independent_replay/MANIFEST.json`, `L3_REPLAY_RECORD.md`, run 50872814980 and its artifact (section 3, items 2 and 3).
Own check: the replay passed (766 tests, 757 passed, 9 skipped and registered, 0 failed). MANIFEST `TEST_EXECUTION_SHA` = `026479a8` = `test_execution_sha` of the replayed run, and that is the ratified final pin. The clause "last_replay is FAILED_NOT_B6_PASS" described the old state; it is now PASS.
Remark on wording: the replay was dispatched under AFS-W7-02, not AFS-W6-11. The row's words "final pin replay (AFS-W6-11)" name the replay of the final pin, which this is. I judge the condition met.

Correction to the proposal: the section "EDER-D-0567" says that `last_replay` "is no longer present". That is wrong: `pytest_profile.last_replay` is present with status PASS (section 3, item 3). Replace the sentence by that fact.

## 5. EDER-D-0568: CLOSABLE

Condition: "Closes on the AFS-W6-11 F10 normative matrix recomputed at the freeze pin (render AFS-W5-06) with C1 and C4 PASS; verified at AFS-W7-10."
Evidence opened: `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md` (TEST_EXECUTION_SHA M3; C1 32 rows = 30 PASS + 2 N/A_WITH_EVIDENCE; C4 11 PASS; disposition NORMATIVELY QUALIFIED / READY FOR INDEPENDENT B6 ACCEPTANCE), the replay's `f10-attestation.json` (same disposition), `AFS_W7_10_evidence/f10_test_at_m3.log` and `.xml`.
Own check: the generated-versus-committed matrix test and the certification test pass at M3 (section 3, item 4), so the matrix is recomputed at the pin and C1 and C4 are PASS. The row title ("C1 2 FAIL, C4 2 FAIL") describes the state at the old re-pin; no residue remains.

Correction: `AFS_W7_10_evidence/f10_test_at_m3.xml` contains the `hostname` attribute of the local machine and the log names a local worktree path. Neither belongs in a committed record. Strip them before commit (or cite only my run in section 3) and update the digest table of the proposal if the bytes change.

## 6. EDER-D-0571: CLOSABLE, with a corrected definition

Condition: "Closes when the AFS-W6-11 final pin absorbs the later product commits, the re-pinned replay is recorded and the commit count is recomputed at the pin; verified at AFS-W7-10." Source: limitation A2-LIM-0460 of EBH-7 ("98 product commits after the accepted pin"). `needs_independent_audit` = no.

The title's "98" can be reproduced. The proposal says it cannot. Own recomputation (accepted pin P = `dc18e36d971c93c8f631fbc86f73149d1b81b4d7`, the `INDEPENDENT_ACCEPTANCE_BASELINE_SHA`):

| Command | Result |
|---|---|
| `git rev-list --count P..258bbf6a -- intergrax agents applications` (the register baseline) | 98 |
| same, `P..ef4d216c` (register head at triage) | 902 |
| same, `P..4ca3faaa` (M3') | 902 |
| same, `P..M3` | 914 |
| same with `--no-merges`, `P..M3` | 775 |
| same, `M3'..M3` | 12 (all non-merge) |
| same, `M3..origin/development` | 0 |

So the definition behind "98" is: the number of commits, merge commits included, reachable from the target and not from the accepted pin, that touch `intergrax`, `agents` or `applications`, counted at the register baseline `258bbf6a`. It is the same command the implementer used for 914 at M3. The number 914 is right. The statement "I could not reproduce 98" is incorrect and must be replaced by this definition and the relation 98 (baseline) -> 914 (M3). P is an ancestor of M3, so the pin contains the accepted pin and absorbs those commits.

Answer to the row: the count is recomputed at the pin (914), the product delta after M3 is 0, and the re-pinned replay is recorded (section 3, item 2). The row does not require independent acceptance of those commits; that belongs to D-0569. The closing text should say so, so that "absorbed" is not read as "independently accepted".

## 7. EDER-D-0569: NOT CLOSABLE yet

Condition: "Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10." `needs_independent_audit` = yes; the row has no `independent_audit_ref`.

Evidence opened: `.tmp/proof/w7-02/b6-m3/B6_AUDIT_VERDICT.md` (verdict PASS at M3, judged at development `dc4d4faeca`) and its proof files.
Own checks of the audit's claims (not a repeat of its nine-minute full run): the run, the artifact digest, the G2/M3 product identity and the M3 tree id (section 3). `known_red_register.v1.json` has 57 rows: 38 FIX/FIXED, 8 PROVEN-ENV, 5 PENDING-ENV, 6 OUT, no open FIX; this equals the audit's section 5. The subsets I ran (F10 test 5 passed; EBH-5 plus ENT VBN 86 passed; P2-C 7 passed) agree with the audit's local re-execution (757 passed, 9 skipped, JUnit compared id by id with the workflow run).
Substantively the audit answers the row. Still needed:

1. The Operator ruling on the auditor's independence (the order states it is open). Until then the verdict is not an accepted independent audit and the row must not cite it as `independent_audit_ref`.
2. The verdict exists only under `.tmp`. It has to be committed as a record, with the digests of its proof files, so the register can cite a repository path and SHA.
3. "Incl. replay dispatch": the auditor did not dispatch the replay. It verified run 50872814980 by `gh` reads and the artifact digest and re-executed the suite locally. The closing text must say that, or the Operator accepts it, because the row's words could be read as requiring the auditor's own dispatch.
4. Then the register edit: add `independent_audit_ref` and `independent_audit_binding` (both absent now), CLOSED / CLOSED_VERIFIED, `closed_at_sha` M3, `closed_by` the closing session, `reviewed_by` the audit record (a different string), inventory `partial: false`.

## 8. EDER-D-0010: NOT CLOSABLE yet

Condition: "Closes only when AFS-W7-04 produces the closing evidence for this row (P28: assigned to AFS-W7-04 ...; closing evidence is a later independent run) or an ACCEPTED-RESIDUAL disposition backed by a residual qualification record produced in AFS-W7-04. Prior condition: Independent acceptance of ECAP 2.1-2.7 (FRZ-RPL-01..04) at FREEZE_SHA is committed (T-B7-VBN-INDEPENDENT-ACCEPT) with auditor and SHA."
Source finding FIND-VBN-PARTIAL (gap register l.24: "2.1-2.7 not independently accepted @ FREEZE_SHA"; l.66: the row stays BLOCKER until the independent acceptance of VBN 2.1-2.7 at the FREEZE SHA). BLOCKER, ARCH-FREEZE BLOCKS, `needs_independent_audit` = yes; `independent_audit_ref` is a BOUND placeholder (PENDING_FREEZE_AUDIT, `re_audit_on_freeze_sha=true`).

Evidence opened, on local branch `afs-w7-05-m3-harness-vbn` (`d10a808da1`, not on development): `AFS_W7_04_PT_VBN_M3_VERDICT_RECORD.md` and `AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT_M3.md` (sha256 `0318be98d182600ad7aba189bdd17f5e380b850769316f6542bd6dcbb3fe1bb2`, equal to the digest in the record). It states 7/7 PASS and SQLite annex PASS (scoped by OD-AF-26) at M3.

Own checks of the verdict's inputs:

- Runs 50854175555 (pt_v03), 50854742120 (full regression gate), 50854181566 and 50854187977 (ENT-AUDIT): all success at head `026479a8` (`gh run view`).
- pt_v03 artifacts: `ebh_5.xml` 248 testcases, 0 failures, 0 errors, 0 skipped, sha256 `fd818dfdfc5bfdc5004ad2e7655e2e1dd00f4bfa72ecb902acbbc152ee6a1d79`; `ebh_5.collect.txt` sha256 `b7f45ab314c851ef611c586bd4cc27ac1f2ec43318c3b44dfe34f288d64d95d9`; `harness_01.xml` sha256 `1d9ecee3417cfa9c3bdee5f9cbfc3701a6cc1d60311f60b38ab63e90cec58204`; `qualification_sha.txt` = M3. All equal the digests in the record.
- ENT-AUDIT FREEZE and FULL reports: status PASS, exit 0, certifying_run true, current_sha M3, 0 findings. `vbn_domains.v1.json`: 31 domains, 25 QUALIFIED and 6 NA_WITH_EVIDENCE, qualification_sha M3.
- I ran the 12 ENT VBN acceptance modules with the semantic switch set, plus `test_ebh_5_reachability_gates.py`, `test_ebh_5_behavioral_proofs.py` and `test_ebh_5_behavioral_package_c.py`: 86 passed (12 and 74). A first run without the `dev-ci` and `dev-ci-rag` extras failed VBN-REACHABILITY on a missing `duckdb`; with the extras, as the nightly workflow uses them, it passed. That is an environment effect, not a defect.

The technical basis of the verdict holds at M3. Still needed:

1. The M3 verdict record is not on development. It must be merged; the register cannot cite a path that is not in the tree.
2. The condition says "with auditor and SHA". The M3 record and verdict state the SHA but name no auditor and do not restate the independence basis (the M3' record named the reviewer and stated independence from ECAP-2C, PT-Q02 and W8). Add both, or the row cannot cite it as an independent audit.
3. The companion edit of `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` (FIND-VBN-PARTIAL, l.24 and l.66) is not made on development.
4. FRZ-RPL-01..04 stay OPEN in the acceptance matrix by the verdict's own statement; the closing text must not claim they were promoted.
5. Register edit as proposed: CLOSED / CLOSED_VERIFIED, `closed_at_sha` M3, `independent_audit_ref` replaced by the verdict path (the BOUND placeholder demands a re-audit on the freeze SHA, which this verdict is), `independent_audit_binding` updated, `closed_by` different from `reviewed_by`, inventory `partial: false`.

Note: the verdict says the pt_v03 and full-gate results came from the brief and that two items (the 48/17/4 concern split and the versioning of the 39 older SQLite rows) were not recounted. The record says so; the closing text must not claim more.

## 9. EDER-D-0218: NOT CLOSABLE yet

Condition: "Closes when the AFS-W7-04 independent verdict records PASS for the VBN replay re-verification at FREEZE_CERTIFICATION_SHA." Source: WBS task T-B7-VBN-INDEPENDENT-ACCEPT. LOW, `needs_independent_audit` = yes.

`ARCH_FREEZE_SHA_LADDER.md` on development now locks FREEZE_CERTIFICATION_SHA = M3 (lock commit `e6708ab76c`, OD-AF-46). The proposal's statement that the ladder still names M3' is stale and should be removed.
The M3 verdict (section 8) records PASS for 2.1-2.7 at that SHA, so the literal condition is met once the record is in the tree. Still needed:

1. The M3 verdict record merged to development.
2. A new `independent_audit_ref` and `independent_audit_binding` (the row has none, and the schema demands the ref for a CLOSED row with audit need "yes").
3. CLOSED / CLOSED_VERIFIED with `closed_at_sha` M3 and a `reviewed_by` different from `closed_by`.
4. Inventory `partial: false`.

This row does not demand a named auditor, but item 2 of section 8 will supply it.

## 10. EDER-D-0070: NOT CLOSABLE (outside the open counters)

Condition: "Keep with update: P2-C HTTP admission tests pass at an exact SHA with the log or JUnit committed (green at HEAD, 7 passed, log not yet committed), and the OD-HIST03-B ruling on the dependent PRD/SEC/REL rows is recorded; independent audit confirms." EXCEPTION_ACCEPTED, `needs_independent_audit` = yes.
Own check: `uv run --no-sync python -m pytest tests/qualification/prod_q/test_prod_q_r1_r7_q_p2_c_http_execution_admission.py -q -rs -p no:randomly -o cache_dir=.tmp/pc` at a tree equal to M3 for executable paths: 7 passed, 0 skipped. OD-AF-41 ruling 3 states the path and says it does not close the row or edit the register.
Still needed:

1. A committed log or JUnit of those 7 cases bound to M3, with a digest. None is in the tree; the implementer's local XML is not committed.
2. The ruling on the dependent rows. OD-AF-41 ruling 3 names only FRZ-PRD-07. Whether the linked SEC and REL rows (EDER-F-0197, F-0202, F-0214) need their own ruling I did not trace; the closing text must show it.
3. An independent audit that confirms.
4. Then lifecycle CLOSED with the independent audit reference. Until then the row stays EXCEPTION_ACCEPTED; no counter depends on it.

## 11. Required corrections to the proposed edits

1. Merge the proposal onto current `origin/development` (`ffc5442399`) and remove the statements that the ladder and the MANIFEST still pin M3' and that no file under `qualification/` names M3.
2. D-0567: replace "`last_replay` is no longer present" by "`last_replay` is PASS (run 50872814980)".
3. D-0571: replace "could not reproduce 98" by the definition and numbers of section 6 (98 at `258bbf6a`, 914 at M3, 12 between M3' and M3, 0 after M3).
4. D-0568: remove the host name and the local path from the committed F10 test copies and update the digests if the bytes change.
5. For the three closable rows use `lifecycle_state` CLOSED, `disposition` CLOSED_VERIFIED, `closed_at_sha` = M3, `closure_evidence` = the repository paths of the proposal section and the evidence files (with the commit that carries them) plus this review record, `closed_by` = the AFS-W7-10 implementer session, `reviewed_by` = this review record by its repository path (a string different from `closed_by`). `independent_audit_ref` is not required for them. In `partial_inventory.jsonl` set `partial` false with the closing record as the basis.
6. D-0010, D-0218, D-0569, D-0070: apply no register edit now. The proposal's "best case UNDISPOSED 4" is wrong in one respect: with D-0567, D-0568 and D-0571 closed and the D-0024 marker cleared, UNDISPOSED is 3 and partial is 3 (D-0010, D-0218, D-0569), as my dry run shows.
7. Closing D-0567, D-0568 and D-0571 changes files only under `docs/project/maintainers/qualification/`. The product, scripts and tests paths stay equal to M3, so the F10 and replay identity checks are unaffected. Whether the freeze rule on register and test files after M3 permits these edits I did not judge.

## 12. What I did not check

- The full 757-test suite and the 58-argument profile run. I relied on the recorded output and on the workflow JUnit, which I parsed, plus the subsets listed above.
- The B6 audit's section 4 sampling (C2 owners, C3 concerns, C4 path counts) beyond what the F10 test covers.
- The identity, tooling and independence of the B6 auditor and of the VBN auditor. The records name neither, and the independence ruling is the Operator's.
- The 48/17/4 concern split and the 39 older SQLite rows (the VBN auditor did not recount them either).
- Differences between the Linux workflow runner and the Windows machine used for my runs.
- The content of OD-HIST03-B as an original decision, and the dossier and gap register edits on the unmerged VBN branch beyond a search showing that the re-verification lines exist in the dossier.
- Run 50854742120 (full regression gate) beyond its conclusion and head SHA.
- Whether the Operator wants the `closed_by` and `reviewed_by` texts in a particular form beyond the schema and checker.

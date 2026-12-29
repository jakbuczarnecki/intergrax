# FCS determination at G2 `4d605cc0ce` (AFS-W4-04-P397, g9 round)

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md

**Ruling: FCS DECLARED. FCS = `af686cd497310f2133eae49caac86428a2a77546`** (tree `ab4d80ba897605c28c0705997bbfeabf539a9310`) for G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator (AFS-W4-04-P398, section "Second targeted local run", with its limitations). The pin names the tested SHA; no equivalence is claimed for the later commit that writes this record and ladder row FCS. The pin is void if a held path changes after FCS. It does not cover M3, ENTRY, CLOSED, any PASS or any qualification status. The first run (AFS-W4-04-P397, section "Targeted local run") ruled PENDING and stays as history, as do the T4 record [`AFS_W4_04_FCS_T4_RECORD.md`](AFS_W4_04_FCS_T4_RECORD.md) and its ladder value.

**Identity**
- Evaluated head of the first run: `a68cbc449e29b256710842a15d545c2aac360035` (tree `af7979e0d409ca8645d1399f8d5a8c096157c6f8`), `development` at the time of the fetch. The second run's head is in its own section; the sections "Fresh at the evaluated head", "CI portfolio", "Targeted local run" and "Not verified" are the first run's.
- G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`; P1 = `4388aeea11b296a4289b3e8eca4f9a205a303f56`.
- Independent delegate (sub-agent) under OD-AF-51. I did not write the product changes, the R record or the earlier audits.

## Conditions of AFS-W4-04

State at FCS `af686cd4` (AFS-W4-04-P398).

| Condition | State | Basis |
| --- | --- | --- |
| IIAC validator reports IN_FORCE (exit 0) | MET | exit 0, IN_FORCE @ IIAC-2026-11-05.1 from `4388aeea11`, run at FCS |
| Held paths equal G2 | MET | held-path freeze exit 0 (FREEZE_HOLD, 0 held paths changed since G2), manifest drift exit 0, run at FCS |
| Known-red register has no row of class EXPECTED-RED-UNTIL that is not FIXED | MET as worded (see KR-09 below) | JSON twin read at FCS: 57 rows, 38 FIXED, 13 PROVEN-ENV, 6 OUT without a `status` field |
| Checkpoint verification (section 1.8) green at the FCS SHA | MET, with the limitations below | portfolio: carried CI components plus the targeted local run at FCS |

## Fresh at the evaluated head

These rows were run at `a68cbc449e`.

| Input | Result |
| --- | --- |
| `verify_iiac_policy_activation --repo . --require-in-force` | exit 0, IN_FORCE @ IIAC-2026-11-05.1 from `4388aeea11`; product qualification IN_FORCE_PRODUCT_CERTIFIED |
| `scripts/governance/verify_held_path_freeze.py --repo-root . --head HEAD` | exit 0, FREEZE_HOLD, 0 held paths changed since G2 |
| `scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | exit 0 |
| `git diff --name-only G2 HEAD` | 51 paths, 0 outside `docs/` |
| `git diff --name-only G2 R` | 50 paths, 0 outside `docs/` (I-3) |
| Ancestry | G2, P1 and R are ancestors of the evaluated head |
| Push checks at the evaluated head | boundary-gates 52465252158, arch-freeze-manifest-drift 52465252093, held-path-freeze 52465252054, enterprise-debt-register 52465252009: success |

## CI portfolio

No run is relabelled as a run of the evaluated head. Head SHAs and conclusions were read with `gh`; test counts and JUnit contents were not re-read.

| Run | Run SHA | Result | Inputs against the evaluated head | Use for FCS |
| --- | --- | --- | --- | --- |
| `ci full` 52233897973 (`unit-tests.yml`, dispatch) | `924360fe6139d3e9dbb49d865108dfbc734cca14` | success, all non-skipped jobs | ancestor; 22 paths differ, 0 outside `docs/` | equivalent for product and test code; not for tests that read the changed documents |
| `governance-fast` in push run 52175547677, artifact `sha256:df1325f5cbe79d2129799ef4b346ef721ff9d872880f3bcf8bddd6f22b5b1a1e` | `7f6de042208e7b643574bd4dbd73933fe78269f2` | success | ancestor; 39 paths differ, 0 outside `docs/` | equivalent for code; **not** for governance tests that read the changed documents |
| `adas-tests`, same run 52175547677 | same | success | 0 outside `docs/` | carried |
| Required check `Regression gate / ci-smoke`, PR 2388 run 52464586042 | `4d47a50375a9759b82afaa539caedf7a1d153810` (PR head) | success; `governance-fast` skipped in this run | PR head, not a `development` commit | required-check evidence of that publication only |
| Required check `boundary-gates`, push run 52465252158 | evaluated head | success | exact | exact |
| `pt_b01` 52265229407, `pt_b02` 52265251696, `pt_v03` 52268007694 | `6c0f71a0014a360bcf2464deeff20b237d054874` | success | ancestor; 0 outside `docs/` | not required by the AFS-W4-04 checkpoint contract; available |

Components of the T4 portfolio and their g9 counterparts:
- `compat_x` and `prod_q` d7 run: at T4 it covered test files changed after the full run. No file outside `docs/` differs from `924360fe`, so no such run is owed.
- EBH-7 L3 replay: not part of the checkpoint verification contract and not named by AFS-W4-04. It binds `TEST_EXECUTION_SHA` (M3). The evidence read shows none for this G2.
- Expected-red probe: waived for this G2 by OD-AF-101.

The `governance-fast` job cannot be refreshed for a documentation-only head: the push filter excludes `docs/**`, PR runs into `development` execute it only for governance code changes, and no dispatch profile selects it (DF-261).

## Targeted local run

Tested SHA: `a0e3c6f248d8ab09839b673df35c2c224a7296ce` (tree `5730b1fca725649284f4484f8e3ec257c2141cd1`), the branch commit that adds the KR-09 recurrence to the register; it differs from `a68cbc449e` in documents only. Local Windows host, harness worktree `D:\Projekty\intergrax\.claude\worktrees\agent-a80b83956d276bc84`, no xdist. Not CI. Run on the coordinator's instruction under the Operator's standing permission for local targeted runs.

The set (27 files, listed in `.tmp/proof/fcs-g9/files.txt`, 2461 nodes collected): `tests/unit/docs/` (`test_known_red_classification.py`, `test_known_red_register_twins.py`); `tests/unit/governance/` (`test_agent_merge_guard.py`, `test_arch_freeze_plan_traceability.py`, `test_cursor_integrator.py`, `test_e05_role_separation_identity.py`, `test_evol_x_real_repo_fresh_clone.py`, `test_iiac_activation_gate.py`, `test_iiac_negative_guards.py`, `test_k3_held_path_freeze_workflow.py`, `test_lint_iiac_closure_regex.py`, `test_merge_autonomy.py`, `test_merge_classifiers.py`, `test_pfp_post_freeze_policy_gate.py`, `test_publication_contract.py`, `test_arch_freeze_counters.py`, `test_build_rw_plan.py`, `test_held_paths.py`, `test_iiac_g0_inventory.py`, `test_iiac_new_verifiers.py`); `tests/unit/maintenance/test_check_arch_freeze_manifest_drift.py`; `tests/unit/qualification/` (`test_evol_x_closure_preflight_b4.py`, `test_evol_x_b4_ruff_evidence_exemption.py`, `test_eder_p30_agent_edits.py`); `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py`; `tests/unit/testing_support/` (`test_npsc5f_baseline_provenance.py`, `test_npsc5f_final_protected_drift.py`).

Commands, each as `python scripts/hooks/igx_bounded.py run --name <name> --limit <s> --dir .tmp/proof/fcs-g9 -- <command>`; logs are `.tmp/proof/fcs-g9/<name>.log` (session artifacts, not committed):

| Name | Limit | Command | End state |
| --- | --- | --- | --- |
| `fcs-g9-targeted` | 2400 | `uv run pytest <27 files> -q` | timeout (exit 124) after 1864 nodes: 1843 passed, 2 skipped, 4 failed, 15 errors |
| `fcs-g9-remainder` | 2400 | `uv run pytest @.tmp/proof/fcs-g9/rest.args -v -rfE --tb=short` (nodes without a verdict, plus the 19 red ones) | timeout (exit 124) |
| `fcs-g9-third` | 1800 | `uv run pytest @.tmp/proof/fcs-g9/third.args -v -rfE --tb=short` (the ten files never reached, plus four red nodes for their messages) | exit 1 in 782.95 s: 265 passed, 4 failed, 1 error |

The second and third runs go beyond the single invocation that was asked for, because the first did not finish. The node ids of the first run's red nodes were derived from their position in the `--collect-only -q` order; the `-v` output of the second run confirms them.

**Union over the three runs, 2461 nodes: 2295 passed, 3 skipped, 6 failed, 15 errors, 142 without a verdict.** All 142 are in `test_evol_x_closure_preflight_b4.py`.

Every red node, verbatim:

```text
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_activation_verifies_in_a_fresh_autocrlf_true_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_activation_verifies_in_a_fresh_autocrlf_false_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_activation_verifies_in_a_fresh_autocrlf_input_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_w4_f01_handoff_bytes_are_crlf_in_every_checkout_mode
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_w4_f01_a_tampered_handoff_still_fails_act_n08_in_every_checkout_mode
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_in_a_fresh_autocrlf_true_clone_reports_only_certifier_blockers
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_in_a_fresh_autocrlf_false_clone_matches_the_crlf_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_flags_tampered_evidence_in_a_fresh_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_real_preflight_rejects_a_widened_certified_scope_in_a_fresh_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da01_real_repoint_of_the_p2_sha_to_head_is_rejected_in_a_fresh_clone
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da01_real_repoint_is_rejected_when_the_preflight_runs_against_another_repository
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da02_real_sealed_record_keys_and_p2_evidence_files_cannot_be_changed[notes-evidence-only-removed]
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da02_real_sealed_record_keys_and_p2_evidence_files_cannot_be_changed[stage-id]
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da02_real_sealed_record_keys_and_p2_evidence_files_cannot_be_changed[assessment-edited-and-reindexed]
ERROR tests/unit/governance/test_evol_x_real_repo_fresh_clone.py::test_da02_real_sealed_record_keys_and_p2_evidence_files_cannot_be_changed[assessment-deleted]
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_lf_checkout_passes
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_crlf_checkout_with_text_attribute_passes
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_01_clean_crlf_checkout_without_attribute_passes_via_blob_contract
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_ra_b4_02_gate_a_pass_does_not_depend_on_the_b6_publication_sha
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w4_ra_b4_05_b6_record_with_a_changed_limitation_digest_or_duplicate_token_is_rejected
FAILED tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py::test_npsc5f_final_head_matches_origin_development
```

None of them is one of the R17 or PT-V04 nodes that OD-AF-104 accepts.

Messages read (from `fcs-g9-third`; the other red nodes' messages were not captured):

- `..._fresh_autocrlf_true_clone` (fixture setup): `RuntimeError: git -c user.email=w4f07@example.com -c user.name=w4f07 checkout -q --detach FETCH_HEAD failed: error: unable to create file docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-101-SECOND-REPLAY-THREE-PROFILE-RUNS-PROBE-WAIVER-RESIDUAL-ROWS-2026-12-28.md: Filename too long` (and further `Filename too long` lines).
- `test_ra_b4_01_clean_lf_checkout_passes`: `AssertionError`, first item `'A-19 scope baseline unavailable: docs/project/maintainers/qualification/iiac_evidence/EVOL-X/certification/EVOL_X_IIAC_CERTIFICATION_RECORD.json is absent or malformed at the certification publication'`.
- `test_ra_b4_02_...` and `test_w4_ra_b4_05_...`: `shutil.Error` from `shutil.copytree` of the fixture repository under `build\pytest\`, with `[WinError 3]` (path not found).
- `test_npsc5f_final_head_matches_origin_development`: `AssertionError: checkpoint: HEAD a0e3c6f248d8ab09839b673df35c2c224a7296ce != origin/development a68cbc449e29b256710842a15d545c2aac360035`.

Reading, not verified by a further run: the fresh-clone errors and the two `copytree` failures come from the Windows path length under this long worktree path; the three `test_ra_b4_01_*` failures may have the same cause. The npsc5f node is red for any tested commit that is not the head of `development`. DF-262 records the path limit.

**Missing run.** The same 27 files with every node reaching a verdict and no red node, at a commit that is the head of `development`, in a worktree with a short path (`<parent>/_wt/<repo>/<slug>`), with a time limit well above 40 minutes for `test_evol_x_closure_preflight_b4.py`. No CI dispatch is needed. If it is green and nothing outside `docs/` differs from G2, a follow-up delegate can rule FCS by carrying 52233897973 and 52175547677 for everything else.

`test_pfp_post_freeze_policy_gate.py` reads the live ladder (the G2 row). A pin therefore names the tested SHA itself; the later commit that writes row FCS is not claimed as input-equivalent for that file. The set was chosen by file names and module imports and can miss a test that reaches a document by a directory walk.

## Second targeted local run

AFS-W4-04-P398, independent delegate (sub-agent) under OD-AF-51; I did not write the product changes, the R record, the earlier audits or the first run. A previous delegate started this second run and was lost in an app restart with no verdicts; its logs are gone and nothing from it is used. Its leftover clone scratch (`b/`) was overwritten when that path served as a temp root below.

Tested SHA: `af686cd497310f2133eae49caac86428a2a77546` (tree `ab4d80ba897605c28c0705997bbfeabf539a9310`), equal to `origin/development` at the start and after the last run. Local Windows host, worktree `D:/Projekty/_wt/intergrax/f`, no xdist. Not CI. Same 27 files, 2461 nodes. "Short temp root" is `--basetemp=D:/Projekty/_wt/intergrax/f/b`; "default" is `build/pytest/<id>/`.

| Run | Files | Temp root | Result |
| --- | --- | --- | --- |
| A `fcs-g9-a` | `test_evol_x_closure_preflight_b4.py` | default | exit 1: 502 passed, 3 failed, 3 skipped (5128 s) |
| Rerun `fcs-g9-a-rerun` | the same file, `-k test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean` | short | exit 0: 3 passed, 505 deselected (48 s) |
| **A2 `fcs-g9-a2`** | the same file, whole | short | **exit 0: 506 passed, 2 skipped (4193 s)** |
| B `fcs-g9-b` | `test_evol_x_real_repo_fresh_clone.py` | short | exit 0: 15 passed (2751 s) |
| C `fcs-g9-c` | the other 17 `tests/unit/governance/` files | default | exit 0: 1838 passed, 1 skipped (1537 s) |
| D `fcs-g9-d` | the other 8 files | default | exit 0: 99 passed (129 s) |

**Green set (A2, B, C, D): 2461 nodes, 2458 passed, 3 skipped, 0 failed, 0 errors.** The skips are two assertions that no longer apply after B6 publication (A2) and one "symlink creation is unavailable" (C).

Each command is `uv run pytest <files> -q -rfE --junitxml=.tmp/proof/fcs-g9/<name>.xml`. A, A2, B, D and the rerun ran under `scripts/hooks/igx_bounded.py run --dir .tmp/proof/fcs-g9`; C ran without that wrapper and so without a wrapper time limit (DF-264). The first launches of A, B and C ran no test: the admission gate refused them for free RAM below 3 GiB; they were relaunched with a longer `IGX_PYTEST_ADMISSION_WAIT_S`, the gate left on. Logs and JUnit files are in `D:/Projekty/_wt/intergrax/f/.tmp/proof/fcs-g9/` (session artifacts, not committed).

### The red result of run A

Run A stays red; it is not relabelled. Its red nodes, verbatim:

```text
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[true]
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[false]
FAILED tests/unit/qualification/test_evol_x_closure_preflight_b4.py::test_w402_01_fresh_clones_with_every_autocrlf_setting_are_clean[input]
```

Message, the same for all three as pytest reports it (the `...` is pytest's own truncation):

```text
AssertionError: (['A-19 IIAC_SESSION_HANDOFF_RECORD_EVOL_X_CERTIFICATION.md is listed by the P2 evidence index but absent at the certi...-4 resolution: re-audit handoff handoff record on disk differs from HEAD'], ['B-00 Gate A not satisfied (3 error(s))'])
assert (['A-19 IIAC_S...rs from HEAD'] == []

  Left contains 3 more items, first extra item: 'A-19 IIAC_SESSION_HANDOFF_RECORD_EVOL_X_CERTIFICATION.md is listed by the P2 evidence index but absent at the certification publication'
  Use -v to get more diff)
```

None of them is one of the R17 or PT-V04 nodes that OD-AF-104 accepts.

**What the messages show about the cause: not a path error.** None of them says `Filename too long` or names a length. With the default temp root the file they name sits at 219 characters in the failing clone (218 in the fixture repository), under the 260-character limit. The same run does carry one direct path-limit message, on a different node, `test_w402_02_real_clone_is_clean_and_every_imported_gate_module_is_byte_bound`, which was **skipped** and so never ran there: `cannot clone the repository: error: unable to create file docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/pre_g2_evidence_integrity_recovery_12_09ea7193/validator_fixtures/minimal_valid/OBLIGATION_EXECUTION_MATRIX.json: Filename too long`. It ran and passed in A2.

**What differed between the invocations.** A and the rerun: the temp root and the selection (3 of 508 nodes). A and A2: the temp root only, in the command; machine load and concurrency also differed, as on any two runs of a shared host. A and A2 collected the same 508 node ids.

### Ruling and reasons

The rerun alone did not meet the condition: it changed two things, and a selected pass does not show the nodes pass as part of their file. Run A2 was made for that reason and it meets it:

1. Every one of the 27 files has a complete run at `af686cd4` with no red node.
2. A2 is a later verification of the affected component at the same SHA and tree, which section 1.8 lets the portfolio cite without relabelling the red run. It was not a blind repeat (section 1.8a rule 6): the temporary path was changed, for a reason evidenced by the path-limit skip in run A.
3. The same three nodes passed in both invocations with the short temp root and failed in the one with the default root. The failure therefore follows the host setup, not the product bytes, which were the same.

**Limitations.**
- The mechanism of the three failures is **not established**. The temp root is the only known difference between A and A2; a path-length effect inside the preflight is an inference (DF-263), and an intermittent failure is not excluded by one green whole-file run.
- The green result depends on a temp root shorter than the repository default on this Windows host.
- The 27 files were chosen by file names and module imports and can miss a test that reaches a document by a directory walk. `test_ecs_s5_25_corrected_probes.py` reads the live known-red registers and is not in the set; its real-tree assertion depends only on the string `COMPAT-X-R2-P0-R2`, which no line added under `docs/` since `924360fe` contains.

### Portfolio carried to FCS

Independent equivalence confirmation (section 1.8a rule 2): every source run SHA is an ancestor of `af686cd4` and `git diff --name-only <run SHA> FCS` has no path outside `docs/`. Conclusions were read with `gh`; test counts and JUnit contents of the runs were not re-read. No source run is relabelled.

| Component | Source run | Run SHA | Paths differing, all under `docs/` |
| --- | --- | --- | --- |
| `ci full` | 52233897973, success | `924360fe6139d3e9dbb49d865108dfbc734cca14` | 24 |
| `governance-fast` and `adas-tests` | 52175547677, success | `7f6de042208e7b643574bd4dbd73933fe78269f2` | 41 |
| `pt_b01`, `pt_b02` | 52265229407, 52265251696, success | `6c0f71a0014a360bcf2464deeff20b237d054874` | 22 |
| `pt_v03` | 52268007694, success | run head `886c25762a32ae13bf083ad886615fc153e47075`, requested SHA `6c0f71a0` | 0 outside `docs/` for the run head |

Governance tests that read the changed documents are not covered by the carried `governance-fast` run; they are in runs B, C and D (DF-261). Checks at FCS itself: `boundary-gates` (run 52483329852), `arch-freeze-manifest-drift`, `held-path-freeze`, `enterprise-debt-register` and `ent-audit-nightly`: success. The EBH-7 L3 replay binds `TEST_EXECUTION_SHA` (M3) and is not run at this G2; IMPLEMENTATION_SHA, FREEZE_CERTIFICATION_SHA, TEST_EXECUTION_SHA and M3 are not re-pinned.

## Known-red register

57 rows. Every row's class and JSON `status`:

| `red_class` | `status` in JSON | Rows | KR ids |
| --- | --- | --- | --- |
| FIXED | FIXED | 38 | 03, 04, 06, 07, 08, 09, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 57 |
| OUT | no `status` field | 6 | 12, 47, 48, 49, 50, 51 |
| PROVEN-ENV | PROVEN-ENV | 13 | 01, 02, 05, 21, 22, 25, 29, 30, 52, 53, 54, 55, 56 |

- The six rows without a `status` field (KR-12, KR-47 to KR-51) are class OUT by cited Operator decisions (AF-PKG2-KR-43, OD-AF-45). They are not EXPECTED-RED-UNTIL rows.
- No row has class EXPECTED-RED-UNTIL, PENDING-ENV or FIX-OPEN. The R21h-ENV entries of section 2b are skips outside the table.
- **KR-09 (section 2c, R17 and PT-V04).** Under the specification wording this does **not** block FCS; it blocks M3. The FCS condition names only the class EXPECTED-RED-UNTIL; the F10 `--check` and the `test_b6_f10_*` nodes are not part of the checkpoint portfolio (`ci full` is green on the same non-`docs/` tree on which they are red); I-8 requires them green at M3. OD-AF-104 accepts them for PT-Q02 only and is not the basis of this reading.
- **Register row.** PT-Q02 section 13.4 asked for the KR-09 row update "before FCS or M3 relies on the register". This branch adds the recurrence to the section 2 row and to the JSON `note`; class and status stay FIXED, as OD-AF-104 changes neither. Section 12.4 of that audit states that an EXPECTED-RED-UNTIL row is not sufficient for these nodes, and such a row would block FCS.
- KR-31 reads FIXED while its nodes were red at T4 (OUT under OD-AF-79; DF-235, accepted until CLOSED by OD-AF-81). Not re-measured here. Do not cite it as green.

## Reserved and Operator acts

None is required for FCS itself. FCS is decided by the deciding authority or the independent delegate (section 1.7, I-9, section 1.8a rule 3, OD-AF-51). The OD-AF-12 activation for this G2 is recorded and validated above. Not needed for FCS and still with their own authority: a CI run that needs consent (for example the EBH-7 replay before M3), ratification of G2 (OD-AF-99 is not ratified), ENTRY and CLOSED.

## Not verified

- No CI dispatch by this item. 142 nodes have no verdict, and most red nodes' messages were not captured.
- JUnit contents and test counts of the cited runs; live GitHub settings.
- The substance of PT-Q02, the RB-2 certification and the Operator chat answers behind the cited decisions.
- The red set of the whole repository at the evaluated head, including `tests/qualification/`.
- Whether the M3 re-pin will move a held path.

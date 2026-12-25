# AFS-G2-01 candidate gates record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-G2-01).

Candidate SHA (G2 candidate, `development` head): `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` (tree `2377ca58b87eaadb2d6206a4b6dba63765efd8c9`; includes #2110 KR-08 FIXED `312d85d75`, #2111 DF-013 to DF-015 record `f2c95e3d1`, #2112 closure contract test fixture `35fbfa7ff`, and everything in the earlier candidate). It supersedes `45e2b73cb`: KR-08 FIXED moved the known-red register, and the governance-fast contract test then needed #2112, so the earlier candidate no longer describes `development`. Earlier candidates: `01dbb1a3e`, `45e2b73cb`; their records are replaced by this one. Every local command below is made in a clean worktree at HEAD == this SHA (`D:/Projekty/_wt/intergrax/afs-g2-01c`), sequentially, no xdist. Logs are under `.tmp/proof/afs-g2-01c/` (not committed). This record is evidence only; it does not declare G2 PASS (acceptance belongs to the orchestrator).

Status: rows 1 to 9 are met at S, each with its evidence, and both checks of the checkpoint verification run record are met (governance-fast run 49639879341 and `ci full @ S` run 49640289102). Nothing here claims G2 PASS; acceptance belongs to the orchestrator.

| # | Condition | Command | SHA | Exit | Result | Evidence |
|---|---|---|---|---|---|---|
| 1 | Pre-G2 phase check 12/12 (AFS-W3-24) | `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 35fbfa7ff | 0 | PASS: `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE` | `.tmp/proof/afs-g2-01c/phase_check.log` sha256 `144e9cc1f85ed8a6f3c193dc13ee69772d8db60494aa58c6533b5a701fc80324` |
| 2 | Closed-world `strict-certify` exit 0 | `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-01c/b1` | 35fbfa7ff | 0 | PASS: `strict_certify=true`, `strict_pass=true`, `strict_fail_reasons=[]`, `unresolved_mandatory_pairs=0`, `execution_sha` = S | `.tmp/proof/afs-g2-01c/strict.log`; `.tmp/proof/afs-g2-01c/b1/arch_freeze_b1_inventory_summary.json` sha256 `14226116588444a5ef0d65b65a0dcb4a386ef9a8b16ad38496abcd03b6b3f7a2` |
| 3 | PT-G01 gates green | `uv run pytest -q` over the ten PT-G01 files of `AFS_W3G_09_PT_G01_GATE_SET_RECORD.md` (`tests/unit/architecture/test_g01_seam_ledger_closed_world.py`, `test_closed_world_tier_gate.py`, `test_g01_ebh3_scan_roots.py`, `test_ebh_3_dependency_ownership_gate.py`, `test_rw_gates_construction_ownership.py`, `test_g01_profile_parity.py`, `test_g01_direct_serving_count.py`, `test_seam_ledger_gate.py`, `test_g01_import_loader_prefix_check.py`, `tests/unit/maintenance/test_check_agent_registry_bypass_ast.py`) | 35fbfa7ff | 0 | PASS: 154 passed in 545.36 s | `.tmp/proof/afs-g2-01c/ptg01.log` sha256 `bf3a2fc5e5f8a90f68b08942121911c8d72724d996ec0a3d9d91a59d1bd9eb27` |
| 4 | Expected-red probe (expected-red set = union of the EXPECTED-RED-UNTIL node sets in `known_red_register.v1.json` at S = EMPTY: KR-08 is FIXED; register counts FIXED 37, OUT 1, PROVEN-ENV 8) | throwaway probe PR #2113 (MEP-AF2 rule: one-line product change, closed without merging; draft, base `main`, branch `af-g2-01c-probe`): commit 1c0fabe27 appends one comment line to `intergrax/runtime/__init__.py` on S, plus an empty commit 9ee6cad5a to start the run (on a PR into `development`, `governance-fast` runs only when governance paths change); Regression gate run 49642670369 (https://github.com/jakbuczarnecki/intergrax/actions/runs/49642670369), head 9ee6cad5a; PR #2113 closed unmerged: `uv run --frozen pytest tests/unit/governance/ -n auto --dist loadfile` | 9ee6cad5a (S + probe) | 0 | Observed red set EMPTY: Regression gate run 49642670369 `success`; `boundary-gates`, `arch-freeze-manifest-drift`, `enterprise-debt-register` and `held-path-freeze` `success`. Observed red set (empty) equals the union of the EXPECTED-RED-UNTIL node sets (empty); empty = empty, so row 4 is met. SHA note: the probe needs a product-path change, so it runs by definition at S plus one throwaway product line (1c0fabe27) and one empty commit (9ee6cad5a), never at S itself. | run 49642670369 (run-level conclusion; no per-job log digest taken) |
| 5 | S1.6 dispositions recorded | `git grep -n "S1.6c node dispositions" 35fbfa7ff -- docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | 35fbfa7ff | 0 | RECORDED: the section "S1.6c node dispositions (2026-12-04, read pin `993c071ae`)" is present at S (ledger line 218): 68 matrix rows, LANDED 33, RESIDUAL 34, VOID 1. The condition is that the dispositions are recorded; it does not make the RESIDUAL rows green, and this record claims no PASS for them (LANDED is not a PASS; the section is frozen history). | ledger line 218 ff. at S |
| 6a | Every W3 task landed; every W3G deliverable merged | `git merge-base --is-ancestor <commit> 35fbfa7ff` for each landing commit | 35fbfa7ff | 0 | CONFIRMED: every landing commit is an ancestor of S. PR merge commits (all `MERGED`): #1417 f6d9482d2, #1420 82f2b6cd6, #1421 a4a78af51, #1455 1054041b5, #1497 6e3927235 (AFS-W3-01, -02, -10), #1509 5bc50f5f1, #1513 05a8cf929, #1514 d29c8335c, #1542 1db76bd80, #1543 b7b6dce70, #1562 0b0f86547, #1563 6dc1a3da9, #1564 bb2c29fcf, #1567 38d4cbb0f, #1572 41a11443c, #1650 7b85af7ae, #1684 49683139e, #2099 0b80b7744. Landing commits without a PR binding in the goal record: AFS-W3-09 a31d38eee, AFS-W3-12 92ea4013c, AFS-W3-17 e4f72c4ec, AFS-W3-18 13923c024, AFS-W3-19 6003cb0db, AFS-W3-24 c3e2c4367, AFS-W3G-01 eb4e8dda1, AFS-W3G-04 90a26f586, AFS-W3G-05 87f0f7bc7, AFS-W3G-06 896d2cc96. AFS-W3G-03 is withdrawn (AF-SPEC-C1). The orchestrator's goal record also shows every W3 and W3G item `done`. | ancestry checks; task records `docs/project/maintainers/qualification/AFS_W3*` |
| 6b | SCOPE predecessors: AFS-W2-04, -06, -08, -10, -12 done | same ancestry check | 35fbfa7ff | 0 | CONFIRMED: #1555 32e2c6d11 (AFS-W2-04), #1549 43a2fe956 (AFS-W2-06), #2102 45e2b73cb (AFS-W2-08), #1548 69d1b2495 (AFS-W2-10), AFS-W2-12 73835a889; each is an ancestor of S. | ancestry checks |
| 7 | PT-B01, PT-B02, PT-V04 complete (via AFS-W2-08) | `AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md` section 3k, "Criterion 4 evaluation" | 35fbfa7ff | n/a | COMPLETE per the committed AFS-W2-08 record (accepted by #2102, merge commit `45e2b73cb`, an ancestor of S): PT-V04 `complete: true` at `69278d769`; PT-B01 every row exit 0 (`pt_b01` run 49584855820 success; local rows R00 to R07 and R09 to R14; R03 and R17 at `69278d769`); PT-B02 every row exit 0 (`pt_b02` run 49584862054 success; local rows R20 to R25, S01, S02). Their jobs are skipped in `ci full` 49603625613, so that run is not their evidence. | `AFS_W2_08_DIAGNOSTIC_RUNS_RECORD.md` sections 3j, 3k |
| 8 | CI head run green except the expected-red set | `gh run view <id> --json headSha,conclusion,jobs` | 35fbfa7ff | n/a | Head run: Regression gate run 49639899002 (`pull_request` #866, `development` into `main`), headSha `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` = S, conclusion `success`. It tested the tree of S (headSha equal to S). The push run at S is the governance test set of the checkpoint verification run record below (run 49639879341). The full quality gate at S is run 49640289102, conclusion `success` (see below). | run 49639899002, https://github.com/jakbuczarnecki/intergrax/actions/runs/49639899002 |
| 9 | Absorbed scope landed or dispositioned (AFS-W3-23) | `AFS_W3_23_ABSORBED_SCOPE_DISPOSITION.md`, section "Status" (closure check 2026-12-15); `git merge-base --is-ancestor 0b80b7744 35fbfa7ff` | 35fbfa7ff | 0 | MET: the record at S (closure check read at `78a57b617`, an ancestor of S) states 0 rows without disposition (44 rows: LANDED 31, VOID 1, SUPERSEDED 4, RESIDUAL 2, DECIDED-ACCEPTED 6, NEEDS-DECISION 0) and the OD-AF-10 row; its closure check #2099 (merge commit 0b80b7744) is an ancestor of S. | `AFS_W3_23_ABSORBED_SCOPE_DISPOSITION.md` at S; #2099 |

## Checkpoint verification run record (section 1.8)

- Candidate S: `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`; tree id `2377ca58b87eaadb2d6206a4b6dba63765efd8c9`.
- (1) Governance test set: push run 49639879341, https://github.com/jakbuczarnecki/intergrax/actions/runs/49639879341, attempt 1, job `Regression gate / governance-fast`, conclusion `success`; artifact `governance-fast-35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3-49639879341-1`; JUnit artifact digest `sha256:e340cb62e9bad4a962c9f977fec54059068fd90e1c294e28f554ba091e418e32`.
- (2) Full quality gate `ci full @ S`: `workflow_dispatch` run 49640289102, https://github.com/jakbuczarnecki/intergrax/actions/runs/49640289102, conclusion `success`. Goal wait: `ci:full@35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`.

## Known-red classification (C-RUN)

| Run | Red nodes | Classification |
|---|---|---|
| 49639879341 (push, `governance-fast`, S) | none | n/a |
| 49639899002 (head run, S) | none | n/a |
| 49640289102 (`ci full`, S) | none | n/a |
| 49642670369 (probe, PR #2113, S + one product line) | none | n/a; the expected-red union is empty and the observed red set is empty |
| local rows 1 to 3 (S) | none | n/a |

Unassigned failures: 0. DF-006 and DF-015 (intermittent runtime tests in `test_dependency_attempt_execution_boundary.py`; DF-015 was seen red in the full quality gate run 49634137976 at `312d85d75` and is recorded as a deferred finding) did not fail in any run above.

EBH-7 executable tree identity re-pinned to S; PASS.

Re-pin note (AFS-W4-01-R1, 2026-12-16): the W4-01 audit returned FAIL at S `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3`; the fix pack lands in a new pull request and G2' = its merge commit M0 `8736cf31228522f9a6579c5dcac0bbc7b2f659fa` (see `arch_freeze_program/operator_decisions/OD-AF-W4-01-R1-G2-REPIN-2026-12-16.md`). The rows above remain the record at S; they are not re-run at G2'. After development #2118 (test infrastructure) was merged into the fix-pack branch, G2' moved from T `43b0d6fc33bd03d184812b42705fbf35bba77f8f` to the merge commit M0 `8736cf31228522f9a6579c5dcac0bbc7b2f659fa`. EBH-7 pins and the held-path freeze record were first re-pinned to T, then to M0.

Re-pin note (AFS-W4-01-R3, 2026-12-16): M0 `8736cf31228522f9a6579c5dcac0bbc7b2f659fa` is not an ancestor of development (#2119, #2120 and #2121 were squash-merged although a merge commit was required; history was recovered by the merge commit `6379f3016`, #2122) and never had a development push run of governance-fast (it is not a development tip; docs-only commits are skipped by the push workflow). The push run at `33649cfa8` failed governance-fast on a test defect fixed by #2123. G2'' = `bcb445293091656b47c22d6589b23398c0c23666` (squash of #2123, parent `6379f3016`), the last non-docs product commit after the fix; see Addendum G2'' in `arch_freeze_program/operator_decisions/OD-AF-W4-01-R1-G2-REPIN-2026-12-16.md`. EBH-7 pins and the held-path freeze record are re-pinned to G2''.

Checkpoint runs at G2'' (status at commit time, read with `gh run view <id> --json status,conclusion`): push run "Regression gate" 49804002295 (governance-fast) status completed, conclusion success; ci full workflow_dispatch run 49804157496 (headSha `bcb445293`) status completed, conclusion success (updated after the first commit, when it was still in progress).

Requalification at G2'' (AFS-W4-01-R3, run in a detached worktree at exactly `bcb445293`, 2026-12-16; logs under `.tmp/proof/afs-w4-01-r3/`):

| Row | Result at `bcb445293` |
| --- | --- |
| 1 | PASS (exit 0): `verify_rw_plan_phase_check3 --pre-g2`: PRE_G2_OP_B_SETTLEMENT=PASS, PLAN_STRUCTURE=PASS, CODE_FIX_OWNERSHIP=39/39, NAMED_NEGATIVE_TESTS=39/39, RED_FIRST_EVIDENCE=COMPLETE, CHECK3_STRUCTURE_GREEN=YES. |
| 2 | PASS (exit 0): B1 closed-world inventory `--strict-certify`: strict_certify=true, strict_pass=true, strict_fail_reasons=[], unresolved_mandatory_pairs=0, execution_sha=`bcb445293`. |
| 3 | PASS (exit 0): the ten PT-G01 files, 154 passed in 147.11 s (log sha256 `cfd886a033b9156bc835ec79eb8d049f9b2928eb8c8fc447114b3a7a359f3fa2`). |
| 4 | Expected-red probe PR #2124 (draft, base main, `67a60de86` one comment line in `intergrax/runtime/__init__.py` + `4d3d908d9` empty start commit): Regression gate pull_request run 49805679956 success, including governance-fast. Observed red set empty = expected-red union (empty). PR closed unmerged. |
| 8 | Head run: Regression gate pull_request run 49804019693 (PR #866 development to main, headSha `bcb445293`) success. |

Push checkpoint 49804002295: success (governance-fast success). ci full workflow_dispatch run 49804157496 (headSha `bcb445293`): completed, success.

## Readiness record 2026-12-23: new G2 candidate and closed blocker list (AFS-G2-01, specification section 1.8a rule 1)

Written by the AFS-W7-05-P23 implementer (documents only) from inputs compiled by the campaign orchestrator and independent readers; each line below was checked against the repository where it says so. The sections above are the record of the earlier G2 candidates and are unchanged. Updated by AFS-W7-05-P24. Section 1.8a comes from decision record OD-AF-51, which is in force: pull request 2301 was merged into `development` 2026-12-23T13:18:23Z (merge commit `cd52492304400b576d63878cbca37fd6bf70091e`) by the repository owner account, reported by the campaign orchestrator as the Operator's own merge. The text of the OD-AF-51 record file still reads PROPOSED; it is not edited here. This record declares no G2 PASS and makes no decision; the Operator's acceptance of 2026-12-23 is recorded in OD-AF-52.

- Candidate branch: `afs-w7-05-g2-package`. This text was prepared on `afs-w7-05-p23-records`, which the package integrator brings into the package branch.
- G2 SHA: `ac333eac83a428f0db1f986fe63234cfb826320f` (tree `0d24673a8c6912150763e363e8e57d82e831c000`), called S3, pinned by the delegate under OD-AF-51
- The delegate's earlier pin of `3369b19d159fece383f96c6abb856ae0f4045bf8` (S2) is void: a held path changed before it took effect (D-01 repair).
- The new G2 pin is made by the delegate of section 1.8a rule 3 and is recorded as "pinned by the delegate under OD-AF-51", never as ratified by the Operator. Acceptance of a RESIDUAL stays reserved to the Operator.
- The held-path pin recorded in OD-AF-50 (`21a03723e541e36bde5b506f1333601b1265e001`, still the `g2_sha` of `held_path_freeze.v1.json`) does not cover this head: the AFS-W7-05-P21 repairs changed held paths after it (`intergrax/debug/router.py`, `intergrax/runtime/human/pause.py`, three further runtime modules and three Legal application files). By the Conditions section of OD-AF-50 that SHA is void and the pin is redone.
- Note on OD-AF-50 (that record is not edited): its pin on `21a03723e541e36bde5b506f1333601b1265e001` is void by its own Conditions, and the wording "Ratified" attached to it is wrong. The record itself states that the Operator did not type that SHA and rests the ratification on an order about pull request 2299; such an order, like a general autonomy order, is not a ratification of a pin.

### AFS-G2-01 acceptance conditions at the new candidate

Evidence at an earlier SHA does not carry over without a shown link (section 1.8a rule 2). State at S3 = `ac333eac83a428f0db1f986fe63234cfb826320f`; the requalification, the runs and the log hashes are in the sections of AFS-W7-05-P59 and in `OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md`. The sections of this record written for S2 and before are kept as history.

| Condition | State at S3 |
|---|---|
| Pre-G2 phase check 12/12; every W3 task landed; every W3G deliverable merged; SCOPE predecessors; S1.6 dispositions; absorbed scope | Phase check exit 0 at S3; landing records unchanged since S2 (not among the files changed from S2 to S3); later reverts were not searched for |
| Closed-world `strict-certify` exit 0 | Exit 0 at S3 |
| PT-G01 gates green | In `governance-quality` of `ci full` run 51457388850, success |
| CI head run green except the expected-red set | `pull_request` Regression gate run 51456259322 at S3: success, `governance-fast` success; expected-red set empty |
| Section 1.8 checkpoint verification at the candidate | Candidate stage runs at S3 concluded success (OD-AF-53, in force only on merge); item (1) owed at the development stage; no checkpoint PASS is claimed |

### G2 pin conditions (section 1.8a rule 3)

Each condition of the G2 row and of the "for every pin also" paragraph. All are needed at the pinned SHA, and the pin is void if a held path changes before it takes effect. A ticked box means the delegate showed it; it is not a PASS.

- [x] Rule 1 list closed with no open blocker due before G2: tables below, D-01 closed by repair; DF-140 closed only as far as its row states
- [x] AFS-G2-01 acceptance true at the candidate stage: table above
- [x] A held change since the previous G2 repairs a BLOCKER, or is covered by a ratified Operator decision: scope list of `OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md` (D-01, OD-AF-49 ruling 2, OD-AF-54)
- [x] The pin change sets `g2_sha` with one appended history entry naming the delegate's pin record (the entries of the two void pins stay; see the record)
- [x] The same SHA is set in the G2 row of the SHA ladder
- [x] The final manifests are regenerated with their `FINAL_INDEX.json` pins
- [x] `verify_held_path_freeze.py` and `check_arch_freeze_manifest_drift.py check` exit 0 at the head of the pin change: both exit 0 at the pin commit `241454a51c` (see the pin record)
- [x] The required checks of its pull request are green and the publication guard refuses nothing: pull request 2299 at head `b0fca63afd5fa27a03055b80867838d84ae6b8a9`, `gh pr checks 2299` shows no failed check (skipped jobs aside): `ci-smoke`, `governance-fast`, `adas-tests`, `governance-changes`, `governance-policy-pin` (run 51466227448), `boundary-gates` (51466227310), `held-path-freeze` (51466227627), `arch-freeze-manifest-drift` (51466227335), `rag-gate` (51466227379), `enterprise-debt-register` (51466227512), `ent-audit-pr-gate` (51466227534), all pass. Publication guard run of 2026-12-23 (task `publish-2299e`), quoted by the orchestrating session: `OPERATOR MERGE READY: PR #2299 @ b0fca63afd5fa27a03055b80867838d84ae6b8a9 (every agent check passes)`, exit 3, as expected for an Operator-tier pull request. Review record: `Review: PASS @ b0fca63afd5fa27a03055b80867838d84ae6b8a9`, `Reviewer session: cli_948d72a0-9311-4c8f-bb82-bb96ee7e9027`
- [x] The pinned SHA is an ancestor of `development` once the change is merged (I-4): pull request 2299 was merged by the Operator on 2026-12-24T06:44:57Z as merge commit `1a692da773424d3700d69147d25af202a8f65042`; `git merge-base --is-ancestor ac333eac83a428f0db1f986fe63234cfb826320f 1a692da773424d3700d69147d25af202a8f65042` exit 0. The SHA is pinned by the delegate under OD-AF-51; the merge is recorded as a fact
- [x] The record holds the SHA, commands, exit codes, run ids, and the delegate, implementer and auditor identities

### Closed list: BLOCKER, repaired on the candidate

All listed commits are ancestors of the head of this record (`git merge-base --is-ancestor`, checked 2026-12-23). "Repaired" means the repairing commit is present; verification on the integrated candidate at the G2 SHA is still owed for every row.

| Item | Commit | Change impact | Affected requirement; work to repeat |
|---|---|---|---|
| AFS-W7-05 package repairs: regression gate reds (PR 2296) | `41b4ea40` | product and tests | gate checks; CI on the candidate |
| Checklist status vocabulary, FRZ counters, ladder check (PR 2297) | `02590d40` | `scripts/`, tests | FRZ counters and ladder gates |
| Scaffold host hook test with canonical ids (PR 2298) | `c21d046c` | tests | scaffold tests |
| COMPAT-X re-pin after the W7 repair merges | `822d9c81` | tests | COMPAT-X |
| PDC impact map entries and poisoned-chunk test (P17) | `12a4042867`, `a22c5352ca`, `e3f3b16b2f` | impact map (held), tests | enterprise audit impact map, retrieval poisoning gate |
| Impact map registered as non-resumable (P18) | `21a03723` | tests | restart inventory |
| Replay-X counter `historical_evidence_invalidated_by_later_changes` = 2 (run 51304973538, node `test_replay_x_closure_counters_computed`): 134 scoped dispositions | `532faab8c6`; further rows `b79d612bbd` | tests (`roadmap_replay_x`, COMPAT-X fixtures) | AFS-W6-04; replay-X gate |
| NPSC-5F identity node red on a candidate (run 51304956350, `test_npsc5f_final_head_matches_origin_development`): candidate and checkpoint split; the strict identity check still runs at the `development` checkpoint | `aa4c4913c3` | test | section 1.8a rule 5; `governance-fast` push run at the `development` SHA |
| DF-115, continuation id not scoped to tenant and task (the DF row names FRZ-TEN-04, FRZ-HRN-01; the input also names STA-04) | `8f22371805` | `pause.py`, `graph_runner.py`, `intake_runner.py`, continuation orchestration, resume claim preparation, ADR, tests | FRZ-TEN-04, FRZ-HRN-01; human pause tests, TENANT-X, replay-X rows |
| DF-117, debug delivery receipt and dead-letter routes without tenant scope (FRZ-TEN-04) | `1061459aa1` | `intergrax/debug/router.py`, test | FRZ-TEN-04; debug authority tests |
| DF-097, Legal flag documentation (the input names FRZ-DOC-01; the DF row names the FRZ-SEC / FRZ-TEN area). Documentation only; behaviour unchanged | `14a9e07a47` | Legal README, build document, `.env.example` | FRZ-DOC-01 |

### Closed list: BLOCKER, open and due before G2

The nine limitations of OD-AF-52 (DF-070, DF-072, DF-077 resume half, DF-078, DF-088, DF-103, DF-108, DF-031, DF-095) are accepted RESIDUAL (Operator decision 2026-12-23) and are not open blockers due before G2. No row is open at S3; the rows that were open are closed below.

| Item | State |
|---|---|
| (none open) | |

Closed at S3:

| Item | Closed by | Evidence |
|---|---|---|
| D-01 (PT-Q02 AFS-W4-01 part 1): the merge guard took an old debt ruling citation for a new one | `212fe74d52`, `afa2dc63fd`, `ac333eac83` | `tests/unit/governance/test_publication_contract.py` 302 passed at S3 (run by the orchestrator, log sha256 `c5d008302e594d8b547626e6b6601a66defbcad9c2b12a054e1ba408ac2468ca`); interim re-check by the PT-Q02 auditor at S3 (code reading, no verdict): NOT VIOLATED; formal verdict owed to AFS-W4-01 after the merge |
| G2 pin of S2 void for the later head | the delegate's pin of S3 | `held_path_freeze.v1.json`, `OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md` |

Closed at S2:

| Item | Closed by | Evidence |
|---|---|---|
| G2 pin of OD-AF-50 void for the later head | the delegate's pin of S2 | `held_path_freeze.v1.json`, `OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md` |
| Replay-X corrections and the row-head freshness nodes | `e43cfbb4a6`, `8ea37d9075` (ancestors of S2) | `replay_x.log` at S2, 217 passed |
| Integrated-candidate verification of the repairs above | runs at S2 and local logs | run record below, including what is not covered; documentation repairs have no test |
| DF-081 | `c153ffcd6d` (ancestor of S2) | row FIXED on the candidate; `ci full` 51436232434 success; verdict at the SHA the audit names |
| DF-005 | row stale, FIXED (AFS-W7-05-P26) | register row: 17 passed at `b52e5fa006`; not re-run at S2 |
| DF-051 | `0c7093bd15` | register row FIXED; not re-run at S2 |

### Closed list: BLOCKER, owed to a later rung

These stay BLOCKER and each still needs work. They are not due before G2.

| Item | Rung | Basis in the register row |
|---|---|---|
| DF-040, NT-01..16 red-first baseline not evidenced; handled in AFS-W7-05-P27, owed before M3 | AFS-W6-02 | condition 4 of AFS-W6-02; blocks a full Campaign B PASS; needs per-row evidence or an Operator ruling |
| DF-029, two EBH-7 identity tests red (`test_b5_executable_identity_test_vs_replay_head`, `test_b5_cli_all_pre_pytest_exit_zero`) | AFS-W6-11 (M3 TES rebind) | stays red until M3 rebinds TES; no repair during ARCH-FREEZE |
| DF-052, EDER closures after the independent audit: 23 PASS applied, 10 reopened, 1 pending evidence review (AFS-W7-05-P33). The register still shows EDER-D-0237 as CLOSED, so the counters count it as fixed although its independent verdict is NOT DETERMINABLE; the re-audit settles it using `enterprise_debt_register/evidence/EDER_D0237_PYRIGHT_NEXUS_LOOP_c153ffcd.log`. | AFS-W6-11 | specification AFS-W2-03 acceptance ("ready before AFS-W6-11"); no rejected row needs a held-path change per the three receipts and the two logs; rung classified by the delegate under OD-AF-51 rule 3 |
| DF-139, EDER-D-0449 and EDER-D-0450 need the same independent re-check as EDER-D-0456 / D-0458 | AFS-W6-11 | specification AFS-W2-03 acceptance; rung classified by the delegate under OD-AF-51 rule 3 |
| EDER-D-0569, open | AFS-W6-11 | its closure condition is the independent B6 re-execution at the freeze pin; AFS-W2-03 acceptance allows exactly such a row to stay PARTIAL until then |

### State read on this tree (P24, read-only, no pytest)

- DF-005: the three files `test_eder_p30_agent_edits.py`, `test_eder_p30_followup_edits.py` and `test_eder_p30_operator_register.py` exist; no `eder_p30` entry is in either known-red register. The row does not name the three failing nodes. `EDER_FINAL_APPLICATION_EVIDENCE_AFS_W2_03.md` (lines 29-31) records a later targeted run including all three files with one failure, the DF-051 node, and relaxed assertions in them. The count of three is therefore not confirmed as current; nothing is closed on that basis.
- DF-051: `test_edits_only_append_one_evidence_line_and_leave_pr2020_rows_alone` exists (`test_eder_p30_followup_edits.py:36`); not in either known-red register; not run.
- DF-052: `PENDING_REVIEW_RUN` is on 34 lines of `enterprise_debt_register/register.jsonl` (36 in the directory). Still true. Later (AFS-W7-05-P33): the 34 rows were audited and the marker is gone from `register.jsonl`; see DF-052.
- DF-040: `baseline_red` appears in `tests/unit/campaign_b/_pt_t01_matrix.py` only as the field default (empty), so no row sets it; row W6C-A3 of the W6 preparation checklist is unchecked. Still true.
- DF-029: both named tests exist in `tests/qualification/ebh_7/test_ebh_7_p03_b5_immutable_gates.py`; neither is in the known-red register; not run.

### Held-path need of the listed blockers

By the text of the DF rows, one listed BLOCKER requires a held-path change: DF-081 (`intergrax/`), under repair in P25. The rows of DF-005, DF-051, DF-052 and DF-040 name tests, the debt register or evidence only; the row of DF-005 states no cause, so where its repair lands is not determined. The row of DF-029 cites a file under `scripts/` and asks for no repair during ARCH-FREEZE. The other open items are pin, test and verification work.

### Closed list: RESIDUAL, accepted

DF-070, DF-072, DF-077 (resume half), DF-078, DF-088, DF-103, DF-108, DF-031 and DF-095 are accepted as RESIDUAL by the Operator's decision of 2026-12-23 (OD-AF-52). They are not FIXED and their return conditions stay. DF-081 is not among them: it is classified BLOCKER (above). DF-029 is not among them: it is a BLOCKER owed to AFS-W6-11. Already accepted limits, referenced and not re-decided: EX-D6-01, EX-D6-03, EX-D2-02, EX-D4-01.

### Closed list: FOLLOW-UP (outside the mandatory criteria)

DF-071 (also named with the new G2), DF-073, DF-074, and DF-118 to DF-132 (process, tooling and replay-X gate notes), DF-138 (pyright errors in `nexus_loop.py`). The contradictions between records are DF-133 to DF-135; DF-133 is owed to the re-audit at the new M3.

### Closed list: owed to later rungs (no held-path change expected; not G2 blockers)

- AFS-W6-04 / DP-60: counter 0 needs a new named qualification head and an independent audit at that head. Preparation found 23 rows needing corrected text, and two reversed historical assertions that must be re-run and recorded at the final head: STATE-X (`tests/qualification/state_x/_r3_r5_r1_r1_qualification_tests.py`, commit `a0c0f4f2a9`) and the EBH-2G-R1 gate (`tests/unit/rag/retrieval/test_ebh_2g_r1_retrieval_contract_typing_gate.py`, commit `52590f4fe3`). Other matrix stages were not all checked (232 stages).
- TENANT-X: `TENANT_X_DELTA_PIN_SHA` is still `a07699795568a1778e1e7a49528eaccc4d3ee721` (`tests/qualification/tenant_x/_final_production_delta.py:74`); update after the new G2.
- RB-2: IIAC session B audit and activation at the new G2 (activation reserved to the Operator, OD-AF-12); R re-bind.
- ECAP 2.C verdict bound to `4ca3faaa`: re-bind.
- G-24 single pytest process run: not done.
- Independent B6 acceptance for the new M3: not declared. FRZ-DEBT-01/04: EDER-D-0569 is `TRIAGE_PENDING` and needs the independent B6 at the freeze pin.
- 17 GAP rows (re-audit, documents, a re-run or environment; no new held code): HRN-01/02, TEN-04, SEC-01/04/05/08/09, PRD-07/08, REG-05/07, REL-03/05, DEBT-01/04/05. REG-05 test is in no M3 JUnit; REG-07 delta run is from a clean checkout.
- PLG-02 must become N/A WITH EVIDENCE (specification); wording open (OD-AF-46).
- 109 OPEN checklist rows (17 X-1, 5 W8, 87 others): re-audit at the new M3 and promotion.
- Every row of the deferred-findings register verified before CLOSED.
- The SHA ladder still shows M3 `026479a8` as locked; the R, FCS and M3 rows describe the previous G2.

The row and stage counts in this subsection are the orchestrator's; this record did not recount them.

### Closed list: ENV class (never claimed as PASS)

- 22 environment nodes, KR-52..KR-56 (`PENDING-ENV`): Redis 8, Qdrant 5, Kafka/RabbitMQ 4, PostgreSQL 1, Ollama 4; never proven in this environment.
- FRZ-SEC-05: the AW-7C PHYSQ replay as root on Ubuntu was never run.
- `test_r59_r4_real_durable_postgres_host_failover_preserves_single_effect` needs `psycopg`; `test_build_legal_registry_materializes_agent` (`applications/legal_application/tests/host/test_legal_tool_wiring.py`) needs `qdrant_client`.

### EDER state, known-red state, environment evidence, missing audits

- EDER (`scripts/qualification/eder_freeze_counters.py`, run 2026-12-23 on this branch): 1073 rows; ACCEPTED-RESIDUAL 613, FIXED 264, N/A-EVIDENCED 195, UNDISPOSED 1 (`TRIAGE_PENDING`); partial 1; `freeze_ready` false.
- Known-red register (`known_red_register.v1.json`): FIXED 38, PROVEN-ENV 8, OUT class 6 (KR-12, KR-47..KR-51), PENDING-ENV 5 (KR-52..KR-56). The seven freshness nodes above are not registered.
- Environment evidence: only what the earlier records hold; nothing new is claimed.
- Missing audits: the AFS-W6-04 independent audit, the independent B6 for the new M3, IIAC session B, the re-audit of GAP and OPEN rows at the new M3, the ECAP re-bind.

### Closing statement (rule 1)

This list is closed as of 2026-12-23 at the head of this record. After it is closed only a BLOCKER (section 1.8a rule 4) is added.

### Preparation is not a verdict

The replay-X readings used here are preparation at a candidate head (`aa4c4913c3`). AFS-W6-04 stays open until a named qualification head and an independent audit at that head. No ENV node is claimed as PASS, and nothing that was not run is reported as passed.

## Selective requalification for the DF-115 repair (specification 1.8a rule 2)

Item AFS-W7-05-P40. Commit `8f22371805` (AFS-W7-05-P21, DF-115) changed two frozen source files and refreshed neither drift pin. Full CI run `51368930793` at `ea0ab5511c5356aaa8b5d58704fc849427259295` was red on two tests with one cause (`df115-stale-drift-pins`). This section records what was re-run; it gives no verdict.

Files changed by `8f22371805` and the pin-type gates they feed:

| Changed file | Gate fed |
|---|---|
| `intergrax/runtime/nexus/orchestration/graph_runner.py` | controlled-alignment source freeze (`test_source_freeze_gate`); natural-alignment source freeze baseline, inherited by the model matrix freeze (`test_source_freeze_passes_on_repository`) |
| `intergrax/runtime/execution/suspended_operation/hitl_resume_claim_preparation.py` | EE-final execution core drift (`test_ee_final_enterprise_no_execution_core_drift_since_revalidation`) |
| `intergrax/runtime/human/pause.py`, `intake_runner.py`, `internal_continuation_orchestration.py` | no hash or commit pin found |
| `test_g5b_hitl_resolution.py`, `test_afs_w7_05_pause_continuation_scope.py`, ADR-UCA-6C | no hash or commit pin found |

The two reds of run `51368930793`:

- `test_controlled_alignment_matrix.py::test_source_freeze_gate`: one blob, `graph_runner.py`.
- `test_ee_final_enterprise_execution_engine_certification.py::test_ee_final_enterprise_no_execution_core_drift_since_revalidation`: `hitl_resume_claim_preparation.py`.

Pin values:

- `source_freeze_baseline.json` (controlled alignment, written by `write_source_freeze_baseline`): `graph_runner.py` content hash `e85241909489...` to `84640629c29a...`, semantic fingerprint follows that one blob, `repository_head_sha` `8cf17935be` to `ea0ab5511c`. No other blob changed.
- `REVALIDATION_COMMIT`: `fcf6743849f01996b9bb06708bf44ba6aadd4dea` to `8f22371805743e10135795d5af66ca9ab1a62fc6`, with row 195 in `EE_FINAL_EXECUTION_CORE_DRIFT_REVIEW.md` (implementer reading of the diff, not an independent audit) and the pin row of the EE-final certification document.

Re-run on the working tree of this change:

- `uv run python -m pytest tests/unit/testing_support/decision_e2e/controlled_alignment/test_controlled_alignment_matrix.py tests/unit/runtime/architecture/test_ee_final_enterprise_execution_engine_certification.py tests/unit/docs/test_ee_post_freeze_documentation_gates.py -q --tb=short`: exit 0, 34 passed.
- `uv run python -m pytest tests/unit/testing_support/decision_e2e/model_matrix/test_model_matrix_qualification.py -q --tb=short -k source_freeze`: exit 1, 1 failed, 25 deselected.

Repaired 2026-12-23 (AFS-W7-05-P45): the natural-alignment baseline was re-recorded with its writer after a review of the four commits behind its two drifted blobs, recorded in `AFS_W7_05_P45_NATURAL_ALIGNMENT_FREEZE_RECORD.md`. No live model run was re-executed. The model matrix baseline did not drift and is unchanged. The pin table and the test coverage are in "Pin identification under AFS-W7-05-P45" below.

Earlier statement, as written 2026-12-23 under AFS-W7-05-P40 and superseded by the paragraph above: "Not repaired here: the natural-alignment baseline (recorded head `0d9b8dd7ca`) differs in `graph_executor.py` and `graph_runner.py`. `graph_executor.py` was last changed by `008513a0e6` (2026-12-14), before the DF-115 repair, so the red does not start with it. The failing node is not selected by the CI marker expression `gate and not no_ci`. Its re-capture would also accept the earlier change and is outside this item."

Left unchanged and not re-run: the `fcf6743849` literals in `tests/qualification/roadmap_replay_x/_afs_w7_05_closure_prod_delta.py` (they name the commit that made a change, not the pin), and the path lists under `tests/qualification/` that name the changed files.

## Pin identification under AFS-W7-05-P45 (2026-12-23)

Scope set by Operator order of 2026-12-23: no verification wider than the runs already started. Inputs are the files changed since the previous G2 `a07699795568`. "Checked by" names either a verifier called on that one baseline or a run that had already finished.

| Pin | Read by | Changed input | In CI | Result and checked by | Action |
|---|---|---|---|---|---|
| controlled alignment `source_freeze_baseline.json` | `test_source_freeze_gate` | `graph_runner.py` | yes | match (verifier, 9 checks) | none |
| natural alignment `source_freeze_baseline.json` | model matrix `test_source_freeze_passes_on_repository` | `graph_executor.py`, `graph_runner.py` | no | was mismatched; now match (verifier, 18 checks) | re-recorded at `e57c4e3645` |
| model matrix `source_freeze_baseline.json` | same test | inherits the two above | no | match (verifier, 33 checks) | none |
| EE-final `REVALIDATION_COMMIT` `8f22371805` | EE-final certification test | execution core | yes | match (finished run) | none |
| `typ_ratchet_baseline.v1.json` | `check_frozen_contract_typ_ratchet` | `execution_continuation.py` | yes | match (`TYP_RATCHET_PASS`) | none |
| final manifests and `FINAL_INDEX.json` (G2 `21a03723e5`) | `check_arch_freeze_manifest_drift check` | product tree | yes | match (official check) | none |
| NPSC-5F R1 to R4 protected drift pins | `testing_support` and architecture tests | runtime | part | match (finished runs) | none |
| STATE-X audited head scope | `test_state_x_p0_baseline.py`, `test_state_x_final_parent.py` | working tree | part | match after commit (136 passed) | none |
| TENANT-X production delta | tenant_x and qual_x tests | runtime | yes | match (99 passed) | none |
| replay-X dispositions and row heads | roadmap_replay_x tests | product tree | part | match (209 passed) | none |
| COMPAT-X semantic identity and repin delta | compat_x tests | contracts, records | part | match (101 passed) | none |
| IIAC activation record, EBH-7 artifact digests | activation gate, EBH-7 verifier | records | not determined | recorded hashes equal current content (static hash match) | none |
| EBH-7 B5 executable identity (`TEST_EXECUTION_SHA` `4eb7eb1a89`) | `test_ebh_7_p03_b5_immutable_gates.py` | product tree | no | mismatched; recorded class DF-029 (rebind belongs to AFS-W6-11) | none |
| EBH-7 F10 normative matrix | `test_ebh_7_b6_f10_f11_corrective_gates.py` | product tree | yes | mismatched; recorded known red (EBH-7 identity and F10 classifier row) and DF-044 | none |

Not pins of this kind: the `*.draft.json` manifests and the run-time evidence records (ECS, EQO, verdicts, attestations) hold hashes of older versions as history. The held-path G2 pin is not part of this item.

Other failures seen in the finished runs:

- `test_npsc5f_final_head_matches_origin_development`: branch position (`HEAD 274d3fd38b != origin/development cd52492304`), recorded class OD-AF-14B (see the classification above in this record).
- `test_ebh7_int2e_sqlite_relational_resolve_from_profile`: environment (`mandatory dependency 'duckdb' missing`).
- Two STATE-X nodes failed once while the re-recorded baseline was uncommitted (`git diff` against HEAD) and passed after the commit.

Test coverage, stated plainly:

- Run to completion: decision_e2e (43 passed, 1 skipped), NPSC-5F testing_support and launcher checkpoint (75 passed), NPSC architecture (473 passed, 1 failed), EE-final and post-freeze documentation gates (23 passed), TYP ratchet (19 passed), tenant_x and qual_x (99 passed), compat_x (101 passed), replay-X (209 passed), six governance files (229 passed), STATE-X and HARNESS-01 (136 passed), TRACE-X (207 passed), EBH-7 (140 passed, 5 failed), PDC-X, CONFIG-X and ENT-AUDIT-X impact files (233 passed).
- Not completed: the EVOL-X, DIST-SCALE-X and LKW Windows group (7 files) was stopped before its end; its output showed failure marks that are not classified.
- Not run: eleven governance files of the merge guard, review record and publication group (the sub-agent hook refused the command).
- Correction (AFS-W7-05-P37): this line said that the remaining coverage is the CI full profile at the new head. That is not so: `ci full` does not run `tests/qualification/roadmap_replay_x`, `evol_x` or `dist_scale_x`. What was run at S2 is in the run record below.

## Checkpoint verification run record at S2 (AFS-W7-05-P37)

- Candidate S2: `3369b19d159fece383f96c6abb856ae0f4045bf8`; tree id `48d7b34a28c94b9e636f7c8abc8ddf9f2c356c87`.
- Stage: candidate stage of section 1.8 as corrected by OD-AF-53 (in force only when the carrying pull request is merged). Item (1), the push run of `governance-fast` at the `development` SHA, is owed at the development stage. No checkpoint PASS is claimed.

| Run | Event, ref, run `headSha` | What it checked out | Conclusion | What it covers |
| --- | --- | --- | --- | --- |
| [51436232434](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436232434) | `workflow_dispatch`, `afs-w7-05-g2-package`, `3369b19d15` | S2 | success (`ci full @ S2`; `governance-fast`, `pt-b01` and `evol-x-b4-preflight` skipped) | checkpoint full gate; the ten PT-G01 files run in its `governance-quality` shard (1977 passed) |
| [51436043798](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436043798) | `pull_request` (PR 2299), `3369b19d15` | pull request head S2 | success, `governance-fast` success | checkpoint governance test set at the candidate stage; CI head run |
| [51436301318](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436301318) | `workflow_dispatch`, `development`, `cd52492304` (the `development` head, not the candidate) | S2 (`QUALIFICATION_SHA`, run log) | success | PT-B01: `tenant_x` 238, `dup_x` 44, R15 node 1, `trace_x` 743 passed |
| [51436043730](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436043730) | `pull_request` (PR 2299), `3369b19d15` | pull request head S2 | success | boundary gates |

| Log | Result at S2 | sha256 |
| --- | --- | --- |
| `replay_x.log` (`tests/qualification/roadmap_replay_x`) | 217 passed | `25bb15e3312ac403df8d0e68479c9ac4f8f5b1585d749f2246f35dfb2232a09d` |
| `evol_gates.log` | 62 passed | `77707dabbb04703bf53a6be56a94867123e3322922c62330a88e299de8a68f6c` |
| `dist_scale_review_defects.log` | 75 passed, 1 skipped | `c32536987b804adb5c9015b50088ab52e6a382f89ac8d7f8bfbf4481ea1fa244` |
| `evol_preflight_b4.log` | 8 failed, 497 passed, 3 skipped (`WinError 3` and missing scope baseline under a deep `--basetemp`) | `414b7d66c45507c61591ab43f8d41891ba07c3f84bdb5cb219f454596e2b8191` |
| `evol_preflight_b4_shortpath.log` (short `--basetemp`) | 8 passed; the log itself prints no SHA and no node ids, so the identity of the eight nodes rests on the producer's statement | `9954c68ec898090a5c070954af06b2a814b1fda7578bb574a80e89eaa6c327d6` |

- `test_evol_x_closure_preflight_b4.py` is not run by `ci full` (marker `unit` only; its job was skipped): local evidence only.
- Not covered: the model matrix source freeze test (verifier match only); the classification of the earlier LKW Windows failure marks; the eleven governance files named as not run under AFS-W7-05-P45 were not identified one by one.
- Known-red: no `EXPECTED-RED-UNTIL` entry; the four runs concluded success.

Closing statement (rule 1), updated: at S2 no BLOCKER due before G2 is open. BLOCKERs owed to later rungs stay as listed above.

## Selective requalification for the D-01 repair (specification 1.8a rule 2, AFS-W7-05-P59)

Static identification, nothing wider run. It was made for the superseded candidate `afa2dc63fd`; `git diff --stat afa2dc63fd ac333eac83` names the same two files, so the set is unchanged and the analysis is not repeated. Changed between S2 and S3: held, `scripts/governance/agent_merge.py`; not held, `tests/unit/governance/test_publication_contract.py` and the pin records of the S2 pin change (this record, the decision register, the SHA ladder, the deferred findings list, `held_path_freeze.v1.json`, the final manifests, the OD-AF-50 and OD-AF-54 records). A string search over `tests/qualification` found no read of those records by `roadmap_replay_x`, `evol_x`, `dist_scale_x`, `tenant_x` or `trace_x` (`dup_x` and `roadmap_replay_x` read other registers with similar names).

Affected requirement and gates: the Operator-reserved debt decision that the merge guard enforces (C-GATE, finding D-01); the guard's tests under `tests/unit/governance`; the held-path pin; the manifests; `governance-fast`, `ci full`, the pre-G2 phase check and `strict-certify`.

Rows of the table "Pin identification under AFS-W7-05-P45":

| # | Pin | Input includes `scripts/governance/`? | At S3 |
|---|---|---|---|
| 1 | controlled alignment source freeze baseline | no | carried over |
| 2 | natural alignment source freeze baseline | no | carried over (verifier match at S2, not in CI) |
| 3 | model matrix source freeze baseline | no | carried over |
| 4 | EE-final `REVALIDATION_COMMIT` | no (execution core) | carried over |
| 5 | TYP ratchet baseline | no (frozen contracts) | carried over |
| 6 | final manifests and `FINAL_INDEX.json` | yes (tree of the pinned commit) | affected: regenerated at S3; drift check below |
| 7 | NPSC-5F protected drift pins | no (runtime) | carried over |
| 8 | STATE-X audited head scope | yes (`scripts/` is a forbidden-change prefix) | affected: the two diff nodes compare the working tree with `HEAD` on this line, so a clean checkout of S3 yields no changed path; `test_state_x_final_parent.py` is gate-marked and part of `ci full` |
| 9 | TENANT-X production delta | no (diff between two fixed SHAs) | carried over |
| 10 | replay-X dispositions and row heads | no (`intergrax`, `agents`, `applications`) | carried over |
| 11 | COMPAT-X semantic identity and repin delta | no (`scripts` excluded) | carried over |
| 12 | IIAC activation record, EBH-7 artifact digests | no recorded hash of the changed file found by search | carried over |
| 13 | EBH-7 B5 executable identity | product tree | carried over as mismatched (DF-029), not a pass |
| 14 | EBH-7 F10 normative matrix | product tree | carried over as mismatched (known red, DF-044), not a pass |

Evidence items of the run record at S2. The delegate did not produce the test results; it confirms the carry-over from the identity of their inputs:

| Evidence | Carry-over to S3 |
|---|---|
| PT-B01 run 51436301318 (`tenant_x`, `dup_x`, R15, `trace_x`) | carried over: no changed file is read by these tests |
| `replay_x.log` | carried over: product roots and replay-X records unchanged |
| `evol_gates.log` | carried over: `intergrax/` and `scripts/qualification/` unchanged |
| `dist_scale_review_defects.log` | carried over: no read of a changed file found |
| `evol_preflight_b4.log`, `evol_preflight_b4_shortpath.log` | **not carried over**: the B4 verifier binds the whole `scripts/governance` tree (`_BOUND_TREES`), so the input identity is broken. Its binding compares each file with its own `HEAD` blob and no import of the changed module was found, so no change of outcome was expected. Replaced by the run of the whole file at S3 (below): 506 passed, 2 skipped |

## Checkpoint verification run record at S3 (AFS-W7-05-P59)

- Candidate S3: `ac333eac83a428f0db1f986fe63234cfb826320f`; tree id `0d24673a8c6912150763e363e8e57d82e831c000`.
- Stage: candidate stage of section 1.8 as corrected by OD-AF-53 (in force only when the carrying pull request is merged). Item (1) is owed at the development stage. No checkpoint PASS is claimed.

| Run | Event, run `headSha` | Conclusion | What it covers |
| --- | --- | --- | --- |
| [51457388850](https://github.com/jakbuczarnecki/intergrax/actions/runs/51457388850) | `workflow_dispatch` (`ci full`), S3 | success (16 jobs success, none failed; `pt-b01`, `governance-fast` and `evol-x-b4-preflight` skipped) | checkpoint full gate; PT-G01 in `governance-quality`; governance tests of the merge guard |
| [51456259322](https://github.com/jakbuczarnecki/intergrax/actions/runs/51456259322) | `pull_request` (PR 2299), S3 | success, `governance-fast` success | checkpoint governance test set at the candidate stage; CI head run |
| [51456259188](https://github.com/jakbuczarnecki/intergrax/actions/runs/51456259188) | `pull_request` (PR 2299), S3 | success | boundary gates |

`held-path-freeze` run 51456259183 at S3 is red, as expected before the pin change reaches the pull request.
| [51456259384](https://github.com/jakbuczarnecki/intergrax/actions/runs/51456259384) | `pull_request` (PR 2299), S3 | success | manifest drift on the pull request head |

The remote head of `afs-w7-05-g2-package` was S3 during these runs. Run 51454614336 (`ci full` at the superseded candidate `afa2dc63`) ended failure on one runtime-shard node (`test_l3r8_cross_process_terminal_wins_before_revocation`, `OperationalError: disk I/O error` in a cross-process SQLite race; DF-058 / DF-110); the same shard is success in run 51457388850. It binds nothing at S3.

Delegate's own checks at S3 (detached checkout of S3):

| Command | Exit | Result |
| --- | --- | --- |
| `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; log sha256 `8270371f7baed5262d677d44d560c6ab80e91b67e7d029dea1456d2859fb58da` |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-pin/s3c/b1` | 0 | `strict_pass=true`, `unresolved_mandatory_pairs=0`, `execution_sha` = S3; summary sha256 `6a398f0952aa9f0c8b9ceb4329716407c1f89503bfec66a0a6197e03ee7c0938` |

### B4 preflight at S3

Run by the orchestrating session (not by the delegate) in the worktree of the repair implementer, HEAD S3, clean before and after, Windows, short `--basetemp`, 2026-12-23T23:08:45Z to 23:34:10Z. The whole of `tests/unit/qualification/test_evol_x_closure_preflight_b4.py` (508 collected items) as eight separate pytest processes, each a disjoint slice `items[i::8]` (session plugin `igx_slice.py`, sha256 `2b6a36e3aff28d9ec10dc48531e6a4fb09a020238f15d4d0e6a61bfd0dfc7b3d`; no xdist): 506 passed, 2 skipped, 0 failed, 0 errors, all eight exit 0. The two skips are the file's own guards for the published B6 acceptance (lines 1267 and 2284). The delegate checked the log hashes and summary lines; the HEAD of the run rests on the orchestrating session's statement. Logs are session files, not committed.

| Log | Result | sha256 |
| --- | --- | --- |
| `b4f-0.log` | 64 passed | `82517eab141c3227542cfd12558cbd64385c4e97708f48ae0c0d4165dc60757d` |
| `b4f-1.log` | 64 passed | `e16130cf2a56d211fc1cde3ce8735e57458f422ffd4955a851f64c1908040384` |
| `b4f-2.log` | 63 passed, 1 skipped | `4a52ceba30ad55f75f831bf8317689ab86b1d69d9bf29ecb739a86129b7cfd80` |
| `b4f-3.log` | 64 passed | `a3e391ad2329e3522af6d0e745a0ea92f8d4ae32951d3236bd2aefa1033d2f2e` |
| `b4f-4.log` | 63 passed | `214c19c0d8c9f39ef45431ce23041849f36a6781dcf52b6b167dcbe0bd106975` |
| `b4f-5.log` | 62 passed, 1 skipped | `51bdab96f6ad9689caae9920f993b59a80d44e65c5d19f52ce9eb732ac21b979` |
| `b4f-6.log` | 63 passed | `e98cbae234346fd6b12ea31a0a9ec5b7f816da3277a5977f50dbbeb6cd9f82d6` |
| `b4f-7.log` | 63 passed | `9ebd0410df43955c86ca0749e1a78745fc20d707cce0275f344720591603677b` |

Summary file `b4_full_ac333eac_summary.txt` sha256 `60c4c572b00d6eb5bd97b31667ec6529efb8b5319bb9c6e8d9e42e6daf793321`. Before that, the eight nodes that had failed under a deep `--basetemp` passed alone (8 passed, 500 deselected; log sha256 `835b6d7fbf18778e31840b55dbb25720aa6e17f9a424d6bbc80b073ae57a8452`). The file carries only the `unit` marker, so `ci full` is no evidence for it.

Closing statement (rule 1) at S3: no BLOCKER due before G2 is known to be open. The formal PT-Q02 verdict on D-01 follows the merge. BLOCKERs owed to later rungs stay as listed above.

### Development stage at M (AFS-G2-02-P57)

Added after the merge of pull request 2299 (merge commit M `1a692da773424d3700d69147d25af202a8f65042`, parents `cd52492304400b576d63878cbca37fd6bf70091e` and `b0fca63afd5fa27a03055b80867838d84ae6b8a9`; merged by the Operator, which puts OD-AF-53 in force). It settles item (1), which the sections above record as owed. The candidate is S3.

| Run | Event, ref, run `headSha` | Conclusion | Job and artifact |
| --- | --- | --- | --- |
| [51529389294](https://github.com/jakbuczarnecki/intergrax/actions/runs/51529389294) (Regression gate) | `push`, `development`, `1a692da773424d3700d69147d25af202a8f65042` | success (ended 2026-12-24T06:55:41Z) | `governance-fast` job 159251832776 success (06:45:07Z to 06:52:13Z); JUnit artifact `governance-fast-1a692da773424d3700d69147d25af202a8f65042-51529389294-1` (id 17745890122), digest `sha256:79861633f21f1400904b478bd047eeea86c30d798dfe049395d5b5050aac9af0` |

Other jobs of the same run that were not skipped, all success: `ci-smoke` 159251832324, `evol-x-b4-preflight` 159251832484, `governance-policy-pin` 159251831924, `adas-tests` 159251832762.

Held-path difference G2..M, exit 0, output empty:

`git diff --name-only ac333eac83a428f0db1f986fe63234cfb826320f 1a692da773424d3700d69147d25af202a8f65042 -- intergrax agents applications scripts .github pyproject.toml uv.lock docs/project/maintainers/qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md`

The `governance-fast` job concluded success and the held-path difference is empty, so the AFS-G2-01 checkpoint verification is met at both stages: candidate stage at S3 (runs above), development stage at M (this run). This is the checkpoint verification only; it is not a G2 PASS or a qualification status.

### Development stage at M for G2 f8085e40 (AFS-W7-05-P137)

The candidate stage for this G2 (`f8085e40f474460bf00fa8cc0357d539f4cecd53`) is recorded in [OD-AF-58](arch_freeze_program/operator_decisions/OD-AF-58-G2-REPIN-FINAL-REPAIR-PACKAGE-S3-2026-12-25.md), section "Checkpoint". The development stage is recorded here, at M = `e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c`, the merge commit of pull request 2314.

| Run | Event, ref, run `headSha` | Conclusion | Job and artifact |
| --- | --- | --- | --- |
| [51694359741](https://github.com/jakbuczarnecki/intergrax/actions/runs/51694359741) (Regression gate) | `push`, `development`, `e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c` | success | `governance-fast` job 159800294885 success (00:30:36Z to 00:38:47Z, 2026-12-25); JUnit artifact `governance-fast-e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c-51694359741-1` (id 17811414597), digest `sha256:327b352505a1b8de34407c3dadd9d972779c8c14c8547b5ed63737adf00b13b1` |

Other jobs of the same run that were not skipped, all success: `ci-smoke` 159800294377, `evol-x-b4-preflight` 159800294011, `governance-policy-pin` 159800294248, `adas-tests` 159800294494. The `boundary-gates` push run 51694359824 at the same `headSha` concluded success.

Held-path difference G2..M, exit 0, output empty:

`git diff --name-only f8085e40f474460bf00fa8cc0357d539f4cecd53 e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c -- intergrax agents applications scripts .github pyproject.toml uv.lock docs/project/maintainers/qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md`

`git merge-base --is-ancestor f8085e40f474460bf00fa8cc0357d539f4cecd53 e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c` exited 0.

The `governance-fast` job concluded success and the held-path difference is empty, so the AFS-G2-01 checkpoint verification is met at both stages for this G2: candidate stage per OD-AF-58, development stage at M (this run). This is the checkpoint verification only; it is not a G2 PASS or a qualification status.

Facts of the merge: pull request 2314, head `ca667beac20905e70f92bf31c66a56cc40b120e0`; its description carries the review record line `Review: PASS @ ca667beac20905e70f92bf31c66a56cc40b120e0` and `Reviewer session: cli_29bba33b-2fd9-4850-9d80-1357d99f64c0`. It was merged by the merge guard as `e7d7c26ae38af0bfecbbb71fc3e5db3a3cc26f8c` on 2026-12-25T00:30:28Z (class elevated, guard session `cli_2b0e497f-15f7-4334-b0a2-84e089b93a43`). The G2 is pinned by the delegate under OD-AF-51.

Not at this stage: PT-B01, PT-B02 and PT-V03 are owed at their own rungs; the `pt_b01` run 51681767544 at the earlier candidate `67d5041ee` was red for missing replay-X disposition rows (repaired on the test side by item AFS-W7-05-P134, pull request 2315, open and not merged when this was written); no PASS is claimed for them here.

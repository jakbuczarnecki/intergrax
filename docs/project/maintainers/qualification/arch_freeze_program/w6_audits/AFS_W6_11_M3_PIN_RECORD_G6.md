# AFS-W6-11 M3 pin record at G2 `ac333eac` (M3 = `9d91c8120c`)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-11; sections 1.8 and 1.8a). Item: AFS-W7-01-R2. Date: 2026-12-24.

**Status: the pin is prepared and not complete** while the conditions of section 13 are open. M3 = `9d91c8120c83b6de36e1d7f164f78e351ee97002` is **pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator**, subject to those conditions; the pin takes effect only when they are answered and the change carrying this record is on `development`. The record states facts and quotes the verdicts of other parties; it gives none of its own. Earlier record: [`AFS_W6_11_M3_PIN_RECORD.md`](AFS_W6_11_M3_PIN_RECORD.md) (history).

## 1. Candidate

- M3 = `9d91c8120c83b6de36e1d7f164f78e351ee97002`, tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`, merge of #2306.
- IMPLEMENTATION_SHA = FREEZE_CERTIFICATION_SHA = TEST_EXECUTION_SHA = M3 (ladder rows changed in this change).
- EBH-7 MANIFEST `TEST_EXECUTION_SHA` = M3.
- G2 = `ac333eac83a428f0db1f986fe63234cfb826320f`; FCS = `913a48767b831106ba84594455a070e24cbcb7ce`. `git merge-base --is-ancestor` exit 0 for G2, FCS, R `f91e0e77f16e701f24d9f50bfd02b0ed4fe8bfda` and P1 `ecae3ff92e969a63870ce9e362105e6d0fa900a4` against M3, and for M3 against the branch head `712be459b636e6835265dfb7fbcab2c24b24e34b` (`development` when this work started).

## 2. Product tree equals G2; changes after M3

- `verify_held_path_freeze --repo-root . --head 9d91c8120c83...` exit 0: `FREEZE_HOLD: 0 held path(s) changed since ac333eac..., 0 without a valid exception`.
- `verify_iiac_policy_activation --repo . --require-in-force` exit 0: `IN_FORCE @ IIAC-2026-11-05.1 from ecae3ff9...`, product qualification `IN_FORCE_PRODUCT_CERTIFIED`.
- `check_arch_freeze_manifest_drift.py check --root .` exit 0 (the script is under `scripts/maintenance/`).
- History of the delta: at `712be459b6` it was 70 paths, 69 under `docs/` and `tests/unit/qualification/test_eder_p30_operator_register.py` (changed by PR #2311). PR #2313 restored that file to its M3 content (DF-176).
- Delta M3 -> `9d919ccf4e` (`development` `1b75241d537db26073154cef4e86d534bcd75bc6` and the branches of section 9 merged): 179 paths, all under `docs/`. No held path. The edits of this change on top of that head are under `docs/`.

Identity history (EBH-7, M3 to head):

1. After PR #2311 the identity check from M3 to `712be459b6` failed (exit 1, log `19_identity.log`): `Executable tree identity violated: tests/unit/qualification/test_eder_p30_operator_register.py`, the only violation. The file was then re-run once: `uv run pytest <file> -q`, 9 passed, exit 0 (log `17_pytest.log`).
2. PR #2313 repaired it: the file is back at its M3 content (DF-176).
3. At `9d919ccf4e45bcd52c546b5e504c8623fe465f6a`:

```text
cmd: executable_identity_violations('9d91c8120c83b6de36e1d7f164f78e351ee97002', HEAD)   (tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py)
result: () ; exit=0 ; log 24_identity_fn.log
cmd: verify_ebh7_p03_immutable_evidence.py --mode identity --test-execution-sha 9d91c8120c... --replay-head-sha 9d919ccf4e45bcd52c546b5e504c8623fe465f6a
result: executable_tree_identity=PASS ; diff_paths_count=179 ; exit=0 ; log 25_identity.log
cmd: uv run pytest tests/unit/qualification/test_eder_p30_operator_register.py -q --basetemp D:/Projekty/_wt/intergrax/_scratch/m3pin/t2
result: 9 passed ; exit=0 ; log 31_pytest.log
```

The logs are preserved outside the repository in `.tmp/proof/w7-01-m3-pin/`.

## 3. Dependencies

Carried from the earlier record. For each pull request number the merge commit, and for `4adf0d39e8` the commit, was found to be an ancestor of M3.

| Dependency | Closing PR / record |
|---|---|
| AFS-W6-04 | #2153 (replay counter record), #2161 (independent verdict) |
| AFS-W5-01 | #2140 |
| AFS-W5-03 | #2131 |
| AFS-W5-04 | `4adf0d39e8` |
| AFS-W5-06 | #2143, `AFS_W5_06_MATRIX_ATTESTATION.md` |
| AFS-W2-02 (D01, D05, D07) | #1646 |
| AFS-W6-02 | #2180 |
| AFS-W6-10 | #2186 |
| AFS-W6-09 | #2156 |
| AFS-W5-12 | #1537 |
| AFS-W2-03 | #2189; EDER package #2311 (section 7) |
| soft: AFS-W6-05 | #2163, #2166 |
| soft: AFS-W6-06 | #2157, #2164 |
| soft: AFS-W6-01 | #2168, #2176, #2188 |

## 4. Known-red set

Source: `known_red_register.v1.json`, 57 rows.

| Disposition | red_class | Rows |
|---|---|---|
| FIX | FIXED | 38 |
| ENV | PROVEN-ENV | 8 |
| ENV | OUT (KR-12, Operator decision AF-PKG2-KR-43) | 1 |
| OUT | OUT (KR-47 to KR-51, OD-AF-45) | 5 |
| ENV | PENDING-ENV (KR-52 to KR-56) | 5 |

No open FIX row and no EXPECTED-RED-UNTIL row. KR-52 to KR-56 are ENV rows whose proof is owed after the pin (proof route of OD-AF-47 ruling 3, one workflow run after M3); they are not passed.

## 5. Replay and section 1.8 checkpoint

Replay: run 51553970662, `ci ebh7_p3_l3 @ 280bb9eb...`, `workflow_dispatch`, headSha `280bb9eb19af1df634258d7ad1ae82231a984025`, job 159332537649, success; TEST_EXECUTION_SHA = M3. Figures as quoted by the B6 verdict record: JUnit 766 testcases, 757 passed, 9 skipped, 0 failures, 0 errors; artifact `ebh7-p03-l3-9d91...`, digest `sha256:22afb7b62a784627ea5b4b51e85f4f70ed9c6f651b52b19cc85d21b7e28e0dfc`. Replay record: PR #2308.

Section 1.8 checkpoint at M3:

| Item | Run | Result |
|---|---|---|
| (1) `push` run of `Regression gate` | 51549282721, headSha M3 | success; `governance-fast` job 159317050470 success, `ci-smoke` job 159317049589 success |
| (1) JUnit artifact | `governance-fast-9d91c8120c83b6de36e1d7f164f78e351ee97002-51549282721-1` | digest `sha256:63b5d360a9b8dfe94e08b61c76459d2d2bb01227c1e97896b2f382c98ab66d45` |
| (2) `ci full @ 9d91c812...` | 51553389970, `workflow_dispatch`, attempt 2, headSha M3 | success (nine `gate-tests-shard` jobs, `gate-tests`, `gate-closeout` 159342629706) |

Not cited as green: run 51549521490 (`ci full` at M3, attempt 1, failure; only `gate-tests-shard (runtime)` job 159317852780 failed, node `test_l3r8_cross_process_terminal_wins_before_revocation`, `OperationalError: disk I/O error`, 1 failed, 8106 passed, 3 skipped). The race is recorded as DF-110; its cause is not established. Attempt 1 of run 51553389970 also concluded failure (jobs `runtime-qual-5e` 159330644230, step "Initialize containers", and `gate-tests` 159338646235); in that attempt the `runtime` shard job 159330644104 passed (8107 passed, 3 skipped). No red test is tolerated by this pin and no register row was changed for it.

## 6. Independent B6 (quoted)

[`AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md`](AFS_W6_11_B6_M3_G6_VERDICT_RECORD.md), verbatim: "**Audit verdict: PASS**" at M3 candidate `9d91c8120c83...`; and "**B6 acceptance is not declared by this record.**" Audit run id AFS-W6-11-P65.

Independence of the AI auditor at this M3: [`OD-AF-55`](../operator_decisions/OD-AF-55-B6-AI-AUDITOR-INDEPENDENCE-M3-9D91C812-2026-12-24.md) (Operator statement "Zatwierdzam opcję A", 2026-12-24T10:13:46.507Z). It covers independence only; it does not decide the verdict, its acceptance or the pin.

Other independent verdicts at this SHA, quoted as theirs; each states it applies only if M3 is pinned to exactly this SHA:

- `../w7_records/AFS_W7_03_ECAP_2C_VERDICT_RECORD_9D91C812.md`: "ECAP 2.C VERDICT: PASS 9d91c8120c83b6de36e1d7f164f78e351ee97002 FREEZE run 51549507150, 91/91 executed, 0 skipped, 0 findings; gate exit 0 with BLOCKER=0, unclassified=0, expired debt=0".
- `../w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD_9D91C812.md`: "PT-VBN VERDICT: 7/7 PASS 9d91c8120c83b6de36e1d7f164f78e351ee97002". Its own limits apply, including that it does not cover cross-process behaviour of the L3-R8 file.

## 7. EDER facts (AFS-W2-03)

Run at `712be459b6` and again at `9d919ccf4e` (logs `28` to `30`, `32`), with the same results. Whether EDER is ready depends on open condition 2 (section 13).

- `check_enterprise_debt_register.py`: exit 0, `OK: enterprise debt register check`.
- `ec_register_triage.py --check`: exit 0.
- `eder_freeze_counters.py --check`: exit 1. rows 1073; ACCEPTED-RESIDUAL 620, FIXED 257, N/A-EVIDENCED 195, UNDISPOSED 1; partial assessed 1073, partial 1, unassessed 0; `freeze_ready` false.
- The single PARTIAL and UNDISPOSED row is **EDER-D-0569** (`TRIAGE_PENDING`, lifecycle `TRIAGED`, closure task AFS-W6-11; closure condition: "Closes on the independent B6 re-execution of the suite at the freeze pin recorded by AFS-W6-11, incl. replay dispatch; verified at AFS-W7-10."). It is not disposed by this record. It is the open row that the AFS-W2-03 acceptance allows.
- D-0257, D-0405, D-0456, D-0458, D-0524, D-0528 and D-0532 are recorded as accepted residuals under [`OD-AF-56`](../operator_decisions/OD-AF-56-EDER-RESIDUALS-AND-DF-040-2026-12-24.md) (`../../enterprise_debt_register/OPERATOR_RULINGS_2026-12-24_AFS_W7_05_RESIDUALS.md`). Whether that acceptance is in effect is open (section 13).

Status sentences in `ARCH_FREEZE_DEFERRED_FINDINGS.md`, quoted:

- DF-052: "of the 34 rows, 27 are CLOSED and bound to a PASS receipt (...), 7 are reopened with a FAIL receipt (D-0257, D-0405, D-0456, D-0458, D-0524, D-0528, D-0532), 0 are pending review." The seven were recorded as accepted residuals afterwards (OD-AF-56; section 13).
- DF-139: "the AFS-W7-05-P67 independent re-check of that SHA gave PASS for both (`enterprise_debt_register/EDER_INDEPENDENT_AUDIT_RECEIPTS_AFS_W7_05_P67.md`). Both rows are now bound to that receipt and `closed_at_sha` is corrected to `cf15435d16`."
- DF-040: "the Operator accepted this finding as a residual on 2026-12-24 (OD-AF-56): a documented limitation that stays open, not repaired and not closed. Severity MEDIUM unchanged; no Campaign B PASS is claimed." DF-176 (b) holds whether this is in effect (section 13).

## 8. Recorded findings and open items

- DF-029: the EBH-7 test execution SHA was rebound at the candidate (PRs #2307 and #2308); the ladder row that carries it is `TEST_EXECUTION_SHA`.

Open items:

1. DF-140: DF-140 coverage at the candidate is in `../w7_records/AFS_W7_05_P66_DF140_COVERAGE_RECORD.md`: model matrix source freeze node (local Windows run, 1 passed), `roadmap_replay_x` (local, 217 passed), `evol_x` (local, 292 passed; the workflow profile `evol_x_p3_l3` was not run at the candidate), `dist_scale_x` (local, 184 passed, 8 skipped, 2 failed; the two reds are KR-12, class OUT), eleven governance files (identity not established; the whole of `tests/unit/governance` was run as a superset). Workflow runs at the candidate are those named as such in that record. The LKW Windows files mentioned by the DF-140 sources (last section of that record) were not run by P66. The run index at the candidate (`../w7_records/AFS_W7_05_9D91C812_RUN_INDEX.md`, section 9) records `tests/qualification/pdc_x/p6_repair/test_p6r_lkw_launcher_path.py`, 5 passed. Whether that covers the LKW Windows files of the DF-140 sources is not shown; that coverage stays owed.
2. KR-52 to KR-56: proof owed. The run index maps 33 local reds to KR-47 to KR-56 and did not re-run them.
3. AFS-W6-12: the register row (Operator-tier) is not part of this change.
4. EDER-D-0569: open (section 7).
5. The two conditions of section 13.

## 9. Evidence branches carried by this change

| Branch | Head |
|---|---|
| `afs-w7-03-p01-ecap-2c` | `c01d6197092f25e954232bc5c3dfd82eb5333942` |
| `afs-w7-04-p01-pt-vbn` | `31d84352fb1966717cd79119785f53f83ab2e496` |
| `afs-w7-05-p66-df140-coverage` | `ddb19b68eee42a7b7f9c3cee0563ab12ff4371b6` |
| `afs-w7-05-p71-nonrun-evidence` | `5eb703010a6962aecfd39922f7a37d9c232d8937` |
| `afs-w7-05-p70-run-index` | `2767e7304731afb86bbdded982fa1ef046fc3fde` |

Their files are carried unedited. Their verdicts are their authors' and not this record's.

## 10. Not claimed

No row promotion, no ENTRY, no CLOSED, no qualification status, no audit PASS of this record's own. KR-52 to KR-56 are not proven. Run 51549521490 (the L3-R8 race, DF-110) is not cited as green.

## 11. Identities

- Delegate: M3 pin delegate, a sub-agent commissioned by the campaign orchestrator under section 1.8a rule 3 (host session `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e`). It implemented none of the content of M3 and is neither its auditor nor its certifier.
- Implementer of #2306, #2307 and #2308: session `local_2e2df04f-45b2-4ee3-8bba-79fe950ca07e` (PR headers; the same host session, under which campaign sub-agents run). Reviewers: `cli_989d20ec-0099-4f6d-96f2-ca8b5456bcec`, `cli_acc7858a-e639-41f3-bbac-4fbb91b895d3`, `cli_b047110e-6aa2-41c2-9930-0b4c03a0b131`.
- B6 auditor: independent AI auditor session, run id AFS-W6-11-P65; its session identifier is not shown in the verdict record.

## 12. Pin

**M3 = `9d91c8120c83b6de36e1d7f164f78e351ee97002`: pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator. Prepared, not complete (section 13).**

- Delegate: see section 11.
- Conditions: the pin is void if a held path, or a path outside the EBH-7 identity allowlist, changes after M3. At `9d919ccf4e` no such change exists (section 2).
- The pin does not cover: ENTRY, CLOSED, any PASS of an audit or task, any certification, any qualification status.

## Invariant I-8 and the AFS-W6-11 known-red clause

Sources: the known-red register and the run index `../w7_records/AFS_W7_05_9D91C812_RUN_INDEX.md` only.

- The register has no FIX row open and no EXPECTED-RED-UNTIL row (log `05_known_red.log`).
- The run index records 130 red test cases in the local lanes (closing table of its addendum):

| Group | Cause key | Nodes | Evidence in the run index |
|---|---|---|---|
| maps to a known-red row | KR-47 to KR-56 | 33 | section 8 (not re-run or re-run red; not proofs) |
| lane set-up, green on a targeted re-run | CK-DEPS | 64 | `depfix_1`, `depfix_2` |
| lane set-up, green on a targeted re-run | CK-PATHLEN | 6 | `evolb4_diag3_short`, `evolb4_diag_w402_short` |
| lane set-up, green on a targeted re-run | CK-BASETEMP | 3 | `eder_2_diag_inside`, `proof_indent` |
| lane set-up, green on a targeted re-run | CK-TREE | 2 | `proof_state_x` |
| optional provider extras | CK-NOEXTRA | 20 | `p86_conformance`, `p86_d3f02` |
| red without a known-red row | CK-ECS-ANCHOR | 2 | `p86_s5_27` |
| total | | 130 | |

- The 20 CK-NOEXTRA nodes are recorded here as environment reds under the cause of KR-21 (PROVEN-ENV, "optional extras not synced"), with the proof runs `p86_conformance` (20 passed) and `p86_d3f02` (52 passed) with the extras `llm-mistral`, `llm-gemini`, `llm-vertex`, `llm-cohere-native`, which no workflow that runs these nodes installs. KR-21 enumerates no nodes; its `evidence_delta` names `pdc_x/d3` nodes red on missing provider extras. The run index itself marks these nodes "no register row". The register is not changed.
- The 2 `s5_27` nodes are red and unclassified. This is open condition 1.

## AFS-W7-01: docs residuals (AFS-W2-02) closed

Source: `../../AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md`, lines 20 to 32. Batches D01, D04, D05, D07, D08, D12, E00 and E01 are CLOSED; D03 is closed by decision (2026-12-13); D06 is CLOSED as documentation and its retention period is an open Operator decision that keeps no documentation hunk open; E03 documentation is CLOSED and three named non-documentation items stay open.

## 13. Open conditions

This record decides neither.

1. **Two red tests without a known-red row.** `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py::test_builder_check_is_green` and `::test_committed_output_equals_rebuild` are red at the M3 candidate (run `p86_s5_27`, exit 1). The anchor of the ECS-S5-27 closure builder expects line 23 of `applications/lab_application/serving/fastapi_router.py`; the text is at line 27 since three repair commits of 2026-12-22 that are part of G2. No known-red row lists them. Invariant I-8 needs every red classified. A change of a known-red row to OUT is reserved to the Operator (section 1.8a). The question was put to the Operator on 2026-12-24. No answer yet.
2. **Effect of OD-AF-56.** The record of the seven register exceptions accepted under OD-AF-56 says they take effect only on the Operator's merge of the pull request that adds it. PR #2311 was published by the merge guard under guard class elevated after an independent review, not merged by the Operator. DF-176 (b) holds this open point and says the M3 pin is not made before the Operator's answer. The question was put to the Operator on 2026-12-24. No answer yet. AFS-W6-11 requires "EDER ready (AFS-W2-03)".

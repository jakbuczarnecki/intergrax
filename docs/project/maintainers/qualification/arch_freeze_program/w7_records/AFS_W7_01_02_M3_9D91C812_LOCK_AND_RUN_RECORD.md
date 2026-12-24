# AFS-W7-01 / AFS-W7-02 lock and run record at M3 `9d91c8120c`

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Item: AFS-W7-01-R2. Date: 2026-12-24. This record states facts and issues no independent verdict. It states no PASS for AFS-W7-01 or AFS-W7-02. Publication of this record is not evidence.

## 1. Locked freeze SHA

- Basis: M3 = `9d91c8120c83b6de36e1d7f164f78e351ee97002`, pinned by the delegate under OD-AF-51 (section 1.8a rule 3), not ratified by the Operator. The pin is prepared and not complete: two conditions are open (pin record, section 13). Pin record: [`../w6_audits/AFS_W6_11_M3_PIN_RECORD_G6.md`](../w6_audits/AFS_W6_11_M3_PIN_RECORD_G6.md).
- Merge commit of #2306, tree `b1a2f70551ae470cf2bfe45be1bf1acf88d32832`.
- Superseded as history: M3 `026479a835588a281517cf302e390e6770b725bc` ([`AFS_W7_01_02_M3_026479A8_LOCK_AND_RUN_RECORD.md`](AFS_W7_01_02_M3_026479A8_LOCK_AND_RUN_RECORD.md)).

### 1.1 Ancestry and held paths

- G2 `ac333eac83a428f0db1f986fe63234cfb826320f`, FCS `913a48767b831106ba84594455a070e24cbcb7ce`, R `f91e0e77f16e701f24d9f50bfd02b0ed4fe8bfda` and P1 `ecae3ff92e969a63870ce9e362105e6d0fa900a4` are ancestors of M3 (`git merge-base --is-ancestor`, exit 0 each). M3 is an ancestor of `development` `712be459b636e6835265dfb7fbcab2c24b24e34b`.
- Held paths at M3 equal G2: `FREEZE_HOLD: 0 held path(s) changed since ac333eac..., 0 without a valid exception` (exit 0).
- RB-2: `IN_FORCE @ IIAC-2026-11-05.1 from ecae3ff9...`, `IN_FORCE_PRODUCT_CERTIFIED` (exit 0).

## 2. Section 1.8 checkpoint at M3

| Check | Run id | Result |
|---|---|---|
| `push` run of `Regression gate` (headSha M3) | [51549282721](https://github.com/jakbuczarnecki/intergrax/actions/runs/51549282721) | success; `governance-fast` success, `ci-smoke` success |
| `governance-fast` JUnit artifact | `governance-fast-9d91c8120c83b6de36e1d7f164f78e351ee97002-51549282721-1` | digest `sha256:63b5d360a9b8dfe94e08b61c76459d2d2bb01227c1e97896b2f382c98ab66d45` |
| `ci full @ 9d91...` (headSha M3, attempt 2) | [51553389970](https://github.com/jakbuczarnecki/intergrax/actions/runs/51553389970) | success |

Run [51549521490](https://github.com/jakbuczarnecki/intergrax/actions/runs/51549521490) (`ci full` at M3, attempt 1) failed on the L3-R8 node (DF-110) and is not cited as green. Attempt 1 of run 51553389970 failed (`runtime-qual-5e` at "Initialize containers", and `gate-tests`).

## 3. Certifying runs (`workflow_dispatch`)

| Run id | Name | headSha | Conclusion |
|---|---|---|---|
| [51549532238](https://github.com/jakbuczarnecki/intergrax/actions/runs/51549532238) | `ci pt_b01 @ 9d91...` | M3 | success |
| [51553403412](https://github.com/jakbuczarnecki/intergrax/actions/runs/51553403412) | `ci pt_b02 @ 9d91...` | M3 | success |
| [51553964131](https://github.com/jakbuczarnecki/intergrax/actions/runs/51553964131) | `ci pt_v03 @ 9d91...` | `280bb9eb19af1df634258d7ad1ae82231a984025`; the job checks out M3 and verifies HEAD, the trusted checker comes from `280bb9eb19` | success |
| [51549501975](https://github.com/jakbuczarnecki/intergrax/actions/runs/51549501975) | Enterprise audit nightly (ENT-AUDIT-X), FULL | M3 | success |
| [51549507150](https://github.com/jakbuczarnecki/intergrax/actions/runs/51549507150) | Enterprise audit nightly (ENT-AUDIT-X), FREEZE | M3 | success |

EBH-7 L3 replay: [51553970662](https://github.com/jakbuczarnecki/intergrax/actions/runs/51553970662), `ci ebh7_p3_l3`, headSha `280bb9eb19af1df634258d7ad1ae82231a984025`, TEST_EXECUTION_SHA = M3, success.

## 4. AFS-W7-01 and AFS-W7-02 inputs, one fact each

- Clean checkout: in replay run 51553970662 the step "Git status clean (fail closed)" succeeded at `280bb9eb19`; the `pt_v03` job checked out M3 and its HEAD verification step succeeded.
- FRZ-AUD-10 LIVE ruleset read: section D of [`AFS_W7_05_9D91C812_NONRUN_EVIDENCE.md`](AFS_W7_05_9D91C812_NONRUN_EVIDENCE.md), run on 2026-12-24, read only: rulesets 20844442 (Protect main), 26765454 (Protect release tags) and 26771061 (Protect development), each unchanged against the previous snapshot. That record states no verdict.
- EDER populated: 1073 rows; ACCEPTED-RESIDUAL 620, FIXED 257, N/A-EVIDENCED 195, UNDISPOSED 1; partial 1 of 1073 assessed (EDER-D-0569); `freeze_ready` false.
- L1 to L3, FULL and FREEZE: the runs of sections 2 and 3 (FULL: 51553389970 and audit run 51549501975; FREEZE: 51549507150; L3 replay: 51553970662). No repository document defines L1/L2/L3 as job sets; this record maps none.
- AFS-W7-01 requirement "docs residuals (AFS-W2-02) closed": source `../../AFS_W2_02_DOC_BATCH_CLOSURE_RECORD.md`, lines 20 to 32. The documentation batches are closed (D03 by decision of 2026-12-13); still listed as open are the D06 retention period (an Operator decision that keeps no documentation hunk open) and three named non-documentation items of E03. Whether those are residuals that AFS-W7-01 requires closed is not shown.

## 5. Local evidence (branch head `712be459b6`, Windows)

| Command | Exit | Output |
|---|---|---|
| `verify_held_path_freeze --repo-root . --head 9d91c812...` | 0 | 0 held paths changed |
| `verify_iiac_policy_activation --repo . --require-in-force` | 0 | IN_FORCE_PRODUCT_CERTIFIED |
| `scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | 0 | final manifests of G2 match the HEAD tree |
| `check_enterprise_debt_register.py` | 0 | OK |
| `ec_register_triage.py --check` | 0 | |
| `eder_freeze_counters.py --check` | 1 | one PARTIAL and UNDISPOSED row, EDER-D-0569 |
| `pytest tests/unit/qualification/test_eder_p30_operator_register.py -q` | 0 | 9 passed |
| `verify_ebh7_p03_immutable_evidence.py --mode identity` (M3 to this head), history | 1 | after PR #2311 one violation, the EDER pin test file; repaired by PR #2313 (DF-176) |
| `verify_ebh7_p03_immutable_evidence.py --mode identity` (M3 to `9d919ccf4e`) | 0 | `executable_tree_identity=PASS` (log `25_identity.log`) |
| `executable_identity_violations(M3, 9d919ccf4e)` | 0 | empty (log `24_identity_fn.log`) |
| at `9d919ccf4e`: ladder check, manifest drift check, EDER register check, EDER triage check | 0 | logs `26` to `29`; ladder `"violations": []` |
| at `9d919ccf4e`: `eder_freeze_counters.py --check` | 1 | EDER-D-0569 the only open row (logs `30`, `32`) |
| at `9d919ccf4e`: `pytest` on the EDER pin test file | 0 | 9 passed (log `31_pytest.log`) |
| at `9d919ccf4e`: `verify_held_path_freeze --head` | 0 | 0 held paths changed (log `33_freeze.log`) |
| `arch_freeze_ladder_check --head HEAD --require G2,R,FCS,M3` (at commit `c3fa2f732c`, which carries the ladder rows) | 0 | `"violations": []` |

## 6. Not established here

- No PASS of AFS-W7-01 or AFS-W7-02 and no B6 acceptance.
- KR-52 to KR-56: proof owed.
- DF-140: coverage still owed (pin record section 8).
- The two `s5_27` red nodes: unclassified (pin record section 13).
- The effect of OD-AF-56: open (pin record section 13).
- EDER-D-0569: open.
- The run index (`AFS_W7_05_9D91C812_RUN_INDEX.md`) is carried by this change; it sets no row status.

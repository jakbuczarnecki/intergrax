# AFS-W7-10: carry review of FRZ-DEBT-01..06 at M3, with DEBT-04 run evidence (AFS-W7-10-P441)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-10).

This record transcribes an advisory review and adds run evidence. **It rules on nothing, promotes no FRZ row, changes no
register row, writes no Operator decision and claims no PASS for any row.** The register and the acceptance matrix are unchanged.

## Pins

| Name | Value |
|---|---|
| M3 | `af686cd497310f2133eae49caac86428a2a77546` |
| HEAD of the runs and counts below | `c9eeb21e3a89ee5b5686108c35c5b21e4d9f88f9` |
| Identity check | `git diff --stat af686cd497310f2133eae49caac86428a2a77546 HEAD -- . ':(exclude)docs'` printed nothing |

## The independent carry review (transcription)

Date 2026-12-30. Reviewer: an AI reviewer sub-session, item AFS-W7-10-P440. Advisory; it only read files. The text of this
section is a transcription of the reviewer's account as handed to the recorder. Paths and line numbers are the reviewer's;
what the recorder found on checking them is in the next section.

**Verdict at review time: the acceptance of AFS-W7-10 is NOT met.**

### Rows

| Row | Reviewer's result |
|---|---|
| FRZ-DEBT-01 | CLOSED (carry record line 317) |
| FRZ-DEBT-02 | X-1 EXCLUDED (OD-AF-109 point 8.1) |
| FRZ-DEBT-03 | CLOSED (carry record line 319) |
| FRZ-DEBT-04 | REFUSED pending a result for `test_rw_supply_host_strict_security_composition.py`; then CLOSED-WITH-DECLARED-RESIDUAL under OD-AF-109 point 8.3 (PDC-D6-R024) |
| FRZ-DEBT-05 | CLOSED-WITH-DECLARED-RESIDUAL (OD-AF-107 with OD-AF-109 point 4) |
| FRZ-DEBT-06 | CLOSED (carry record line 322) |

### Findings

| Severity | Finding |
|---|---|
| MEDIUM | A test file of FRZ-DEBT-04 has no result at M3. |
| MEDIUM | OD-AF-82 points 8 and 9 (EDER-D-0170 and D-0172 "recorded FIXED") are not applied in `register.jsonl` lines 409 and 411; the decision is bound to T4 only and OD-AF-109 point 8 does not renew them. |
| MEDIUM | All six FRZ-DEBT rows are still `OPEN` in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` lines 195-200 (promotion is reserved, OD-AF-15). |
| LOW | EDER-D-0569 has no recorded reviewer distinct from the closer (register line 808). |
| LOW | The EDER-D-0571 commit count is not evidenced at M3. |
| LOW | EDER-D-0296 `exception_scope_ref` carries another subject's text (register line 535); resolved in substance by OD-AF-47 ruling 6. |

### Question the reviewer proposes for the Operator (AFS-W8-05)

> At M3 af686cd4, do OD-AF-82 points 8 and 9 hold: EDER-D-0170 and D-0172 recorded closed on the AFS-W6-11-P402
> non-implementer confirmation; EDER-D-0173 closing with the admission line?

The question is recorded here only; it is not answered and no register row is changed.

### Carry table

| Item | Carried by |
|---|---|
| EDER-D-0010, D-0218 | PT-VBN equivalence |
| EDER-D-0567 | run 52577791260 |
| EDER-D-0568 | F10 matrix at M3 |
| EDER-D-0070 | 7/7 in the final run digest |
| EDER-D-0569 | CLOSED_VERIFIED at M3 |
| Exception confirmations | not repeated per exception at M3; the repair tests of EX-L-03 and EX-D4-04 are green in the digest |

### Not verified by the reviewer

Any test, git or counter execution; the digest against the raw JUnit; several register rows; the full texts of OD-AF-48,
OD-AF-82 and OD-AF-107; the PDC exception register rows; the 19 "need evidence" rows.

## Citations checked by the recorder

| Citation | Found |
|---|---|
| [Carry record](AFS_W7_05_M3_G9_ROW_CARRY_RECORD.md) lines 317, 319, 322 | As cited: DEBT-01, 03 and 06 are `PASS` / `STANDS`. "CLOSED" is the reviewer's word. |
| [OD-AF-109](../operator_decisions/OD-AF-109-M3-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-30.md) points 4, 8.1, 8.3 | Present. Point 8 does not list OD-AF-82 points 8 or 9. |
| `register.jsonl` lines 409, 411 | EDER-D-0170 and D-0172, both `EXCEPTION_ACCEPTED`. Each `independent_audit_ref` names the AFS-W6-11-P402 non-implementer confirmation at M3 and says "disposition unchanged". D-0173 is line 412, `EXCEPTION_ACCEPTED`. |
| `register.jsonl` line 535 | EDER-D-0296. The title is about HTTP duplicate-POST and exactly-once; `exception_scope_ref` speaks of IMPL-01, R7-Q and history-continuity gates. OD-AF-47 line 100 rules the row under ruling 6. |
| `register.jsonl` line 808 | EDER-D-0569, `CLOSED_VERIFIED` at M3. `reviewed_by` names the future review of the pull request and says it was not performed when the row was written. |
| `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` lines 195-200 | All six rows `OPEN`. |
| OD-AF-15 | `OPEN` in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`. |
| EDER-D-0010, D-0218 | [PT-VBN equivalence record](AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md): 7/7 PASS stands at M3. The register rows remain closed at 026479a8. |
| Run 52577791260 | Cited at carry record line 35 and in `EBH_7_B6_G9_VERDICT_RECORD.md` line 37. |
| F10 matrix | `EBH_7_B6_F10_ECAP_NORMATIVE_MATRIX.md`: `TEST_EXECUTION_SHA` = M3, "NORMATIVELY QUALIFIED". |
| D-0070 | [Final run digest](AFS_W7_05_FINAL_CERT_RUN_52758776104_digest.json): the P2-C HTTP admission file 7 passed. |
| Repair tests of EX-L-03 and EX-D4-04 | **Only partly as stated.** Of the files `PDC_EXCEPTION_REGISTER.md` cites in those two rows, six are in the digest with no failure and no skip; `test_afs_w3_23_p9_queue_crash_recovery.py` (EX-L-03) is not in the digest. `test_afs_w7_10_idempotency_claim.py` is in it (3 passed). Of the other test files added by the repair commits, `test_q3_conditional_claims.py` (`1ebfa861df`) and the `test_afs_w7_10_*` sandbox, shadow and lab tenant files (`88d3b89810`, `012401bcf7`, `163e2082c8`) that the recorder looked up are not in the digest. This says nothing about other runs. |

## Evidence added after the review (awaiting independent confirmation)

### FRZ-DEBT-04 runs (T)

Windows 11, local, Python 3.12.11, `uv sync --extra dev-ci --extra dev-ci-rag`, one `uv run --no-sync pytest <file>` per
invocation, sequential, no xdist. Free physical memory was measured before every invocation. No fix and no rerun.

| File | Free RAM before (KiB, UTC) | Result | Duration (s) |
|---|---|---|---|
| `tests/unit/applications/test_rw_supply_host_strict_security_composition.py` | 4862700, 19:08:05 | 10 collected: 10 passed, 0 failed, 0 skipped | 100.849 |
| `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py` | 21978580, 19:22:10 | 65 collected: 59 passed, 0 failed, **6 skipped** (all "optional extra llm-anthropic", line 229) | 253.848 |
| `tests/unit/runtime/nexus/tools/test_tool_life_x_batch_a_deadline_hierarchy.py` | 16952324, 19:30:13 | 9 collected: 9 passed, 0 failed, 0 skipped | 44.506 |

The 6 skipped cases are not evidence. One earlier shell launch for the second file failed on a missing log directory before
pytest started; it is not a test run. No `igx_goal test-claim` or `test-record` entry was made (no goal id was handed to the
recorder).

JUnit files (HEAD above; the digests are of the committed bytes; the host name and the local worktree path are replaced by
`REDACTED` and `<REDACTED-LOCAL-PATH>`, nothing else changed):

| File under [`AFS_W7_10_M3_evidence/`](AFS_W7_10_M3_evidence/) | sha256 |
|---|---|
| `debt04_host_strict_security_composition.xml` | `a56cf96093cac624bdfeb49b4987f127b8b4c435b32b328116c1125b191aa07f` |
| `debt04_runtime_timeout_enforced.xml` | `a4e4f15c5c9e7563c510ef24ea7c573d235204868aba296cc15ae5a50baf70d4` |
| `debt04_tool_life_deadline_hierarchy.xml` | `1d51f55fbbcb9eed63d57a78cca9875cac00e8f78d8ccc36558451be4351b1e3` |

### The "pdc_x 1, tests/unit 4" set: not established

Carry record line 320 gives only the counts. `rows_m3_ef79ae44/WP_I_ROW_VERDICTS.md` line 12 names local runs, among them
five `tests/unit` files (the three above, `test_rw_supply_strict_validator_refuses_weak.py` and
`test_fc2_sandbox_composition_fail_closed.py`) and one `pdc_x` file (`test_xd_05_host_background.py`). Line 25 of that file
cites the run of 15 passed for the two `test_rw_supply_*strict*` files. Neither line states which files form the counted set,
and no record read for this item does. The three files run here are therefore not claimed to be that set.
For information: the final run digest holds `test_rw_supply_strict_validator_refuses_weak.py` (5 passed) and none of the three
files run here.

### EDER-D-0571 commit count at M3 (R)

Method of [the EDER closure record](AFS_W7_10_EDER_CLOSURE_AT_M3.md) line 74:
`git rev-list --count <P>..<target> -- intergrax agents applications`, merge commits included,
P = `dc18e36d971c93c8f631fbc86f73149d1b81b4d7`. P is an ancestor of M3.

| Range | Count |
|---|---|
| `P..af686cd4` | **1064** |
| `P..af686cd4` with `--no-merges` | 891 |
| `P..026479a8` (control: reproduces the recorded 914) | 914 |
| `026479a8..af686cd4` | 150 |
| `af686cd4..c9eeb21e3a` | 0 |

The count says how many commits the pin absorbs. It does not say they were independently accepted.

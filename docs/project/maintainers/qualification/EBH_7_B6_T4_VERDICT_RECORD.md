# B6 verdict record: PASS at T4 (AFS-W7-05-P272, AFS-W6-11)

Transcribed by AFS-W7-05-P310. Part 1 is the independent auditor's text verbatim (the auditor session was read-only). Part 2 is not the auditor's text: it records who checked the merge condition of its section 5.

## Part 1. Auditor's text (verbatim)

# B6 addendum at T4 `277d417a70050850833c078bab1818be92d36145` (records at `c6e9db83f213fb442e64bb64f9f3506030b0dbb0`)

Saved by the orchestrator from the auditor's reply (the auditor session is read-only). Text is the auditor's.

**Auditor:** independent AI auditor (AFS-W7-05-P272), read-only.
**Date:** 2026-12-26.
**Base:** the T3 verdict and my first T4 addendum (PENDING).

**Short names**
- **T3:** `ef79ae447d20f71099aea0a045c25c93f777cbe8`
- **G2:** `75879377930b61c29c420ae3ab7aad2db47abc4e`
- **H:** the head of PR 2353, `c6e9db83f213fb442e64bb64f9f3506030b0dbb0`
- **Replay head:** `2dc968f62ba2708636a8a9f410887c887e8ec07b`

## 1. Verdict

**B6 at T4: PASS, conditional only on the merge.** The condition is in section 5. No pending point is ruled FAIL. The verdict takes effect when the condition is shown to hold on `development`.

## 2. Rulings on the pending points

| # | Point | Ruling |
| --- | --- | --- |
| 1 | L3 replay at T4 | PASS |
| 2 | Executable identity | PASS |
| 3 | F09 at T4 | PASS |
| 4 | F10 at T4 | PASS |
| 5 | EBH-7 records at T4 | PASS at H, not yet on `development` |
| 6 | Red-set record form (OD-AF-81) | PASS, for the runs it names |
| 7 | ECS-S3-09 run reference | PASS, with a limit on the log |
| 8 | OD-AF-79 and OD-AF-80 on record | PASS as records at H |

### 2.1 L3 replay: PASS
- **Run:** 51984358924, `workflow_dispatch`, attempt 1, success. `TEST_EXECUTION_SHA` and `EVIDENCE_PUBLICATION_SHA` are both T4, and the checkout is the replay head.
- **Artifact:** I streamed artifact 17926202553 into memory. Its SHA-256 is `4ece02d3f0ab51ee5c8f166ea787b3e07cf644aed2c0eb93f3ad5580f8b9941e`, equal to GitHub's digest.
- **JUnit, parsed by me:** 769 cases, all distinct. 760 passed, 9 skipped, 0 failed, 0 errors.
- **Skips:** all 9 names are in the skip disposition register at H.
- **Exit files:** pytest, JUnit summary, F10 attestation and skip disposition are all 0.

### 2.2 Executable identity: PASS
- I ran the verifier's own allowlist function in memory, using its source at T4 and at H.
- T4 to replay head: 10 paths, 0 violations. T4 to H: 25 paths, 0 violations.
- G2 to H on `intergrax`, `agents`, `applications`, `scripts`, `.github`, `pyproject.toml` and `uv.lock`: 0 changed files.

### 2.3 F09: PASS
- These passed in the replay JUnit: `test_ebh7_f09_registry_integrity_passes`, `test_ebh7_gate_findings_resolution_complete` and `test_ebh7_w1_mechanism_registry_closed_world_count`.
- The three closure-audit nodes that were red in the sweep also passed.

### 2.4 F10: PASS
- `test_b6_f10_normative_certification_computed`, `test_b6_f10_matrix_markdown_matches_generated` and `test_f10_c4_no_path_of_pinned_range_is_unknown` passed in the replay. The attestation reports 71 nodes and 0 problems.
- My own C4 computation at T4 gave 12,187 paths and 0 UNKNOWN. The matrix at H states 12,187.
- The two class counts that changed also match mine: documentation-only 6470 and qualification-infrastructure 3517.

### 2.5 EBH-7 records: PASS at H
- I recomputed all 14 artifact digests at H: 14 match.
- `MANIFEST.json`, the L3 replay record, the F10 and closure matrices, the consistency matrix and the EBH-7 ladder name T4.
- The F10 and closure matrices did not change after the replay head. The manifest changes after it are the replay result and notes. Its status went from PENDING to PASS, and the recorded values match the artifact.
- The records I read say B6 PENDING at T4 and leave the FCS and M3 rows on T3. I found no premature PASS or pin claim.

### 2.6 Red-set record form: PASS for the runs it names
- I extracted the failed nodes from the log of sweep run 51969581397 and compared them with the 42 enumerated nodes.
  - All 42 are in the log, all distinct: A 4, B 16, C 12, D 10.
  - The log holds 10 more names. They come from the inner pytest process of the `dist_scale_x` P4 batch node, and the addendum lists them as such.
- **A, OUT:** OD-AF-79 names the three impact-map nodes. OD-AF-83 names the ext4 probe node. The source confirms that this node must fail on Linux: the test has no guard, and the probe returns `applicable=False` only off Linux.
- **B, ENV:** the log with the four provider extras shows 285 passed, 0 failed, 0 skipped. The log without them shows 19 failed, 255 passed, 11 skipped, and the visible causes are missing provider modules. "16" and "19" are both right: CI had `anthropic` installed, so three nodes passed there.
- **C, repaired:** the ten `ebh_7` nodes passed in the replay JUnit. The d7 node and `compat_x` passed in run 51979871987. For ECS-S3-09 see 2.7.
- **D, OUT:** KR-12 and KR-48 to KR-51 all have `red_class` OUT.
  - Eight nodes are listed by id in the register.
  - The two `dist_scale_x` nodes are not, because KR-12 enumerates no nodes. They are covered by its scope.
- **Register:** no class changed (38 FIXED, 13 PROVEN-ENV, 6 OUT). KR-31 still says FIXED, which is not true. OD-AF-81 accepts this until CLOSED, and **KR-31 must not be cited as green evidence**.

### 2.7 ECS-S3-09: PASS, with a limit
- The test reads three committed documents and the list of tracked files. I evaluated its 8 test functions in memory on committed content, without pytest.
  - **T3:** 1 fails, on the missing `intergrax/runtime/sandbox/network_egress.py`.
  - **T4 and H:** all 8 hold.
- **Stored logs:** 60 passed for the directory, and 477 passed for the file together with `tests/unit/docs`.
- **Limit:** the 60-passed log names no commit. The 477-passed log names `dffe8a77a3` plus uncommitted record edits. No CI run covers this node, so my ruling rests on my own evaluation, with the logs as support.

### 2.8 OD-AF-79 and OD-AF-80: PASS as records
- Both records and their register rows exist at H, with the question and answer quoted.
- OD-AF-80 recognises the AI auditor for this addendum at T4 only. It does not decide the verdict or the pin.
- I cannot confirm the Operator's chat answers themselves, only how they are recorded.

## 3. Corrections

1. **T3 verdict, point 6.** I checked register rows only. The 17 `compat_x` nodes were red at T3 without an open row, and ECS-S3-09 fails on T3 content (2.7). The three impact-map nodes were very likely red too. Point 6 must not be cited as proof that T3 had no unregistered reds.
2. **Sweep commit.** My working notes gave the head of run 51969581397 as `d3fd1274c9`. The correct head is `7c5f48951a`. If my first T4 addendum carries the wrong SHA, read it as corrected here.
3. **File count.** The request said 26 changed files. T4 to H has 25.

## 4. What I did not verify

- I ran no pytest. The Windows logs were made by the implementer.
- The three other `pdc_x_d3` and ext4 logs also name no commit. The claim that their tree differs from T4 only in allowlisted records is the implementer's.
- "Unclassified: 0" covers the runs named in the addendum. I did not establish the red set of the whole repository at T4.
- The sweep ran at `7c5f48951a`, not at T4. Outside documentation, the two differ in one workflow file, three `compat_x` files and the d7 test file.
- `tests/unit/docs` has no CI run on the exact content of T4 or H. Local passes are claimed.
- I did not verify the "46 product modules" figure in OD-AF-79 and DF-234.
- I did not audit the section 1.8 checkpoint at T4 or the substance of the 14 points of OD-AF-82.
- I did not assess the independent review of PR 2353. I saw only its PASS line in the PR text.

## 5. The condition

`development` has already moved to `a90f021db54d9888f4abb7862256aad81974940f` (PR 2352), so the whole merged tree **cannot** equal H's tree. The condition is therefore per file:

1. The 25 files changed between T4 and H have the same blobs in the merged commit as at H.
2. Every other path changed between T4 and the merged commit is on the identity allowlist.

**State now:** PR 2353 is open, and its non-skipped checks are green. In GitHub's test merge `b20ebc74b5` all 25 blobs equal H. The only other changes are the five files of PR 2352, all under `docs/project/maintainers/qualification/`. Both parts hold today and must be checked again on the real merge commit.

## 6. Left to the Operator or the delegate (not decided here)

- The Operator's own merge of PR 2353.
- Moving the FCS and M3 pin from T3 to T4, after the section 1.8 checkpoint. This is the delegate's act.
- **OD-AF-82 timing:** the record puts the 14-point question at 19:36:19 and the answer at 19:36:28, nine seconds apart. The Operator may want to confirm that "A for all" was meant for all 14 points. Point 1 (test files are not part of the "product tree") bears on M3. My identity ruling does not rely on it.

## 7. Final line

> **B6 @ T4 `277d417a70050850833c078bab1818be92d36145`: PASS** (AI auditor, independence recorded in OD-AF-80; replay run 51984358924, 760 passed, 9 skipped, 0 failed; records at `c6e9db83f213fb442e64bb64f9f3506030b0dbb0`), **conditional only on the merged commit holding the same blobs as that head for its 25 changed files, with every other path changed since T4 on the identity allowlist.** This is not an M3 pin, ENTRY, admission or CLOSED.

DONE

## Part 2. Merge condition check (not the auditor's text)

Checked on the merge commit of PR 2353, `0a0aa8b09d8c4965ca68ea81f14b020a56b4ea0c` (merged by the Operator), by the campaign orchestrator and independently by the FCS delegate (AFS-W7-05-P309): 25 of 25 blobs equal to those at `c6e9db83f213fb442e64bb64f9f3506030b0dbb0`; 0 paths changed since T4 outside `docs/project/maintainers/qualification/`; `executable_identity_violations(277d417a70050850833c078bab1818be92d36145, 0a0aa8b09d8c4965ca68ea81f14b020a56b4ea0c)` = `()`. The condition of the verdict therefore holds. No ENTRY, admission or CLOSED is declared.

# ECS-S5-24 (WB10) - independent verdict (AUD)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-15 .. ECS-S5-26, row ECS-S5-24; contracts C-RUN, C-AUD, C-DSP; section 1.8).

## Object and binding

- Object: PR 1656, branch `ecs-s5-24-wb10`, head `103f0e74e64630ec3f50cef7084a7cd5a3755b90` (checked after `git fetch`; local branch `verify-s5-24`).
- Run revision this verdict is bound to: `4ea7721803ba47c927522569c79e38ebfbc223de` (run 3). `git diff 4ea772180 HEAD -- intergrax agents applications tests scripts` is empty: the head differs from the run revision only in documents.
- Results from run 1 (`d979f9c4c`) and run 2 (`0d71b7212`) are relied on only as follows. Run 1 is the historical red (3 failed), not relied on as a pass. Run 2 DUP-X (44 passed) is relied on: since `0d71b7212` only seven test files changed (dist_scale_x x3, campaign_b x2, P6 classifier, NT-07), none under `dup_x`, `ebh_5`, `ebh_6` or the P4 composition registry, which `dup_x` imports; no product file changed. Not stale, and the sample rerun below confirms it at the head. Run 2 Pass 1 (97 passed) predates #1659; run 3 repeats it, so run 3 is the relied-on result.

## Independence and its limits

I did not produce the PR, its runs or its records and wrote only this file. Limits: same model family and same repository tooling as the producer; I read the producer's records before my own derivation of the oracle; the sample reruns share the producer's machine class and Python environment; Pass 1 sessions (97 passed) were not re-run by me, only their logs, digests and junit were checked. `igx_goal test-claim` answered `run`.

## Clauses

| # | Clause | Verdict | Basis |
|---|---|---|---|
| 1 | Eight stage records exist and are consistent | PASS with note | DES `PREREGISTRATION*.md`, EXE and EVD `EVIDENCE.md` + `evidence/`, DIS `DISPOSITION_RECORD.md`, COR/DRV/CLS `COR_DRV_CLS_RECORD.md`, AUD this file. Counts agree between EVIDENCE, DIS and junit. Note N1 (CLS is "not closed" by design; DIS "Stage state" still says AUD PENDING until this file is merged). |
| 2 | Preregistrations match hash and precede runs | PASS | `sha256sum`: PREREGISTRATION.md `8bea242f...`, AMENDMENT_01 `9b19061d...`, AMENDMENT_02 `649fa94e...`, `probes.py` `acf37ad5...`, `_s5_probe_lib.py` `b4f844b1...`: all equal the recorded values. Commit order: prereg `f9650138d` 10:49:12, run 1 junit 10:55:57; amendment 01 `0d71b7212` 11:09:11, run 2 DUP-X junit 11:09:38; amendment 02 `4ea772180` 11:21:38, run 3 junit 11:23:40. No criterion changed after a result: the amendments only add probes; Amendment 02 re-runs the same oracles on the merged classifier and keeps the run 1/2 results. Limit: junit start timestamps, not push times, are the evidence for amendment 01 (27 s margin). |
| 3 | Each finding: exactly one 1.8 disposition or exact blocker | **FAIL for A2-030**; PASS with notes for A2-019 and A5-012 | see finding table |
| 4 | Negative test for each corrected defect | PASS | see below |
| 5 | Run evidence digests, counts, tree identity, sample rerun | PASS | see below |

### Clause 3, per finding

| Finding | Verdict | Judgement |
|---|---|---|
| EQOA-A2-019 | PASS | Finding asks whether the P6 gates still pass after the surface changed. Run 3: q02, q08, q11 pass (22 passed, 0 skipped); Pass 1 97 passed; bundle 3 passed. The red path was found in run 1 and delivered by #1659 (completed requalification at the run revision plus delivered fix). Honest: "pass at FCS" is left to ECS-S6-01. Note N2: the 159/50 counts were not read out. |
| EQOA-A5-012 | PASS | The finding is "gates not executed, result unknown". STATE-X 19/19, P4 R5 14/14, P5 15/15 and P6 green are retained (`cmd1.log`, run 3). `REFUTED_AT_REV` is not a word of section 1.8; it maps to "completed requalification" and the record should say so (N3, low). |
| EQOA-A2-030 | **FAIL** | The finding names three subjects. (a) DUP-X: re-run, 44 passed at `0d71b7212`, reproduced by me at the head: a completed requalification of that subject, honest. (b) The historical artefacts (zip, 44/480/32 logs): labelled `CONFIRMED_EVIDENCE_GAP`. That is not a section 1.8 disposition, and not an exact blocker (no owner, no unblock route); it is a finding confirmed and left open. (c) EBH-7: `EXACT_BLOCKER`, acceptable form (missing input: a directory-wide run, which is a broad run in Operator mode, or a completed CI full run collecting `tests/qualification/ebh_7`; owner Operator / ARCH-FREEZE; route named; `ebh7_p3_l3` exists in `unit-tests.yml`, dispatch is outside an agent). Weakness: the revision is not stated. (d) ROADMAP-REPLAY-X: "owned by ECS-S5-36, no result claimed". The specification row ECS-S5-36 is "ROADMAP-REPLAY-X counter (A5-007)", one finding, EQOA-A5-007; A2-030 is not in its scope (spec lines 889, 1306, 1351) and the ECS-S5-36 records (PR 1660) mention no A2-030. So this subject has no owner that takes it, and the "owned by" statement is not a blocker (it names no missing input or revision) nor a disposition. ECS-S5-36 did run the six `roadmap_replay_x` files at `7b85af7ae`: 82 passed (its `RUN_RECORD.md`); that run could serve as the evidence here but is not cited or mapped to A2-030. The acceptance clause "every routed finding has a disposition or an exact blocker" is not met for A2-030 as a whole, and the split is allowed only where each part ends in a 1.8 disposition or an exact blocker; (b) and (d) do not. Nothing is presented as a pass that is only a blocker: the records are candid (CLS "not closed", register EDER-F-0059 stays `VERIFICATION_PENDING`). |

### Clause 4

`test_txp6_lkw_source_scope_guard_is_classified_file_by_file` (the only change in `test_trace_x_p6_restart_resume_directory_prefix.py`, 11 lines). Without the correction the guard path has no override in the classifier, so `classify_restart_resume_path` returns `G_UNCLEAR` and the second assertion fails (and the snapshot membership assertion fails where the snapshot lacks the path). The producer's COR record shows it red before the fix at the original revision (1 failed, 2 passed). I did not re-run it without the entry (outside the allowed test scope). What it adds over #1659: a grep shows `source_scope_authority` appears only in the classifier and this test; #1659's NT-07 test and gates check the absence of `G_UNCLEAR` generically, but nothing else pins the exact class `A_CANONICAL_RESUME` for this guard (a wrong class B/C/D would pass the generic gates) or that a sibling file under the same directory stays `G_UNCLEAR` (no creeping prefix). The correction itself is #1659's, not this PR's. PASS.

### Clause 5

- All recorded digests (run 1 logs and junit, `static_results.json`, 7 files in run 2, 7 in run 3; manifest `5a6b8070...` identical in run 2 and 3) recomputed by `sha256sum`: all match. junit counts match the records: run 1 68 tests / 3 failures / 1 skipped; DRV 23 / 0 / 1; DUP-X 44; Pass 1 97 (both runs); bundle 3 / 0 skipped; P6 gates 22 / 0 / 0.
- Tree identity: `git diff 609ff979b HEAD` for tests/product shows #1655 files (merged development) and the 11-line negative test; `git diff 16533be31 HEAD` shows only that test. Run 3 results are therefore not stale at the head.
- Sample rerun at head `103f0e74e` (after `test-claim` answered `run`, 12.9 GB free, no xdist, via `igx_bounded`):

| Command | Exit | Result | Producer count |
|---|---|---|---|
| `uv run pytest` the 7 `tests/qualification/dup_x/test_dup_x_*.py` files (as amendment 01) `-q --tb=line -rs` | 0 | 44 passed, 0 skipped (198 s) | 44 |
| `uv run pytest` `test_trace_x_p6_closed_world_gates.py`, `test_trace_x_p6_restart_resume_directory_prefix.py`, `test_trace_x_p6_nt07_new_file_not_self_inventoried.py` `-q --tb=line -rs` | 0 | 22 passed, 0 skipped (48 s) | 22 |

Pass 1 and the bundle file were not re-run by me (outside the named sample).

## Findings

| ID | Severity | Finding | Smallest repair |
|---|---|---|---|
| F1 | HIGH (blocking, clause 3) | A2-030 historical-artefact part carries `CONFIRMED_EVIDENCE_GAP`, which is neither a 1.8 disposition nor an exact blocker. | Either state an exact blocker (missing input: the 2026-10 acceptance zip and logs; owner ARCH-FREEZE per the handoff; revision; unblock route = the EBH-7/ROADMAP-REPLAY-X reruns plus committed digest manifest), or record the DUP-X rerun plus the ECS-S5-36 and EBH-7 results as a "completed requalification" that supersedes the artefacts, with Operator acceptance of the limitation. |
| F2 | HIGH (blocking, clause 3) | ROADMAP-REPLAY-X for A2-030 is deferred to ECS-S5-36, whose scope is A5-007 only; no record maps A2-030 to it. | Cite ECS-S5-36 `RUN_RECORD.md` (82 passed at `7b85af7ae`, six files, digests in its `SHA256SUMS`) in `DISPOSITION_RECORD.md` as the requalification for this subject, stating its revision and that it is not at the run revision here; or write an exact blocker naming the missing input, owner and revision. Do not claim an owner that does not carry the finding. |
| F3 | MEDIUM | EBH-7 blocker does not state the revision it applies to. | Add the revision (e.g. head `103f0e74e` and the pin the Operator or CI run must use). |
| N1 | LOW | DIS stage table still says AUD PENDING. | Update after this verdict merges. |
| N2 | LOW | 159/50 counts not read out; `REFUTED_AT_REV` not a 1.8 term (N3). | Quote the counts from the passing gate, and add the 1.8 term in the table. |

## Overall

FAIL for ECS-S5-24 as a whole on clause 3 (A2-030): F1 and F2 block. Clauses 1, 2, 4, 5 and the findings A2-019 and A5-012 pass at run revision `4ea772180`. The repair is documentation-only (DIS record and the exact blocker text) and needs no new test run beyond citing ECS-S5-36's existing evidence.

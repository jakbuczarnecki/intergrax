# ECS-S5-36 - ROADMAP-REPLAY-X counter (A5-007): independent verdict (V-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
(task ECS-S5-36; contracts C-RUN, C-AUD, C-DSP; evidence V-RUN, V-AUD; section 1.8 for dispositions).

**Overall verdict: FAIL.** The counter half of the acceptance is met. The A5-007 disposition half is not met as the
record is written. Details and the smallest repair are below. This report changes no register, roadmap, gate or
producer file.

## Independence

The verifier is a separate AI agent session started by the same orchestrator that started the producer. It did not
produce PR 1660, its runs or its records, and it wrote only this file. The limit of that independence: it is the same
orchestrator, the same model family and the same repository tooling, so this is an independent re-derivation by a
separate session, not an audit by an unrelated party. Producer claims were rerun or re-derived; none is accepted on the
record's word.

## Object and revisions

| Field | Value |
|---|---|
| PR / branch | 1660, `ecs-s5-36-replay-counter-r2` |
| PR head audited | `2953ad2eafc7f8979b7fa1fc14a7287f4fa588b2` |
| Claimed run revision | `7b85af7aea8b54cb4e2b24cfb9b922cab2ccc607` (tree `b81a97edcd3c9a848c8b2f3030eeac9f2cbdb8ae`) |
| Ancestor of `origin/development` | yes (`merge-base --is-ancestor` exit 0); it is also the merge-base of the PR head and `origin/development` |
| PR head vs run revision | `git diff --name-only 7b85af7ae 2953ad2ea` lists only files under `enterprise_campaign/ECS-S5-36/`; the PR adds 2 commits, 10 files, no test, gate or product file |
| `origin/development` at audit | `609ff979b`; it is ahead of the run revision and carries one unscoped production path (see F2) |
| Platform | win32, CPython 3.12.11, `uv run pytest`, no xdist, about 14 GB free RAM |
| Date | 2026-12-12 |

The tested files and the product tree are therefore byte-identical between the run revision and the PR head.

## Runs by the verifier

| Run | Target | Exit | Result |
|---|---|---|---|
| V1 | the six `tests/qualification/roadmap_replay_x/test_*.py` files by explicit path, once, in a detached worktree at exactly `7b85af7ae` (clean, `HEAD` verified), via `igx_bounded.py run` | 0 | 82 passed, 0 failed, 0 errors, 0 skipped (JUnit `tests="82" failures="0" errors="0" skipped="0"`; bounded runner: `success (exit 0) in 95.7 s`) |
| V2 | `all_counters()` at the same worktree | 0 | six values, all 0 (names and denominators as in `evidence/counters.txt`) |
| V3 | probe, not committed: `compute_historical_evidence_invalidated()` and `historical_evidence_invalidation_violations()` at `origin/development` (`609ff979b`) | 0 | value 1; violation `unscoped_prod_delta:intergrax:intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` |
| V4 | `map_window_paths.py --check` | 0 | `OK: mapping reproduces` |

My own result at `7b85af7ae` is 82 passed and six counters 0. It agrees with the committed logs. The log, JUnit and
counters digests recomputed from the committed blobs equal `evidence/SHA256SUMS` and the digests in `RUN_RECORD.md`
(`80621c8b...`, `22bd3971...`, `0f633aa0...`). I did not run `igx_goal test-claim` / `test-record` for V1; the run is
therefore not in the goal's run record. JUnit and logs are session artifacts and are not committed.

## Are the counters genuinely computed

- The values come from `all_counters()` calling six `compute_*` functions that parse registers and run `git diff
  <base>..HEAD` over `intergrax`, `agents`, `applications`; they are not constants.
- V3 shows the production-delta counter is not trivially 0: on `origin/development` it reports 1 for a real
  unscoped path, and `git diff 4cc2afcb9 origin/development -- intergrax agents applications` lists exactly that one
  path. The producer's "expected red on later development" statement is thereby confirmed by a run of my own.
- Negative controls exist in the six files and pass: unauthorized additional path (`test_ec03_rejects_unauthorized...`,
  `test_ec04_rejects_unauthorized...`), stale head (`test_ec04_r11_lkw_rejects_stale_ec03_head...`), fixture negatives for
  ECAP counter mismatch, formal reopen, closure matrix blocker omission and closed blocker without task, window dropped,
  invented and out-of-window paths and base tamper, unknown pin fails closed.
- Caveat on triviality: `unresolved_replay_blockers` has denominator `register_rows=0`, so its 0 is "no rows", not
  "rows examined and resolved". The record's text says the counters are accounting gates; it does not say this
  denominator is empty (F4).

## Window mapping and sample

`PATH_REQUALIFICATION.json` has 962 rows: 11 COVERED, 951 OPEN, all class UNKNOWN; totals match `RUN_RECORD.md`.
Hand check of all 11 COVERED rows against git objects: each evidence record exists at `7b85af7ae`, names the path
verbatim, and the bound commit's blob of that path equals the blob at `7b85af7ae` (11/11, 13 evidence entries).
Hand check of 12 randomly chosen OPEN rows (seed 1): none is named in any of the 40 scanned records (12/12). I did
not check all 951 OPEN rows.

Observations on the mapping: 4 of the 13 bound commits are not ancestors of the run revision (rows
`strict_production_serving.py`, `test_governed_contractor_host_smoke.py`, `test_gr6_wire_production_decision_governance.py`,
`post_run_governance_binding.py`, `uaep_executor.py`); equal bytes make this harmless for the stated rule, but the rule
does not require lineage (F5). "COVERED" means named in an executed record plus equal bytes; it is not a replay, which
the producer states.

## Per-criterion result

| # | Criterion | Result | Basis |
|---|---|---|---|
| 1 | Run revision identified, real ancestor, product and tests equal to PR head | PASS | Revisions table |
| 2 | Counter recomputed by the gate on an identified revision with exit 0 | PASS | V1, V2; no counter, constant, gate or test changed (diff scope) |
| 3 | Counters not trivially 0 | PASS with caveat | V3, negative controls; F4 for one counter |
| 4 | Evidence digests and window mapping reproducible | PASS | digests recomputed, V4, 11/11 and 12/12 sample |
| 5 | Independent verdict | This document | FAIL overall, see criterion 6 |
| 6 | A5-007 dispositioned | **FAIL** | F1 |
| 7 | No change outside the evidence directory | PASS | diff against the merge-base lists only `ECS-S5-36/` |

## Findings

| ID | Severity | Finding |
|---|---|---|
| F1 | HIGH | Section 1.8 defines a disposition as one of: delivered fix, completed requalification, settling owner decision, justified no-action, Operator-accepted limitation; "An exact blocker is not a disposition". `A5_007_DISPOSITION_RECORD.md` is headed "Status: PROPOSED", gives the label "partially requalified at a pre-FCS revision; remainder bound to ECS-S5-30, ECS-S5-31, ECS-S6-01", which is not in the list, and its "Stays open" table (counters 0 at FCS, independent acceptance, roadmap text) is an exact-blocker form. It also asks the verifier to decide whether that label is valid. It is not: it is a partial result plus blockers, so C-DSP ("one disposition per item") and the acceptance "A5-007 dispositioned" are not met. A scoped "completed requalification at `7b85af7ae`" would be a different, narrower claim that the record explicitly declines to make; the register closure condition (counters 0 at FCS) is also not met by the run. Only the producer or the Operator can choose the disposition; I do not. |
| F2 | MEDIUM | The recomputed counter is valid only for `7b85af7ae`. On current development it is 1 (V3, `b7cc95a8b`, AFS-W2-09). The record says this; the disposition and any later citation must not quote "counters 0" without the revision. |
| F3 | MEDIUM | 0 counters mean "no new unscoped production delta since the re-pin base `4cc2afcb9`", not replay. 951 of 962 window paths have no evidence at all. The producer discloses this in `COUNTER_MEANING.md`; the A5-007 finding's text ("non-zero counter") cannot be treated as settled by it. |
| F4 | LOW | `unresolved_replay_blockers` is computed over 0 register rows; its 0 is vacuous. Not stated in the record. |
| F5 | LOW | The coverage rule has no lineage condition (5 of the bound commits are off the run revision's ancestry); 11 rows are COVERED while their class stays UNKNOWN, which reads inconsistently. |
| F6 | LOW | The branch is based on `7b85af7ae`, 5+ merged commits behind `development`; merging the evidence is harmless to code but the record's "Drift" section is dated to `68e4100e7` while development is now `609ff979b`. |

## What is not proven

- Any statement about a revision after `7b85af7ae`, except that the production-delta counter is 1 on `609ff979b`.
- That the 962 window paths were replayed or still qualify; 951 have no evidence, 11 are bookkeeping only.
- That all 951 OPEN rows are free of evidence (12 sampled).
- That the product behaves correctly; the counters are accounting and consistency gates.
- Counters 0 at the FCS or product-final revision, and the A5-007 register closure.
- The previous executor's run (logs lost); not used.
- My run is not recorded in the goal engine (`test-claim` / `test-record` not used).

## Smallest repair for a re-verdict

Replace the proposed label by one 1.8 disposition with its scope stated (for example "completed requalification at
`7b85af7ae`, scoped; FCS closure carried by ECS-S5-30/31 and ECS-S6-01") and a separate exact blocker record for the
rest, or obtain an Operator decision on a limitation; disclose the empty denominator (F4). The counter evidence needs
no rerun.

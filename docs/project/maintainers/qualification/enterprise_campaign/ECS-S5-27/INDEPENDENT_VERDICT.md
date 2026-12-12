# ECS-S5-27-V: independent verdict on the Campaign B closure (PR 1710)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27, section 1.8, Appendix A.5; contracts C-DSP, C-AUD).

## Subject

PR 1710, branch `ecs-s5-27-refresh`, head `1077cb6394410c67c10f665318c965a00293a444` (HEAD of the verifying worktree equals it). Checked files: `CAMPAIGN_B_CLOSURE.jsonl` (81 rows), `CAMPAIGN_B_CLOSURE_RECORD.md`, `CAMPAIGN_B_CLOSURE_SUMMARY.json`, `build_campaign_b_closure.py`, the W2 verdict files and `doable_work/` as cited, and `tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py`. Newer `origin/development` (`377135e9c`) was read for the staleness check only.

## Independence statement

The verifier is an agent session (Claude Code sub-agent, possibly the same model family as the producers). No human accepted anything. It produced none of the checked files and edited none; it wrote only this file. "Producer differs from verifier" is judged from the records only (git author is the same human account for every commit, so git cannot separate sessions). Each verdict file states its own independence; the verifier could not confirm any of those statements beyond the text.

## Verdict

(a) Is the PR a truthful mergeable record: **YES, with findings.** Every count, state and blocker field reproduces. No state is promoted and nothing is lost. Two statements are stale against current development (F1) and one closed-state is stronger than its evidence in places (F2, F4). None of these is a false claim of closure at the PR's own base `b0350ca2f`.

(b) Acceptance clauses, read literally:

| Clause | Result | Basis |
|---|---|---|
| 13/13 W2 items accounted once | MET | ECS-S5-02..14 once each (11 CLOSED, 2 EXACT_BLOCKER) |
| 12/12 WB accounted once | MET | WB01..WB12 once; all 12 are EXACT_BLOCKER (none closed) |
| 51/51 findings accounted once | MET | own derivation below |
| every disposition independently verified | MET (qualified: F2) | 19 of 19 have a verdict file that names the finding, is not FAIL or BLOCKED, and fits section 1.8 |
| every exact blocker names owner and unblocking input | MET (qualified: F1, F5) | no blocker lacks a field; two are stale, several owners are generic |
| dossier reproducible | MET | `--check` OK; 24 tests passed; tampering is detected |

"Campaign B closed" is met as accounting only: 0 of 12 areas and 32 of 51 findings remain exact blockers.

## 1. Accounting (own derivation)

- Appendix A.5 rows ECS-S5-15..26 parsed from the specification: WB01 5, WB02 6, WB03 4, WB04 3, WB05 5, WB06 3, WB07 4, WB09 2, WB10 3, WB11 10, WB12 6 = 51 ids, 51 distinct (WB08 has none). All 51 exist in `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl` (240 rows). The 51 ids equal the `finding` rows of the JSONL; the area of every row equals the A.5 route; each id appears once.
- JSONL kinds: finding 51, w2_item 13, work_area 12, carried_finding 4, candidate_outside_51 1. W2 ids ECS-S5-02..14 and areas WB01..WB12 complete, no duplicate.
- Summary counts reproduce: findings CLOSED 15, CLOSED_WITH_RESIDUAL_BLOCKERS 4, EXACT_BLOCKER 32; dispositions 6 + 7 + 6 = 19; none counted as an accepted limitation (0 D-2 records).
- A4-003 and A4-004 (ECS-S5-03, W2) are correctly outside the 51.

## 2. Verdicts behind dispositions and closed items

All 19 dispositioned findings: verdict file exists, names the finding (WB10 uses the short form `A2-019`, `A5-012`), result is not FAIL or BLOCKED, disposition type fits section 1.8 (refuted = justified no-action, rerun after correction = completed requalification, corrected = delivered fix; no settling owner decision or accepted limitation is used). Older FAIL verdicts are preserved in `history`.

Post-verdict change check (`git diff <rev>..HEAD` over cited paths):
- WB01, WB02, WB04, WB05, WB06: changed cited files are `evaluation_contracts.py`, `ollama_adapter.py`, `golden_dataset_admission.py`, `schema_guard.py`, `invoker.py`, the factory resolver and tenant/gate tests. The verdicts themselves named the first four as drifted and judged them unrelated; I found no reliance of a disposition on a changed line.
- WB07 (A2-049): the classifier `_trace_x_p6_restart_resume_classification.py` changed by 207 lines after `dda5f6975` (#1656, #1659). I re-ran `test_trace_x_p6_restart_resume_directory_prefix.py` and `test_trace_x_p6_adversarial_bundle.py` at HEAD: 6 passed. The disposition still holds.
- WB10: `INDEPENDENT_VERDICT_2.md` (PASS) already covers the merged correction; the later `9d3e06285` changed only trace_x skip tests.
- Closed W2 items: the cited test files of ECS-S5-08 (`test_audit_ideal_depth_gate.py`) and ECS-S5-10 (`test_rw_recovery_producer_identity.py`) changed after the verdict revision `6e0837090` (#1658, #1692); their rows list no `merged_since_dossier` (F3). No other closed item has a changed cited file.

## 3. Blockers

All 32 finding blockers, 2 W2, 12 area, 4 carried and the candidate row carry owner, required input, revision and unblock route (no missing field in the JSONL). Content holds against the cited sources except F1. Blockers that can be settled now are in the last table.

## 4. Refreshed rows against their earlier values

Compared the JSONL at `1077cb639^` with HEAD: same 81 keys; 21 rows differ; no `state`, `disposition` or `verdict` changed on any row. Differences are blocker text (owner, input and route made specific, old text kept in `blocker_superseded`), `merged_since_dossier` entries (#1692, #1704 each say "no state change"), and the ECS-S5-13 and ECS-S5-14 blockers rewritten after #1692 merged. Nothing weakened or lost; no state promoted. One direction to note: several owners moved from a named role to "Operator" (A4-027, A4-025, A4-042, A4-047, A7-013, A8-020); see section 5.

## 5. The 20 decision entries of section 3.2

Reserved under the specification (D-2 accepted limitation, D-3, security, secrets, production configuration, new vendor): OD-031 (product behaviour change with a Composer item; borderline, treated as reserved), D-3, D-2 (a), D-2 (b), C01 (security), A4-027 (tenant sites; accepted limitation is D-2), E4 (vendor and production configuration), E5 (security posture), CF-DSN-IN-ARGV (secret exposure, but see F1), A5-015 and EBH-7 (Operator-mode heavy run by core rule, not a design decision).

Ordinary engineering or owner work, not reserved by the specification (D-1..D-5 list none of them):
- A4-025, A4-042, A4-047: naming a package or CONFIG-X owner is governance routine; the extension of the scan to other tiers is engineering.
- A7-013: closing or rewording EDER-F-0192 and EDER-D-0111 is an ARCH-FREEZE record edit.
- A8-020: whether `tenant_id` is required on the receipt is a product design decision for the Token Optimization owner (security flavour, but not listed).
- WB08: per-module owner and fate for 24 modules is owner and architecture work.
- A2-023: designating the reviewer of an audit is orchestration work; an independent agent session can be designated.
- A7-030: the Operator go for AR-54 and PT-Q08 is Operator mode; the fresh auditor, SSOT-D3 and plan text are owner work.
- The last row (A7-009, A2-051, A4-034, A4-039) is correctly "Operator or owner route".

## 6. Reproducibility

- `uv run python .../build_campaign_b_closure.py --check`: `OK: committed files equal the rebuild`.
- `test_ecs_s5_27_campaign_b_closure.py`: 24 passed (run without the `-p no:cacheprovider` flag, which in this repository makes pytest report "no tests ran").
- Tampering: changed `state` CLOSED to EXACT_BLOCKER on row 3 of `CAMPAIGN_B_CLOSURE.jsonl`; `--check` printed `DIFFERENT: CAMPAIGN_B_CLOSURE.jsonl`. File restored with `git restore`; the tree was clean afterwards.

## Findings

| ID | Severity | Finding | Smallest repair |
|---|---|---|---|
| F1 | MEDIUM | Stale against `origin/development`. #1709 (`4a143eb83`) moved the worker DSN to the environment (`p3_multiprocess_worker.py` now uses `require_worker_dsn`), and #1708 (`6ea648946`) propagated the production posture. The record still says CF-DSN-IN-ARGV has "no owner item", CF-NEXUSLOOP-POSTURE "in progress, no record exists" and A4-015 waits on the posture repair. True at `b0350ca2f`, false now. No state is wrongly promoted; the record under-reports. | Refresh after the merge of #1708 and #1709; run the posture and DSN checks with a verdict. |
| F2 | MEDIUM | A4-042 (and in part A2-049, A6-007) record work added at COR after the verdict: override test, doc correction, negative tests. The record admits this for A4-042 (section 6) but the row is still in "closed with verdict". The closed claim covers only what the verdict covered (neutral defaults). | Say so in the row, or add a short verdict on the COR additions. |
| F3 | LOW | Closed W2 items ECS-S5-08 and ECS-S5-10 have cited test files changed after the verdict revision; `merged_since_dossier` is empty. The changes add assertions (tenant refusal; producer identity), so no invalidation is seen, but I did not re-run them. The W2 verdict re-ran one file per item (ECS-S5-02: 1 of 7). | Add the two entries; have a verdict re-run the changed files. |
| F4 | LOW | Five closed W2 items (04, 05, 08, 11, 12) list "none recorded" for negative-test evidence; ECS-S5-07 is CLOSED yet its row carries "Exact blocker: a run with the extras, or an Operator decision" and a low defect noted by the verdict. A3-011 is DELIVERED_FIX with a real-tree AST gate and no seeded negative (the record says so). The specification requires negative tests for R17. | State these as CLOSED_WITH_RESIDUAL or add negative tests. |
| F5 | LOW | Several blockers name a generic owner ("EBH-7 owner", "HARNESS-W4 owner", "Campaign orchestrator", "ECS-S5-27-DW1 record owner") that no registry names. Fields are present, so the clause holds literally. | Name the role from `role_registry.yaml` or the owning item. |
| F6 | LOW | The decision table lists ordinary owner work as "Operator only" (section 5). It inflates the Operator queue; it does not change any state. | Split the table by reservation type. |

## Rows that can be settled now from repository evidence

Judged, not executed. Settling needs a change outside this item, so each is listed only.

| Row | Why it looks settleable |
|---|---|
| CF-DSN-IN-ARGV | Fixed on development by #1709. |
| CF-NEXUSLOOP-POSTURE, EQOA-A4-015 | #1708 landed the posture propagation; needs a record and verdict. |
| CF-DW1-LOG-PATHS | Sanitising logs or correcting the record sentence is an ordinary edit; DW1 verdict finding 1 already names the files. |
| CF-S5-36-BLOCKERS | The orchestrator can name B1..B6 in the S5-30, S5-31, S6-01 briefs. |
| EQOA-A2-047 (blocker 2), A1-015, A1-008, A7-003, A7-037, A2-031 | Record or wording edits with the text already proposed in DW1 and DW2; owner role can be assigned without an Operator decision. |
| EQOA-A3-019 | HRN-01..08 and the pinned-SHA rerun are runnable targeted tests. |
| EQOA-A2-027 | `INDEPENDENT_REVIEW_SKILL_X_RECHECK_2.md` is ACCEPTED but does not mention A2-027; a short verdict can bind it. |
| EQOA-A2-023 | Reviewer can be an independent agent session. |
| EQOA-A4-020 | DW1 added the seeded negative; the owner call remains but the "or a negative test" route is met. |

## Not verified

- The independence statements inside each verdict file (only the text was read; git cannot separate sessions).
- Test results claimed by the verdicts (PT-runs, 82 passed, 58 passed, 44 passed): not re-run, except the six WB07 tests and the 24 closure tests above.
- Whether the changed cited files of F3 and the WB01..WB06 drift files break any disposition at runtime (only the A2-049 tests were re-run).
- Contents of #1708 and #1709 beyond the commit subjects and the `p3_multiprocess_worker.py` import.
- Row-by-row factual truth of all 32 blocker texts against their sources (sampled by reading: DW1, DW2, WB10, WB11, WB12 records).
- `build_campaign_b_closure.py` internals (2144 lines) beyond the `--check` and tamper behaviour.

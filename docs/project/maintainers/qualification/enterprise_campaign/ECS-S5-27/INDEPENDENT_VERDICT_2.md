# ECS-S5-27-V2: second independent verdict on the Campaign B closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27; contracts C-DSP, C-AUD; evidence V-DSP, V-AUD; decision D-2).

## Revision and independence

- Verified revision: `origin/development` = `ee34255f39e3e828371430411abaee40f7294e3f` (branch `ecs-s5-27-v2`, `git rev-parse HEAD` after `git switch -C ecs-s5-27-v2 origin/development`).
- The record refresh came with PR 1731 (`5a4fafa6e`). PRs 1733 (N1), 1734 (N2), 1735 (PRODV verdict), 1739 (R1), 1746 (N2 verdict) and 1751 (R2) merged after it. None of them changed `CAMPAIGN_B_CLOSURE.jsonl`, the record or the summary (`git grep` for the PR numbers in the three files: 0 hits).
- The verifier is an agent session. It produced none of the checked material and wrote only this file. Producer and verifier cannot be separated by git (one author account for every commit); "independent" below means: the file's own text says it did not produce the run, and no producer authored it.

## Verdict

**NOT ACCEPTED.** The acceptance criterion may **not** be closed.

The accounting (13, 12, 51 and the 15 / 4 / 32 split) is correct and every settled disposition has an independent verdict. Two clauses fail at this HEAD:

1. "dossier reproducible" is false: the builder's own check exits 1 and the committed closure test fails (V2-1).
2. "every exact blocker ... is real today" is false for A4-015, for the two carried residual rows, for ECS-S5-13, and several blockers are not exact (V2-2, V2-4).

No state is wrongly promoted and no historical FAIL or BLOCKED result is lost. The failures are staleness and inexactness, not overclaiming.

## Method

Own derivation from the specification (Appendix A.5 rows ECS-S5-15..26, parsed by script: 51 ids, 51 distinct, each row's stated count equals its id count) compared with the `finding` rows of the JSONL; kinds and states counted from the JSONL; 19 verdict files opened (their per-finding sections and result lines read, not only the record's summary); 36 blocker texts read against the repository at HEAD; N1, N2, N2 verdict, PRODV verdict, R1 and R2 records read; the R1 and R2 product diffs read (`git show 204e16d62`, `git show a546763ac`); named test files run once.

## Clause table

| Clause | Result | Evidence |
|---|---|---|
| 13/13 W2 items accounted once | MET | ECS-S5-02..14 once each: 11 CLOSED, 2 EXACT_BLOCKER (ECS-S5-13, ECS-S5-14). |
| 12/12 WB accounted once | MET | WB01..WB12 once each. All 12 are EXACT_BLOCKER; none is closed. |
| 51/51 findings accounted once | MET | Spec A.5 yields 51 ids, 51 distinct; set equals the 51 `finding` rows (51 distinct). States: 15 CLOSED, 4 CLOSED_WITH_RESIDUAL_BLOCKERS, 32 EXACT_BLOCKER. Matches the expected 15 / 4 / 32. Seeded negatives turned the check red (see Commands). |
| Every disposition independently verified | MET, qualified | All 19 settled rows have a verdict file that exists at HEAD, names the finding, is not FAIL or BLOCKED and supports the status (table below). Qualifiers: V2-7, V2-8. Not independent: none of the 19. CF-DW1-LOG-PATHS (carried, CLOSED) rests on a builder check only (disclosed in its `closure_basis`). |
| Every exact blocker names owner and unblocking input | NOT MET | Fields are present on all 36 rows, but one is stale (A4-015), three carried or W2 residuals are stale (CF-NEXUSLOOP-POSTURE, CF-DSN-IN-ARGV, ECS-S5-13), and a set is not exact (V2-2, V2-4). |
| Dossier reproducible | NOT MET | `build_campaign_b_closure.py --check` exits 1 at HEAD: `anchor check failed: DSN guard test test_no_worker_or_caller_passes_a_dsn_flag missing`. `test_committed_output_equals_rebuild` fails (1 failed, 38 passed). Cause: R1 (PR 1739) renamed that test to `test_no_worker_or_caller_passes_a_dsn_in_argv`. With only that anchor name patched (reverted afterwards) the check prints `OK` and the closure file passes 39 of 39, so the cause is this one stale anchor. |

## The 19 settled findings (independence and evidence)

All verdict files exist at HEAD. Producer-vs-verifier is judged from each file's own statement. Result names are as the verdict file states them.

| Finding | Status | Verdict file (in its ECS-S5-nn directory) | Supports status | Independently verified |
|---|---|---|---|---|
| A4-044 | CLOSED (delivered fix) | 15 `V_AUD_INDEPENDENT_VERIFICATION.md`: CONFIRMED | yes | yes |
| A5-003 | CLOSED (no action) | 15, same file: CONFIRMED_SCOPED, blocker cleared | yes | yes |
| A4-006 | CLOSED (no action) | 16: CONFIRMED | yes | yes |
| A3-027, A4-026, A4-037 | CLOSED (delivered fix) | 17: CONFIRMED, "close on this AUD" | yes | yes |
| A2-047 | CLOSED_WITH_RESIDUAL | 18: CONFIRMED_SCOPED; REFUTED valid only on the auditor's X1 evidence; blocker 1 corrected by DW1 and covered by `DW1_INDEPENDENT_VERDICT.md` | yes | yes |
| A2-009, A3-011, A7-021 | CLOSED (delivered fix) | 19: CONFIRMED | yes | yes |
| A4-007 | CLOSED_WITH_RESIDUAL | 19: CONFIRMED_SCOPED; candidate ECS-S5-19-C01 left open | yes | yes |
| A4-025, A4-042 | CLOSED_WITH_RESIDUAL | 20: CONFIRMED_SCOPED, "may close as CONFIRMED_SCOPED with residuals" | yes | yes (COR additions for A4-042: producer work, V2-7) |
| A5-002 | CLOSED | 20: CONFIRMED, "close only after DRV re-runs P3b" | yes | yes for the verdict; the DRV re-run is producer work (V2-7) |
| A2-049 | CLOSED (no action) | 21: PASS_WITH_CORRECTIONS (REFUTED for resume prefixes) | yes | yes |
| A2-019, A5-012 | CLOSED | 24 `INDEPENDENT_VERDICT_2.md`: PASS | yes | yes |
| A2-024, A6-007 | CLOSED (no action) | 25: REFUTED (A2-024 at `ce8b857c1` only) | yes, point in time | yes |

Historical FAIL and BLOCKED results are kept in each row's `history` (every one of the 19 carries the older W3 audit verdict, FAIL or BLOCKED; WB10 also keeps the FAIL for A2-030). No limitation is accepted: `accepted_limitations_with_d2_record` is 0, and A1-012 is a blocker whose "ACCEPTED_SCOPED_LIMITATION" is a label only. No disposition has no independent verification.

## All 51 findings

Columns: S = settled (C), settled with residual (CR), exact blocker (B). Verified = an independent verdict covers the state. Blocker exact = names missing input, owner, revision, unblocking input, and is real and not doable by the campaign today. "stale", "doable", "contradiction" and "partly" are explained in V2-2 and V2-4.

| Finding | WB | S | Verified | Blocker exact |
|---|---|---|---|---|
| A1-021 | 01 | B | yes | partly: relabel is an ordinary edit (PR 1745 did the same for HARNESS-QINF-01); audit record route is real |
| A4-015 | 01 | B | partly (N2 verdict covers N2, the record does not) | **no, stale** |
| A4-044 | 01 | C | yes | n/a |
| A5-003 | 01 | C | yes | n/a |
| A7-030 | 01 | B | yes | yes (Operator go for AR-54 / PT-Q08 is real) |
| A4-006 | 02 | C | yes | n/a |
| A4-027 | 02 | B | yes | yes (the five `"lab"` sites still exist at HEAD, lines verified) |
| A7-009 | 02 | B | yes | yes |
| A7-028 | 02 | B | yes | yes |
| A7-031 | 02 | B | yes | yes |
| A8-006 | 02 | B | yes | yes |
| A3-027 | 03 | C | yes | n/a |
| A4-026 | 03 | C | yes | n/a |
| A4-031 | 03 | B | yes | yes (OD-031, `uaep_executor.py` untouched by N2) |
| A4-037 | 03 | C | yes | n/a |
| A2-047 | 04 | CR | yes | yes |
| A5-015 | 04 | B | yes | yes (Operator-mode full run) |
| A7-013 | 04 | B | yes | yes |
| A2-009 | 05 | C | yes | n/a |
| A3-011 | 05 | C | yes | n/a (N1 added a seeded negative; not in the record, no verdict, V2-3) |
| A4-007 | 05 | CR | yes | yes (security decision on C01) |
| A4-020 | 05 | B | yes | yes |
| A7-021 | 05 | C | yes | n/a |
| A4-025 | 06 | CR | yes | **no, contradiction** (V2-4) |
| A4-042 | 06 | CR | yes | **no, contradiction** (V2-4) |
| A5-002 | 06 | C | yes | n/a |
| A2-043 | 07 | B | yes | **no, doable** (independent requalification at a joint revision) |
| A2-049 | 07 | C | yes | n/a |
| A4-034 | 07 | B | yes | yes (reserved design decision) |
| A4-045 | 07 | B | yes | partly: mapping table already delivered by DW2; owner decision real |
| A2-027 | 09 | B | partly (the verdict does not name A2-027) | **no, doable** (bind by a short verdict; ECS-S5-34 B2/B3 is campaign work) |
| A4-040 | 09 | B | yes | yes (D-3) |
| A2-019 | 10 | C | yes | n/a |
| A2-030 | 10 | B | yes | partly: part c and the targeted replay are campaign items; b and d need the Operator |
| A5-012 | 10 | C | yes | n/a |
| A1-008 | 11 | B | yes | partly: proposal exists (DW2) |
| A1-012 | 11 | B | yes | yes (D-2 or fix) |
| A1-015 | 11 | B | yes | partly: wording proposal exists (DW2) |
| A2-023 | 11 | B | yes | **no, contradiction** (V2-4) |
| A2-024 | 11 | C | yes | n/a |
| A2-051 | 11 | B | yes | yes (original capture is unrecoverable by the campaign) |
| A6-007 | 11 | C | yes | n/a |
| A7-003 | 11 | B | yes | partly: inventory delivered by DW2; owner decision real |
| A7-007 | 11 | B | yes | yes |
| A7-037 | 11 | B | yes | yes, but narrowed by N1 and not updated (see V2-2) |
| A2-031 | 12 | B | yes | partly: owner runs the test at a pinned SHA, which is a targeted run the campaign can do |
| A3-019 | 12 | B | yes | **no, doable** (HRN-01..08 are targeted tests; only 5 stage files were re-run) |
| A4-039 | 12 | B | yes | yes |
| A4-047 | 12 | B | yes | **no, contradiction** (V2-4) |
| A5-010 | 12 | B | yes | yes (Operator-mode semantic run) |
| A8-020 | 12 | B | yes | yes |

Counts: settled 15, residual 4 (A2-047, A4-007, A4-025, A4-042), blockers 32. Independently verified: 49 yes, 2 partly (A4-015, A2-027).

## Blockers: stale and inexact, by id

**Stale (a later PR already satisfied or narrowed the stated input)**

- **A4-015.** The blocker says "Execution Engine owner for 12 rows; Governance owner for rows 8 and 46", and `later_evidence` says "0 settled, 4 partial, 10 not settled". PR 1734 (N2, verdict ACCEPTED WITH FINDINGS in PR 1746) propagated the posture for rows 19, 37 and 38 and kept rows 16, 20 and 21 with a pinned reason; R2 closed its findings N2-2..4. Rows 8 and 46 remain, with options A and B and a recommendation (B). I re-ran `test_ecs_s5_27_n2_posture_rows.py` and the DW1 probe: 18 passed. The state stays EXACT_BLOCKER; the blocker text, owner split and `later_evidence` are wrong.
- **CF-NEXUSLOOP-POSTURE** and **CF-DSN-IN-ARGV.** Both say an independent verification of the PRs "none exists". `ECS-X-PRODV/INDEPENDENT_VERDICT.md` (PR 1735) is that verification (ACCEPTED WITH FINDINGS), and R1 and R2 then corrected its findings. Their residual input has changed to "verify R1 and R2", which this verdict supplies in part (V2-5 and V2-6 stay open for the posture row).
- **ECS-S5-13 (W2).** The blocker says PR 1725 "has no independent verification". The PRODV verdict covers b1d6fa20b (LKW-1..3); R1 corrected LKW-2 and LKW-3 (tests pass, see Commands). E4, E5 and the PostgreSQL contract test remain real.
- **ECS-S5-07, 04, 05, 08, 11, 12, and A3-011.** Their "no seeded negative" notes predate N1 (`followup_n1`), which added revert-and-fail controls and a seeded negative. N1 has no independent verdict, so these are not stale states, but the record is stale (V2-3).
- A7-037: the blocker is still real, but N1 found the register's own docstring scopes it to the nine L3 skips, so the question "do the 162 outside sites need rows" is a scope decision the register already implies; the record does not say so.

Rows I checked and found **not stale**: A4-027 (all five `tenant_id="lab"` sites present at HEAD), A5-015, A7-037 (still real), A1-021 (the claim at roadmap line 2020 is unchanged; PR 1745 touched only HARNESS-QINF-01).

**Not exact (the campaign can do the work, or the row contradicts itself)**

- **Contradiction between required input and route:** A4-025 and A4-042 ("The Operator assigns the CONFIG-X owner" versus route "the orchestrator assigns ... ordinary: no reserved class applies"; the WB06 area row also lists Operator), A4-047 ("The Operator names the owner (decision G-DEC)" versus "the orchestrator assigns the owner (ordinary)"), A2-023 ("the Operator designates the reviewer" versus "the orchestrator designates ... no reserved class applies"). The Operator queue is inflated by work the orchestrator route already admits is ordinary.
- **Blocker on the campaign itself:** WB08 (the orchestrator assigns one owner item per module; no registry owner exists, so the blocker is the orchestrator's own task), CF-S5-36-BLOCKERS (the input is "the briefs", which the record says are not in git; the row cannot be verified from the repository), A3-019 (HRN-01..08 and a pinned-SHA rerun are targeted tests), A2-043 and A2-027 (an independent requalification or a short binding verdict, which a verifier session can write).
- **Partly doable:** A1-021, A1-008, A1-015, A2-031, A7-003, A4-045, A2-030 (see table). Proposals exist; only the owner act is outstanding, but "ARCH-FREEZE owner", "DUP-X owner", "QUAL-X owner", "EBH-6 hardcoding owner" and "EBH-7 skip-register owner" are labels that `governance/agent-control-plane/role_registry.yaml` does not contain; the record's `owner_resolution` admits "named person or session: none recorded". This is the first verdict's F5 and it remains LOW.

## First-verdict findings (`INDEPENDENT_VERDICT.md`)

| ID | Status at HEAD | Basis |
|---|---|---|
| F1 (stale against development) | Closed at PR 1731, **reopened** | PR 1731 folded in #1708, #1709 and #1704. The six PRs since (V2-2) make the record stale again. |
| F2 (A4-042 closure scope) | Closed | Row carries `closure_scope`: "covers the neutral defaults proven by the verdict; override test and doc correction are producer work without a verdict". |
| F3 (ECS-S5-08, ECS-S5-10 merged_since) | Closed | Both rows list #1658 and #1692 with "verdict covers the file as at 6e0837090". |
| F4 (negative-test evidence) | Partly closed | ECS-S5-07 contradiction corrected (record section 6.1). N1 produced the missing controls but is not folded in and has no verdict (V2-3). |
| F5 (generic owners) | Closed by disclosure, residual LOW | `owner_resolution` on 36 rows maps each owner atom to a role or "none recorded". Labels remain unregistered. |
| F6 (decision table mixes ordinary and reserved) | Closed | Record section 3.2 (reserved and mixed) and 3.3 (ordinary owner work) are split. Residual contradictions in V2-4. |

## Post-verdict additions: R1 (PR 1739) and R2 (PR 1751)

**R1: closes the findings it names.**
- DSN-1: `StagedWriteHandle` has no `dsn` field (diff in `p4_staged_persistence.py`: field and four constructor arguments removed); test `test_serialised_staged_handle_carries_no_dsn`.
- DSN-2: `P2_DEFAULT_PG_DSN` removed; `test_without_the_environment_variable_there_is_no_dsn_and_no_connection`, `test_no_credential_literal_in_dist_scale_x_sources`.
- DSN-3: the guard scans every argv-shaped list for secret-like flags, `--flag=value`, URLs and starred values, with 12 seeded negatives and 3 clean controls.
- LKW-3: `DocumentStoreTaskWorker._drain` hands the claim slot to the claimed rows in one step and releases it on failure (product diff read); 4 tests.
- LKW-2: the Slack companion is an active-work source with a counter released in `finally`; 7 tests. LKW-1: decision "an injected runtime belongs to its owner", pinned by 3 tests. This is a design decision, not a fix; I accept it as stated and note it was not independently challenged beyond reading the diff.
- All named test files pass (Commands). Residual stated by R1 and unverified here: a Slack event arriving during the drain is dropped without a reply, and `tests/host/test_slack_companion_lifecycle.py` cannot run here (missing optional `ollama`).

**R2: closes POS-2, POS-3 (for the three named collaborators), POS-4, POS-5, N2-2, N2-3, N2-4.** Product diff read: `validate_nexus_plan(..., production_mode=)` refuses registered-but-not-routable agents and agentless steps with no routable candidate; `require_production_collaborator` refuses an explicit classifier, planner or retry engine whose `production_mode` is not `True` in a production `NexusLoop`, and a non-production retry engine or handoff coordinator under a production router in `GraphExecutor`; `set_retry_policy` raises a typed `TypeError`; `AgentEngine` refuses an executor with no posture; the UNSUPPORTED reason distinguishes "registered but not routable in production". The 21-test corrections file and the 4-test paths file pass. N2-1 is covered for execute, worker, handoff and child; resume and replay are not run (V2-9).

Judgement of the two points R2 raises:

- **V2-5 (MEDIUM, a finding).** An explicit `graph_executor` passed to a production `NexusLoop` is not posture-checked (`nexus_loop.py:261, 444`: `graph_executor or GraphExecutor(...)`). This is the same defect class as POS-3: a collaborator with a non-production router, retry engine or handoff coordinator runs inside a production loop silently. R2's reason ("GraphExecutor exposes no `production_mode`") is not an obstacle: the executor already reads `self._router.production_mode` internally (`graph_executor.py:266, 271, 273`), so a read-only property and one `require_production_collaborator` call close it. It was disclosed, but disclosing a gap in the class the verdict asked to close does not close it.
- **V2-6 (MEDIUM, a finding).** A delegated child node now carries `str(active_run_id)` (`graph_executor.py:1064`) instead of `<task_id>:<node_id>`. The old value was not canonical and any real context engine refused it, so the change fixes a real defect. But the child now shares the run id of its parent and of its siblings, in every posture, while `delegation.parent_run_id` and `PARENT_NODE_ID` still express a parent-child lineage; consumers keyed on `metadata["run_id"]` (the adaptive routing key in `runtime_config_bridge.py:218`, the context request `run_id` and `trace_id` in `uaep_assemble.py:33`, ACP identity minting in `acp_run.py:82`) now receive the parent's id for every child. The new test only asserts that a production kernel session is built with an identity; it asserts nothing about run-id uniqueness or lineage. Whether a child needs its own canonical run id is a design question R2 decided without recording a reason or a test. I did not establish harm; I did establish that the choice is unpinned.

## Findings

| ID | Severity | Finding | Required correction |
|---|---|---|---|
| V2-1 | HIGH | Dossier not reproducible at HEAD: builder `--check` exits 1 and `test_committed_output_equals_rebuild` fails, because PR 1739 renamed the guard test the builder anchors on. The `fix_evidence.tests` of CF-DSN-IN-ARGV names `...::test_no_worker_or_caller_passes_a_dsn_flag`, which no longer exists. No CI gate caught it (the closure test is red on development). | In `build_campaign_b_closure.py` (line 2364 and line 2392) use `test_no_worker_or_caller_passes_a_dsn_in_argv`; regenerate; the check and the 39 tests must be green. |
| V2-2 | HIGH | Record is stale against six merged PRs (1733, 1734, 1735, 1739, 1746, 1751): A4-015 blocker and `later_evidence`, CF-NEXUSLOOP-POSTURE and CF-DSN-IN-ARGV "none exists", ECS-S5-13 "PR 1725 has no verification", A7-037 scope note. Clause "real today" fails. | Fold the six PRs into the builder as `merged_since_dossier` entries with their verdicts; rewrite A4-015 to rows 8 and 46 (owner Governance, options A and B from the N2 record); restate the carried and W2 residuals; regenerate. |
| V2-3 | MEDIUM | N1 (PR 1733: seeded negative for A3-011, `importorskip` guard for ECS-S5-07, revert-and-fail controls for ECS-S5-04, 05, 08, 11, 12) has no independent verdict anywhere. The record does not include it; once it does, it needs one. | An independent verdict for PR 1733, or leave N1 out of any closure claim and say so. |
| V2-4 | MEDIUM | Inexact blockers: contradictions in A4-025, A4-042, A4-047, A2-023; blockers on the orchestrator's own work in WB08 and CF-S5-36-BLOCKERS (not verifiable in git); campaign-doable A3-019, A2-043, A2-027. | Either do the work (assign the owners, designate the reviewer, run HRN-01..08 at a pinned SHA, write the requalification verdicts) or rewrite each blocker to the single real missing input and its true owner. |
| V2-5 | MEDIUM | Explicit `graph_executor` in a production `NexusLoop` is not posture-checked (same class as POS-3). | Expose the executor's router posture and require it in `NexusLoop(production_mode=True)`; add a seeded negative. Until then CF-NEXUSLOOP-POSTURE cannot close. |
| V2-6 | MEDIUM | Delegated child nodes share the parent's run id; no test pins lineage or uniqueness; behaviour changed in every posture. | Record the design reason and add a test for the child run id (distinct id with parent link, or an explicit statement that sharing is intended and which consumers it was checked against). |
| V2-7 | LOW | Post-verdict producer work in settled rows has no verdict: A4-042 (override test and doc correction, #1508), A5-002 (DRV re-run of P3b on development, which the verdict made a precondition), A2-049 (#1522) and A6-007 (#1534). The rows disclose it for A4-042; the others say "no state change". | State the closed scope per row as for A4-042, or add a short verdict. |
| V2-8 | LOW | CF-DW1-LOG-PATHS is CLOSED on a builder check only; the builder scans `.log` and `.jsonl`, but `DW1_INDEPENDENT_VERDICT.md` still quotes a local drive path and a user home directory. A2-024 is closed at `ce8b857c1` only and was not re-run here. | Extend the scan to `.md` or accept the quoted paths in the record; note the revision binding of A2-024. |
| V2-9 | LOW | R2 did not exercise resume or replay with the production posture (stated). | One resume test, or a record of why none applies. |
| V2-10 | INFO | TRACE-X r5 q04, r5 q05 and r6 q02 stay red on development; TRACE-X therefore cannot serve as evidence for the A4-015 rows 20 and 21 pins. Known and not caused by this item. | A re-pin item. |

## Smallest set of corrections before the criterion may close

1. V2-1: one anchor name in the builder, regenerate (a few lines).
2. V2-2: fold the six PRs and the PRODV verdict into the record and rewrite the four stale rows; regenerate; run the builder check and the closure test.
3. V2-4: for the nine rows named, either settle them now or rewrite the blocker to one real input and one real owner.
4. V2-5 and V2-6: repair or record, so CF-NEXUSLOOP-POSTURE and CF-DSN-IN-ARGV can be settled against this verdict (CF-DSN-IN-ARGV may close with this verdict once V2-1 and V2-2 are done: R1 is verified here).
5. A refresh verdict that re-checks the refreshed record (V2-3 can be answered there by naming N1 as unverified).

The expected finding-level counts (15 settled, 4 residual, 32 exact blockers) do not need to change; A4-015 stays a blocker.

## What I did not verify

- The independence statements inside every verdict file (text only; git cannot separate sessions).
- Test results claimed by the 19 verdicts and by DW1 and DW2 (not re-run); N1's controls; the "162 passed over 16 existing files" of N2; R2's red proofs ("16 failed, 5 passed" with the product reverted) and R1's red counts (I did not revert product).
- Whether PRs after 1731 outside the named ones (for example #1749, #1752, #1755, #1756) changed any file cited by a settled disposition. I did not re-run the evidence of any settled finding at HEAD.
- Runtime behaviour of R2's child-run-id change beyond the 4 path tests; any production host that composes an explicit `GraphExecutor`.
- Live PostgreSQL, real Slack, the hosted engine path, Operator-mode runs, `tests/host/test_slack_companion_lifecycle.py` (missing `ollama`).
- The builder internals beyond its check mode and the three seeded changes; the master matrix beyond the removal test; the truth of all 36 blocker texts against their sources (checked in full for the rows named in this verdict, by reading for the rest).
- `igx_goal test-claim` and `test-record`: no goal is open in this session (`igx_goal: bad goal id ''`), so no claim was recorded.

## Commands and exit codes

| Command | Exit |
|---|---|
| `git fetch origin development` | 0 |
| `git switch -C ecs-s5-27-v2 origin/development` | 0 (HEAD `ee34255f39e3e828371430411abaee40f7294e3f`; a config write warning was printed, the branch was created) |
| `uv run python .../ECS-S5-27/build_campaign_b_closure.py --check` (unpatched HEAD) | **1**: `anchor check failed: DSN guard test test_no_worker_or_caller_passes_a_dsn_flag missing` |
| Same, builder line 2364 patched to the new test name (uncommitted) | 0: `OK: committed files equal the rebuild` |
| Seeded: delete one JSONL row (row 20), `--check` | 1: `DIFFERENT: CAMPAIGN_B_CLOSURE.jsonl`; restored with `git checkout` |
| Seeded: duplicate one JSONL row, `--check` | 1: `DIFFERENT: CAMPAIGN_B_CLOSURE.jsonl`; restored |
| Seeded: delete the A4-015 row from `EQO_A_REM_MASTER_FINDING_MATRIX.jsonl`, `--check` | 1: `anchor check failed: ids not in the master matrix: ['EQOA-A4-015']`; restored |
| One `igx_bounded` run, one pytest process over: `test_dist_scale_x_worker_dsn_not_in_argv.py`, `test_injected_sync_runtime_ownership.py`, `test_slack_companion_active_work.py`, `test_document_store_worker_in_flight_count.py`, `test_ecs_x_prodv_r2_posture_corrections.py`, `test_ecs_x_prodv_r2_production_paths.py`, `test_ecs_s5_27_campaign_b_closure.py` (the last with the patched builder) | 0: 106 passed (108 s) |
| Builder restored (`git checkout`), then `uv run pytest .../test_ecs_s5_27_campaign_b_closure.py -q` (second run of this one file, to get the unpatched result) | **1**: 1 failed (`test_committed_output_equals_rebuild`), 38 passed |
| `uv run pytest tests/unit/runtime/nexus/test_ecs_s5_27_n2_posture_rows.py tests/unit/runtime/nexus/test_dw1_a4_015_production_mode_posture_probe.py -q` | 0: 18 passed |

After every seeded change the tree was restored; `git status --short` showed only this file.

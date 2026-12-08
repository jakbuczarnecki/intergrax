# Enterprise Campaign run under M-003 (working plan and checkpoint)

Mandate: governance/mandates/M-003.yaml
Requirements: docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md (+ closure criteria, requirement trace) at 9969e1375.
Coordinator: successor of local_88233d76-2ca5-4397-b858-8d0d4b61daeb (its children local_7a10782d and local_db2fcf20 were interrupted by the Operator with no commits and a clean tree; do not resume them).
Local checkpoint only: agent-env/ is excluded from M-003, never commit this file.

## Steps

- [x] Read M-003, roadmap, closure criteria (base 294cd8f7c)
- [ ] P1 EC-06 + EC-05 + EC-07: T-IGX-184-A (implementer subagent, review, merge)
- [ ] P3 EC-24, EC-01, EC-20, EC-08: T-IGX-185-A (implementer subagent, review, merge)
- [ ] P5 EC-10..13 residue, EC-09 W4 settlement, EC-21 SCHED, EC-22 TRACE-X (T-IGX-186-A)
- [ ] P6 EC-14, EC-15, EC-17, EC-16, EC-25, EC-18
- [ ] P7 EC-19, EC-23; EC-26 blockers recorded

EC-02, EC-03, EC-04: proven, reuse while code is unchanged (verify unchanged in P7).

## Merge constraint (found 2026-12-07)

Implementer subagents commit under the coordinator's host session (local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c), so this session can neither record the review PASS nor merge (C4/C5). A separate top-level session must review and merge: PR #1016 (T-IGX-184-A), PR #1021 (T-IGX-185-A). Offer it once the PRs are ready.

## Sessions (started 2026-12-07 on Operator "yes")

- Reviewer/merger: local_fce7fd14-cae2-42c5-91de-869e9138fa0f (send it each ready PR).
- P5 (EC-09..13, 21, 22): local_0dc738d1-e908-4814-a40c-3b93f86c92de. P6 (EC-14..18, 25): local_2f9a9667-c71f-4b3a-8e66-5259632a21cc. Do not duplicate their work here.
- This session finishes #1016 and #1021, then P7 (EC-19, 23, EC-26 blockers).

## State 2026-12-07 afternoon

- #1044 merged by Operator (266357417); EC-11/EC-13 tests pass on that head (P5 report: 808 passed, 6 skipped). Reviewer's review-record for #1044 was denied by the permission system (do not work around). P5 holds an uncommitted Ollama client follow-up.
- #1045 replaced by branch igx/t-igx-212-a-ec14-ec15 (PR not yet open).
- #1016 (needs new ticket id, T-IGX-184-A taken; needs Ref: line) and #1021 (Ref: line, stale evidence): own subagents a854f7b00bc666786 and a9c722b8b8b353b28 had not reported; verify before dispatching successors.

## EC-06 facts (static, 294cd8f7c)

- Contracts: intergrax/runtime/replay/contracts/{run_record_store,run_record_dto,artifact_store,artifact_dto}.py (read-only protocols; no save, no durable impl).
- Pattern: intergrax/runtime/governance/sqlite_execution_metrics_store.py.
- Composition: runtime/governance/production_governance_composition.py (ProductionGovernanceInputs, no consumer).
- Bridge: runtime/governance/post_run_governance_bridge.invoke_post_run_governance (returns None on blank ids). Consumers: nexus_loop.py ~1030, uaep_executor.py ~769.
- ARCH-FREEZE session active (PRs #1000-#1014): check open PR file overlap before editing shared files.

## State 2026-12-07 ~17:00 (checkpoint)
- Merged: #1044 #1052 #1053 #1055 #1016 #1021 #1074.
- URGENT: merged #1016 likely refuses every strict run (no finalize_run); fix agent add251b61f9e7159f (fix PR, then max_steps BLOCK PR).
- Agents: a8cc0a9f0b3fba7ca prod_q 7 red; a0a499b98a980e143 EC-08 root causes. Not started: 4 pdc_x/d8 retention tests (only those; ARCH-FREEZE owns composition).
- Sessions: ec-p6 EC-17 probes, red governance-fast from #1052, then EC-19; ec-p5 EC-21/22 PR, then EC-23; ec-review local_fce7fd14.
- ARCH-FREEZE session local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84 gives notice before G2 freeze.
- Open Operator items: claude auth login (review-run); EC-14 decisions D1-D4 (ec14-operator-decisions.md), unanswered.

## State 2026-12-07 evening (checkpoint)

- Merged: #1075 #1076 #1083 #1089 #1092 #1097 #1099 #1100 #1102 #1104 #1106 (#1106 supersedes #1087 and includes #1095).
- Open: #1115 (T-IGX-262-A thread leak, sent to review; overlaps ARCH-FREEZE #1105); #1091 draft (agent ac2b4880168ab2200, waiting on its tests).
- Running: h10 / strict follow-on record collision fix (new implementer, T-IGX-280-A); ec-p6 EC-17 probes (WB07/09/10/11 red, WB01 and W2-01 time out), EC-19 prepared, tests not run.
- Blocked per ec-p5 (#1099 receipt): rest of EC-09, EC-12, EC-23. EC-26 blocked (ARCH-FREEZE final candidate, A4-040, IIAC).
- Follow-ups: EC-08 G4 DUP-X pin excluded by M-003; UAEPAgent.get_steps compat break needs COMPAT-X ratification; #1083 D2 severity rating needs a separate non-fixing session; no Nexus-loop e2e with persisting trace store; review verdicts for #1097/#1099/#1100 not recorded; verify combined development (Nexus gate) after these merges.

## Checkpoint 2026-12-07 (late)

- Merged since last checkpoint: #1091 #1115 #1123 #1127 #1128 (reviewed PASS).
- Accepted: EC-02 03 04 11 13 21. Not accepted: EC-05 (#1140), EC-07 (#1130 reissue), EC-06/10/22 (STATE-X fix, subagent a9a26861ad46971b0; then give ec-review the SHA to rerun 4 files).
- #1134 review FAIL (MCP lifespan order); fix by subagent a5c952552bfbbab64. #1140 awaits review.
- review-run works again; ec-review (local_fce7fd14-...) reviews and merges. ec-p6 reissues #1130, runs EC-17.
- Pre-G2 freeze (ARCH-FREEZE local_6d3db48d-...): land #1134, #1130, then success-path admission-thread close owners (send paths to ARCH-FREEZE before starting; after #1134). Follow-up: LKW background_worker_factory/_main have no startup scope.
- Open Operator question: do option A (strict accept, schema/contract change) before the freeze? Not approved.
- Later: EC-08 rerun, EC-24/01/20 baseline, EC-14 severity rating, EC-25 unblocked findings, batch EC-09/12 decisions.
- EC-17 WB09 finding (outside M-003, untouched): package_b_strict_production_serving_command.py raises ExceptionGroup when serving and session close both fail -> exit 1 + traceback instead of 2 (test_pb_s13_...). Needs Operator coverage; freeze applies.
- #1143 (STATE-X) open; follow-up: ADAS archive/journals undiscovered by scanner, aliasing bug soundness_tests.py:276. #1134 merges after #1105.

## Stopped by the Operator (2026-12-08)

- The Operator ended roadmap execution; this plan is closed, not complete. Do not resume without a new instruction.
- Accepted: EC-01..07, 10, 11, 13, 21, 22 (12 of 26). EC-08 and EC-20 verification was interrupted; EC-17 probes WB07..WB12 and W2 were not rerun.

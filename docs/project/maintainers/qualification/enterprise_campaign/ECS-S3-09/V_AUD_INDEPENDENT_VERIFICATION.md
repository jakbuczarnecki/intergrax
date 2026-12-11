# ECS-S3-09 independent verification (V-AUD, C-AUD, Q2)

Date: 2026-12-11. Revision verified: `development` at `48385b3680ff71cfe4b81bb86fed589f63e1f459` (producer record merged by PR 1569 and 1571).

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.

## Verdict: NOT ACCEPTED

The 186/186 accounting is correct. The dispositions are not: 48 of the 164 rows verified here are REJECT. In addition, 74 of the 164 rows do not close their finding under specification 1.8 (48 rejected, 26 accurate exact blockers), because an exact blocker is not a disposition. The acceptance items "174/174 W4-routed findings dispositioned" and "every disposition independently verified" with a passing result are therefore not met.

## Independence

The verifier produced none of ECS-S3-01 to ECS-S3-09. It is an AI sub-agent session on the same model family as the producers may have used; no model or organisational independence beyond session and authorship is claimed. No producer file was edited and no finding was remediated.

## Scope and method

- Rows: every W4-routed disposition without a committed independent verdict, 164 rows (ECS-S3-01..04: 4, ECS-S3-05: 91, ECS-S3-06: 69). The 10 rows with committed verdicts (ECS-S3-07: 5, ECS-S3-08: 5) were not re-verified. The S5 dispositions of the 12 listed findings belong to ECS-S5-44.
- Per row: the finding text, the cited evidence and the current files were compared. Per-row results: `V_AUD_VERDICTS.jsonl`.
- `method: READ` (154 rows) means the verdict rests on reading files, searches and git history only. `method: RUN` (10 rows) means a named script or targeted test file was also executed.
- ACCEPT: the recorded disposition, including an exact blocker, is accurate. REJECT: the disposition is wrong (claimed delivered but the condition persists, or the exact blocker is false or stale). A REJECT does not state whether the finding is open or closed beyond its reason. REJECT severity is the finding's severity.
- Runs: pytest on named files in two batches, 140 and 83 passed, no xdist; `verify_iiac_manifest_corpus.py`, `build_impact_map.py`, `check_integration_vendor_imports.py` and `check_dependency_ownership.py` passed. No `igx_goal test-record` was made: the verifier holds no goal lease and did not take one over.

## Per-finding result

| Task | ACCEPT | REJECT | BLOCKED |
|---|---|---|---|
| ECS-S3-01..04 | 4 | 0 | 0 |
| ECS-S3-05 | 66 | 25 | 0 |
| ECS-S3-06 | 46 | 23 | 0 |
| Total | 116 | 48 | 0 |

REJECT by severity: MEDIUM 28, LOW 19, INFO 1. REJECT by impact: CONDITIONS_ARCH_FREEZE 27, NON_BLOCKING_WITH_EVIDENCE 18, IMPACT_UNKNOWN 3.

## Findings of this verification

| Id | Severity | Finding |
|---|---|---|
| V-1 | MEDIUM | 21 ECS-S3-05 rows claim delivery (`DELIVERED_EARLIER`) while the condition the finding describes is still present. A recurring pattern is an added gap note that "changes no status" and is counted as the remedy. |
| V-2 | MEDIUM | 4 ECS-S3-05 exact blockers (A2-026, A2-032, A7-002, A8-019) describe missing work that is already delivered. |
| V-3 | MEDIUM | 23 ECS-S3-06 exact blockers are false or stale. The producer counted only findings named by ID and did not apply the DS-1..DS-6 decisions DP-01..DP-68 (DP-54 excepted). 14 are already decided with execution pending; 9 are already delivered (A2-004, A3-026, A4-002, A4-043, A4-046, A5-001, A8-002, A8-017, A8-022). |
| V-4 | MEDIUM | 26 decided ECS-S3-06 rows name no ECS execution task for their consequence (list below). ECS-S3-06 requires the consequence to be executed or routed to an ECS task. The specification names these IDs only in the ECS-S3-06 row of Appendix A.5; no other task block takes them. ECS-S3-07 consumes exact blockers, not decided but unexecuted consequences. Owner of the routing: the orchestrator or Operator through a specification change. |
| V-5 | INFO | The 31 settling decisions rest on `OPERATOR_DECISIONS_EQOA_REMEDIATION.md`, an unsigned orchestrator transcription. Their consequences are not executed. |
| V-6 | MEDIUM | 9 of the 34 earlier dispositions are unchanged but fail verification: A2-007, A2-033, A2-036, A2-044, A2-046, A3-017, A7-016, A7-022, A8-007. |

IDs without an `EQOA-` prefix are `EQOA-` IDs.

V-4 list: A0-006, A2-037, A2-038, A3-008, A3-010, A3-016, A3-022, A3-025, A4-009, A4-012, A4-013, A4-016, A4-017, A4-019, A4-024, A4-030, A4-032, A4-035, A4-036, A6-002, A6-006, A7-019, A8-003, A8-004, A8-013, A8-021.

Interpretive point: the REJECT verdicts for A2-008, A2-020, A2-041 and A2-048 rest on generic decisions (OD-REM-01, DP-04, DP-05) that do not name these findings. If the deciding authority holds that a generic decision does not settle them, these four become ACCEPT. The overall verdict does not change.

## Global checks (run)

| Check | Result |
|---|---|
| 186 rows, 186 unique, same set as `W4_186_ACCOUNTING.jsonl` | PASS |
| 174 W4 IDs of specification Appendix A.5 all present | PASS |
| 12 listed rows carry the owning S5 task of Appendix A | PASS |
| 34 earlier dispositions unchanged | PASS (see V-6) |
| No BLOCKS impact removed; impact and severity equal to the master matrix and findings | PASS |
| All 54 exact blockers carry an owner | PASS (some owners are role descriptions; A5-008 names only a scripts ticket) |

## Remaining work and owners

The rejected rows return to their producing tasks: 25 to ECS-S3-05 and 23 to ECS-S3-06. The accounting record then needs a new revision by the ECS-S3-09 producer and re-verification of the changed rows. The verifier made no change to any of them.

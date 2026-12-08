# EC-18 requirement completeness receipt (mandate M-003)

**Verdict: GAPS, 171 gaps. EC-18 is NOT accepted.** All gaps are in the 240 findings.

## Run

- Data revision: `development` `1495c7c82` (this change adds no input data of the checker).
- Command: `uv run python -m scripts.qualification.ec_requirement_completeness` (exit 1; `--json` for the full report).
- Tests: `tests/unit/qualification/test_ec_requirement_completeness.py`.

## Counts

Expected id sets come from the WBS, the Campaign A `FINDINGS.jsonl` and the closure-criteria register; they equal the roadmap scope.

| Kind | Expected | Missing or duplicate in the trace | Recorded statuses |
|---|---|---|---|
| Work items | 151 | 0 | `BLOCKED` 38, `EXECUTED_PENDING_AUDIT` 27, `PARTIAL` 86 |
| Findings | 240 | 0 | `(no per-finding record)` 51, `ALREADY_CORRECTED_DOCUMENTARY_DISPOSITION` 19, `ALREADY_CORRECTED_PRIOR_OWNER_EVIDENCE` 15, `ALREADY_CORRECTED_VERIFIED` 5, `BLOCKED_EXACT_AUTHORITY` 12, `BLOCKED_FORMAL_ACCEPTANCE` 1, `EXACT_BLOCKER` 4, `NONE_JUSTIFICATION_REUSED` 5, `OWNER_DECISION_REQUIRED` 80, `OWNER_PATCH_DELIVERED` 26, `PARTIAL` 2, `PARTIAL_OWNER_PATCH` 13, `REQUALIFY_BOUND_TO_FORMAL_GATE` 7 |
| Criteria | 25 | 0 | `NOT_MET` 5, `NOT_VERIFIED` 5, `PARTIALLY_MET` 15 |

Work items: each has one accounting record with resolvable evidence references; every WBS dependency and DAG edge resolves, matches the trace and has no cycle. This is a recorded status, not acceptance: no work item is `ACCEPTED`.

Criteria: each has one status that agrees in the trace, the closure matrix and the accounting, with a resolvable evidence reference. No criterion is met.

## Gaps

| Kind | Code | Count |
|---|---|---|
| finding | `DISPOSITION_MISSING` | 51 |
| finding | `NOT_SETTLED` | 119 |
| finding | `STATUS_EXCEEDS_EVIDENCE` | 1 |

Finding ids below omit the `EQOA-` prefix.

### No per-finding disposition record (51)

Campaign B findings: evidence exists at work-area level only.

| Work area | Findings |
|---|---|
| WB01 | `A1-021`, `A4-015`, `A4-044`, `A5-003`, `A7-030` |
| WB02 | `A4-006`, `A4-027`, `A7-009`, `A7-028`, `A7-031`, `A8-006` |
| WB03 | `A3-027`, `A4-026`, `A4-031`, `A4-037` |
| WB04 | `A2-047`, `A5-015`, `A7-013` |
| WB05 | `A2-009`, `A3-011`, `A4-007`, `A4-020`, `A7-021` |
| WB06 | `A4-025`, `A4-042`, `A5-002` |
| WB07 | `A2-043`, `A2-049`, `A4-034`, `A4-045` |
| WB09 | `A2-027`, `A4-040` |
| WB10 | `A2-019`, `A2-030`, `A5-012` |
| WB11 | `A1-008`, `A1-012`, `A1-015`, `A2-023`, `A2-024`, `A2-051`, `A6-007`, `A7-003`, `A7-007`, `A7-037` |
| WB12 | `A2-031`, `A3-019`, `A4-039`, `A4-047`, `A5-010`, `A8-020` |

### Recorded but not settled (119)

Under the finding disposition rules a blocked, partial or pending status is not a disposition.

| Status | Count | Findings |
|---|---|---|
| `BLOCKED_EXACT_AUTHORITY` | 12 | `A2-029`, `A2-032`, `A3-002`, `A3-003`, `A4-018`, `A6-005`, `A6-008`, `A7-002`, `A7-033`, `A7-034`, `A7-035`, `A8-001` |
| `BLOCKED_FORMAL_ACCEPTANCE` | 1 | `A2-015` |
| `EXACT_BLOCKER` | 4 | `A2-026`, `A5-005`, `A5-008`, `A8-019` |
| `OWNER_DECISION_REQUIRED` | 80 | `A0-001`, `A0-002`, `A0-003`, `A0-004`, `A0-005`, `A0-006`, `A0-007`, `A1-011`, `A1-017`, `A1-018`, `A2-001`, `A2-002`, `A2-004`, `A2-008`, `A2-017`, `A2-020`, `A2-022`, `A2-025`, `A2-034`, `A2-037`, `A2-038`, `A2-040`, `A2-041`, `A2-042`, `A2-048`, `A2-050`, `A3-007`, `A3-008`, `A3-010`, `A3-014`, `A3-016`, `A3-021`, `A3-022`, `A3-025`, `A3-026`, `A4-002`, `A4-003`, `A4-004`, `A4-009`, `A4-011`, `A4-012`, `A4-013`, `A4-016`, `A4-017`, `A4-019`, `A4-024`, `A4-030`, `A4-032`, `A4-035`, `A4-036`, `A4-043`, `A4-046`, `A5-001`, `A5-006`, `A5-009`, `A6-001`, `A6-002`, `A6-006`, `A7-005`, `A7-008`, `A7-010`, `A7-014`, `A7-015`, `A7-017`, `A7-018`, `A7-019`, `A7-023`, `A7-025`, `A7-027`, `A7-029`, `A7-036`, `A8-002`, `A8-003`, `A8-004`, `A8-012`, `A8-013`, `A8-014`, `A8-017`, `A8-021`, `A8-022` |
| `PARTIAL` | 2 | `A3-004`, `A6-004` |
| `PARTIAL_OWNER_PATCH` | 13 | `A1-020`, `A2-014`, `A3-001`, `A3-018`, `A4-005`, `A4-038`, `A4-041`, `A5-014`, `A7-006`, `A7-020`, `A7-024`, `A8-009`, `A8-018` |
| `REQUALIFY_BOUND_TO_FORMAL_GATE` | 7 | `A0-008`, `A2-035`, `A3-012`, `A3-013`, `A3-030`, `A5-007`, `A5-011` |

### Other (1)

- `STATUS_EXCEEDS_EVIDENCE` `EQOA-A4-008`: NONE_JUSTIFICATION_REUSED without evidence.

## Unsettled findings named in later receipts

Prose receipts are not parsed as dispositions. Some of these findings may have been corrected or re-checked since the accounting; the structured records do not say so.

| Receipt | Findings |
|---|---|
| `EC01_EC20_EC24_EVIDENCE_RECEIPT` | `A4-007` |
| `EC09_EC12_EC23_BLOCKER_RECEIPT` | `A0-001`, `A0-002`, `A0-003`, `A0-004`, `A0-005`, `A0-006`, `A0-007`, `A0-008`, `A1-011`, `A1-017`, `A1-018`, `A1-020`, `A2-001`, `A2-002`, `A2-004`, `A2-008`, `A2-014`, `A2-015`, `A2-017`, `A2-020`, `A2-022`, `A2-026`, `A2-029`, `A2-032`, `A2-034`, `A2-035`, `A2-037`, `A2-038`, `A2-040`, `A2-041`, `A2-042`, `A2-048`, `A2-050`, `A3-001`, `A3-002`, `A3-003`, `A3-007`, `A3-008`, `A3-010`, `A3-012`, `A3-013`, `A3-014`, `A3-016`, `A3-018`, `A3-021`, `A3-022`, `A3-025`, `A3-026`, `A3-030`, `A4-002`, `A4-003`, `A4-004`, `A4-005`, `A4-009`, `A4-011`, `A4-012`, `A4-013`, `A4-016`, `A4-017`, `A4-018`, `A4-019`, `A4-024`, `A4-030`, `A4-032`, `A4-035`, `A4-036`, `A4-038`, `A4-041`, `A4-043`, `A4-046`, `A5-001`, `A5-005`, `A5-006`, `A5-007`, `A5-008`, `A5-009`, `A5-011`, `A5-014`, `A6-001`, `A6-002`, `A6-005`, `A6-006`, `A6-008`, `A7-002`, `A7-005`, `A7-006`, `A7-008`, `A7-010`, `A7-014`, `A7-015`, `A7-017`, `A7-018`, `A7-019`, `A7-020`, `A7-023`, `A7-024`, `A7-025`, `A7-027`, `A7-029`, `A7-033`, `A7-034`, `A7-035`, `A7-036`, `A8-001`, `A8-002`, `A8-003`, `A8-004`, `A8-009`, `A8-012`, `A8-013`, `A8-014`, `A8-017`, `A8-018`, `A8-019`, `A8-021`, `A8-022` |
| `EC14_EVIDENCE_RECEIPT` | `A3-011`, `A4-002`, `A4-009`, `A4-030`, `A4-040`, `A6-007` |
| `EC15_EC16_EVIDENCE_RECEIPT` | `A3-004`, `A6-004` |
| `EC17_EVIDENCE_RECEIPT` | `A4-007`, `A4-040` |
| `EC25_BLOCKS_EVIDENCE_RECEIPT` | `A1-017`, `A2-017`, `A3-021`, `A7-005`, `A7-029` |
| `EC25_EVIDENCE_RECEIPT` | `A0-007`, `A1-017`, `A2-001`, `A2-002`, `A2-017`, `A2-025`, `A3-021`, `A4-003`, `A4-004`, `A4-007`, `A7-005`, `A7-029` |

## Not verified

- Evidence references are checked for existence, not for content, revision freshness or independence. The task and criteria accounting dates from the EC-03 checkpoint (`57e8bf769`).
- Changes since the previous checkpoint (R18): the accounting records that no earlier 151-task distribution exists.
- The 1073 evidence-debt rows belong to EC-14 and are not checked here.
- No independent assessment. EC-18 also needs EC-15, EC-16, EC-17 and EC-25.

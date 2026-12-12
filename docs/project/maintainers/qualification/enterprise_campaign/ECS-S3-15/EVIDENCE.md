# ECS-S3-15 Evidence-debt disposition closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, R14; V-DSP, V-AUD).
Status: derivation and checks complete. **Independent review: not done by this item and not claimed.** Acceptance still needs it.
The register was not changed by this item (`register_changed: false`).

## 1. What was done

`derive_disposition.py` reads two pinned copies of `register.jsonl`, applies the existing triage gate
(`scripts/qualification/ec_register_triage.py`, criterion C05) logic to each row, and writes
`disposition_table.jsonl` (one line per row), `delta.json` and `summary.json`. Nothing is rated, owned,
accepted or closed here; the gate already produced `lifecycle_state` and `triage_blockers`, and this item records
and verifies them.

Commands (run from the repository root, both exit 0):

- `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-15/derive_disposition.py` (write)
- `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-15/derive_disposition.py --check`
- `uv run python scripts/qualification/ec_register_triage.py --check` (register equals the gate result)

## 2. Pinned before and after

| | Commit | Register blob |
|---|---|---|
| before | `c44eadcab0401f22207a04e03b84702f0bd71a24` | `d6b46b9d837875cb5c90fce80ddf17446aebca67` |
| after | `b791a25aabc0bf62111cf157522d9cde20d311cb` (ECS-S3-14, PR 1647) | `19e3daa1a725a1bba72db558c9bbae8a7c13bc73` |

Why these: the specification names `development` at `c44eadcab` (2026-12-10) as its baseline, so "before" is the
register as it stood there (R14: "verified before, deterministic after"). "After" is this item's base commit; this item
adds no register change. Another goal edits the register in parallel (PR 1648); its changes are not in the pinned
"after", so the pinned delta cannot go red when they land. The check reads the pinned blobs with `git cat-file blob`
(and verifies that the blob is the register at its commit when that commit is present). The live register is checked
only against invariants (section 5).

## 3. Counts

| State | before | after |
|---|---|---|
| INGESTED | 878 | 875 |
| TRIAGED | 195 | 192 |
| CLOSED | 0 | 6 |
| total | 1073 | 1073 |

Rows with a recorded blocker (`triage_blockers`), identical before and after: AUDIT_NEED_UNDECIDED 482,
CLOSURE_CONDITION_TEMPLATE 825, IMPACT_UNKNOWN 489, SEVERITY_UNRATED 37, TRACK_UNCLASSIFIED 423. The 875 INGESTED rows alone:
AUDIT_NEED_UNDECIDED 480, CLOSURE_CONDITION_TEMPLATE 825, IMPACT_UNKNOWN 486, SEVERITY_UNRATED 36,
TRACK_UNCLASSIFIED 423; by number of blockers per row: 1 blocker 345, 2: 76, 3: 91, 4: 335, 5: 28.

Delta (`delta.json`): 1067 rows unchanged, 6 changed, all by earlier closures made by other items: 3 INGESTED->CLOSED
(EDER-F-0091, EDER-N-0001, EDER-N-0002) and 3 TRIAGED->CLOSED (EDER-F-0134, -0158, -0159). EDER-F-0091, -0134, -0158 and -0159
were closed in the AFS-W2-03 commit, EDER-N-0001 and EDER-N-0002 in the ECS-S5-39 commits. Only closure fields, `disposition`,
`lifecycle_state`, `independent_audit_ref` and `reviewed_by` changed (EDER-N rows also `canonical_refs`, `current_head_evidence`).

## 4. Disposition of 1073 rows

| Class | Rows | Meaning |
|---|---|---|
| TRIAGED | 192 | all six criteria hold (confirmed owner, rated severity, known impact, classified track, authored closure condition, decided audit need); 0 blockers; 133 of them need an independent audit |
| INGESTED_WITH_REASON | 875 | at least one criterion fails; each row's `reason` and `blockers_recorded` name it; recorded blockers equal the gate recomputed from the row |
| CLOSED_OUTSIDE_GATE | 6 | already CLOSED by other items; the gate only recomputes INGESTED/TRIAGED rows; no CLOSED row was changed |

The 878 rows with non-empty `triage_blockers` are the 875 INGESTED rows plus 3 CLOSED rows (EDER-F-0091, EDER-N-0001,
EDER-N-0002) that kept the gate output recorded before they were closed. Those blockers are not open blockers: the rows
are CLOSED, the gate does not touch them, and they stay as they are. The other 3 CLOSED rows have empty blockers.

The 486 INGESTED rows with IMPACT_UNKNOWN stay INGESTED: only the ARCH-FREEZE owner can classify the impact
(ECS-S3-14, `open_for_ecs_s3_15.json`, 489 UNKNOWN rows in total incl. 3 CLOSED rows). This item does not classify them.

Historical counts (rows 1073; id prefix F 239, D 786, X 44, N 4; `record_type` and `register_class` distributions) are
identical before and after (`delta.json`, `historical_counts_*`; the check fails otherwise).

## 5. Checks and negative controls

`--check` fails on: a row count other than 1073 or a missing id; TRIAGED with a missing criterion; INGESTED without a
reason or with a reason that differs from the gate; a changed historical count; stale or missing outputs; and, on the live
register, a missing original id, a duplicate id, a gated row whose state or recorded blockers disagree with the gate, or an
INGESTED row without blockers. A later change to a non-gated row or a legitimate closure does not fail it.
Test: `tests/unit/governance/test_ecs_s3_15_disposition.py` (negative controls for each case above).

## 6. Not the freeze counter

`scripts/qualification/eder_freeze_counters.py --check` exits 1 (1042 UNDISPOSED, 25 DEFERRED, 6 FIXED). It counts a row as
disposed for freeze only when it is CLOSED (FIXED), exception-accepted, SUPERSEDED/WITHDRAWN with evidence; and it also requires
PARTIAL to be established (6 of 1073 rows assessed). ECS-S3-15 asks something different: that each row has a recorded
disposition under the triage gate (TRIAGED, or INGESTED with a reason). A TRIAGED or INGESTED row is therefore
dispositioned here and still UNDISPOSED for the freeze. This item does not close, accept or decide those rows, does not
edit or weaken the counter, and the counter stays red.

## 7. Not proven

- The independent review (V-AUD) is open and belongs to a different agent.
- 875 rows remain INGESTED by design; resolving them needs owner, rating, impact, track, closure and audit decisions that
  are outside this item.

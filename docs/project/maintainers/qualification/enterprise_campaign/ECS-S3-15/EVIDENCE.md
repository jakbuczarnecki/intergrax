# ECS-S3-15 Evidence-debt disposition closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, R14; V-DSP, V-AUD).
Status: corrected after a FAIL verdict. **The second independent verdict is pending and is not claimed.**
Acceptance still needs it.

## 0. First verdict and this correction

The first independent verdict (`V_AUD_INDEPENDENT_VERIFICATION.md`, kept unchanged as the record) was **FAIL** on one
point: 45 of the 192 TRIAGED rows had a `closure_condition` text byte-identical to a register template text and only the
basis said "generic closure text". The gate checked only the basis prefix, so the first version of this item (which reused
the gate as its criterion) did not see it, and its sentence "authored closure condition holds for all TRIAGED rows" was an
overclaim. Other findings (F2 to F4): CLOSED rows were not checked for kept evidence, the INGESTED reason text was not
compared with the blockers, and historical fields did not cover `origin.kind` and `title`.

Decision applied (given by the coordinator, applying the specification as written): a closure condition equal to a template text is a template
whatever its basis says. Changes:

- Gate (`scripts/qualification/ec_register_triage.py`): `template_texts(rows)` takes the template texts from the register
  itself (the `closure_condition` of every row whose basis starts with `TEMPLATE`; the register has no generator or separate list
  for them). `triage_blockers` and `apply_gate` take them and report `CLOSURE_CONDITION_TEMPLATE` for any equal text. No list of ids.
- `register.jsonl`: only `lifecycle_state` and `triage_blockers` of affected rows, produced by the gate, nothing else
  (`closure_condition` and its basis are untouched; no closure condition was written). On this item's base blob 45 TRIAGED rows
  became INGESTED and 22 INGESTED rows gained the blocker `CLOSURE_CONDITION_TEMPLATE`. On current development 7 of
  those rows are CLOSED by other items and are not touched (the gate does not recompute CLOSED rows), so the committed
  register diff is 42 + 15 = 57 rows.
- Result by the item's own computation: **147 TRIAGED, 920 INGESTED, 6 CLOSED**, equal to the verifier's expected counts.
- The six TRIAGED rows with the "generic closure text" basis and a non-template text stay: EDER-F-0024 and EDER-F-0169 extend the
  accepted-limitation template with row-specific conditions (their text is not equal to the template), and EDER-F-0098, -0114,
  -0115, -0127 carry a "Fix merged after the PDC window ..." text that no `TEMPLATE` row uses, so it is not a register template.
  This is a text-equality test; it does not prove those texts are well authored (not proven).
- Added checks and negative controls: CLOSED rows keep `closure_evidence`, `reviewed_by` and `independent_audit_ref`; the
  INGESTED reason text must equal the text derived from the blockers; historical counts also cover `origin.kind` and a digest
  of all titles; template text under a relabelled basis must not be TRIAGED.
- Dependent live output: `ECS-S3-14` outputs were stale against the register (its own `--check` was red) and were regenerated
  by its own generator. `ECS-S3-11` and `ECS-S3-12` have no `--check`; `ECS-S3-11/derivation.jsonl` carries a copy of
  `lifecycle_state` and was already behind the register (other items' closures), so it is left as a point-in-time record;
  ECS-S3-12 outputs are unchanged. `ECS-S3-13/derive_audit_refs.py` fails on the current register
  (`audit_campaign` is `None` for a row), not shown to be caused by this diff (it was not run at development; not repaired, reported).

## 2. Pinned before and after

| | Commit | Register blob |
|---|---|---|
| before | `c44eadcab0401f22207a04e03b84702f0bd71a24` | `d6b46b9d837875cb5c90fce80ddf17446aebca67` |
| base | `b791a25aabc0bf62111cf157522d9cde20d311cb` (ECS-S3-14, PR 1647) | `19e3daa1a725a1bba72db558c9bbae8a7c13bc73` |
| after | the base blob with the corrected gate applied (computed, deterministic) | none (derived) |

Why these: the specification names `development` at `c44eadcab` (2026-12-10) as its baseline, so "before" is the
register as it stood there (R14: "verified before, deterministic after"). "After" is the base blob plus this item's own
change, which the corrected gate computes (only `lifecycle_state` and `triage_blockers`). Other goals edit the register in
parallel (the committed register on current development already holds 29 more CLOSED rows); their changes are not in the pinned
"after", so the pinned delta cannot go red when they land. The check reads the pinned blobs with `git cat-file blob`
(and verifies that the blob is the register at its commit when that commit is present). The live register is checked
only against invariants (section 5).

## 3. Counts

| State | before | after |
|---|---|---|
| INGESTED | 878 | 920 |
| TRIAGED | 195 | 147 |
| CLOSED | 0 | 6 |
| total | 1073 | 1073 |

Rows with a recorded blocker (`triage_blockers`), before: AUDIT_NEED_UNDECIDED 482,
CLOSURE_CONDITION_TEMPLATE 825, IMPACT_UNKNOWN 489, SEVERITY_UNRATED 37, TRACK_UNCLASSIFIED 423 (before); after
the correction CLOSURE_CONDITION_TEMPLATE is 892 (+67 = 45 rows moved to INGESTED + 22 INGESTED rows that gained it) and the
others are unchanged. The 920 INGESTED rows alone: AUDIT_NEED_UNDECIDED 480, CLOSURE_CONDITION_TEMPLATE 892,
IMPACT_UNKNOWN 486, SEVERITY_UNRATED 36, TRACK_UNCLASSIFIED 423; by number of blockers per row: 1 blocker 368, 2: 98, 3: 91,
4: 335, 5: 28.

Delta (`delta.json`): 73 rows changed, 1000 unchanged. 67 are this item's gate correction (45 TRIAGED->INGESTED, 22
INGESTED->INGESTED with a new blocker; `changes_by_this_item`). 6 are earlier closures made by other items: 3 INGESTED->CLOSED
(EDER-F-0091, EDER-N-0001, EDER-N-0002) and 3 TRIAGED->CLOSED (EDER-F-0134, -0158, -0159). EDER-F-0091, -0134, -0158 and -0159
were closed in the AFS-W2-03 commit, EDER-N-0001 and EDER-N-0002 in the ECS-S5-39 commits. Only closure fields, `disposition`,
`lifecycle_state`, `independent_audit_ref` and `reviewed_by` changed (EDER-N rows also `canonical_refs`, `current_head_evidence`).

## 4. Disposition of 1073 rows

| Class | Rows | Meaning |
|---|---|---|
| TRIAGED | 147 | all six criteria hold (confirmed owner, rated severity, known impact, classified track, closure condition that is not a template by basis and not equal to a register template text, decided audit need); 0 blockers; 94 of them need an independent audit |
| INGESTED_WITH_REASON | 920 | at least one criterion fails; each row's `reason` and `blockers_recorded` name it; recorded blockers equal the gate recomputed from the row |
| CLOSED_OUTSIDE_GATE | 6 | already CLOSED by other items; the gate only recomputes INGESTED/TRIAGED rows; no CLOSED row was changed |

Rows with non-empty `triage_blockers` are the 920 INGESTED rows plus 3 CLOSED rows (EDER-F-0091, EDER-N-0001,
EDER-N-0002) that kept the gate output recorded before they were closed. Those blockers are not open blockers: the rows
are CLOSED, the gate does not touch them, and they stay as they are. The other 3 CLOSED rows have empty blockers.

The 486 INGESTED rows with IMPACT_UNKNOWN stay INGESTED: only the ARCH-FREEZE owner can classify the impact
(ECS-S3-14, `open_for_ecs_s3_15.json`, 489 UNKNOWN rows in total incl. 3 CLOSED rows). This item does not classify them.

Historical counts (rows 1073; id prefix F 239, D 786, X 44, N 4; `record_type` and `register_class` distributions) are
identical before and after, and so are `origin.kind` and the titles (`delta.json`, `historical_counts_*`; the check fails otherwise).

## 5. Checks and negative controls

`--check` fails on: a row count other than 1073 or a missing id; TRIAGED with a missing criterion; INGESTED without a
reason or with a reason that differs from the gate; a changed historical count; stale or missing outputs; and, on the live
register, a missing original id, a duplicate id, a gated row whose state or recorded blockers disagree with the gate, or an
INGESTED row without blockers. It also fails when a CLOSED row loses `closure_evidence`, `reviewed_by` or `independent_audit_ref`, when an INGESTED reason text differs from the blockers, and when `origin.kind` or a title changes. A later change to a non-gated row or a legitimate closure does not fail it.
Tests: `tests/unit/governance/test_ecs_s3_15_disposition.py` (a negative control for each case above, including template text under a relabelled basis) and `tests/unit/qualification/test_ec_register_triage.py` (gate rule).

## 6. Not the freeze counter

`scripts/qualification/eder_freeze_counters.py --check` exits 1 (on the current register: 1013 UNDISPOSED, 25 DEFERRED, 35 FIXED). It counts a row as
disposed for freeze only when it is CLOSED (FIXED), exception-accepted, SUPERSEDED/WITHDRAWN with evidence; and it also requires
PARTIAL to be established (35 of 1073 rows assessed). ECS-S3-15 asks something different: that each row has a recorded
disposition under the triage gate (TRIAGED, or INGESTED with a reason). A TRIAGED or INGESTED row is therefore
dispositioned here and still UNDISPOSED for the freeze. This item does not close, accept or decide those rows, does not
edit or weaken the counter, and the counter stays red.

## 7. Not proven

- The "before" register is already after the earlier EC-14 gate run, so the delta shows no move from all-INGESTED to 195 TRIAGED.
- The second independent verdict is pending.
- 920 rows remain INGESTED by design; resolving them needs owner, rating, impact, track, closure and audit decisions that
  are outside this item.

# ECS-S3-15 Evidence-debt disposition closure

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, R14; V-DSP, V-AUD).
Status: corrected after two FAIL verdicts. Verdict records (each file is kept unchanged and carries its own result and reviewed revision): verdict 1 FAIL (`V_AUD_INDEPENDENT_VERIFICATION.md`), verdict 2 FAIL (`V_AUD_INDEPENDENT_VERIFICATION_2.md`), verdict 3 PASS on `d40339827aab8cc7da1346975e0eafba3917759b` (`V_AUD_INDEPENDENT_VERIFICATION_3.md`). Verdict 3 was written by the same reviewer session as verdict 2, so it is not relied on alone: a fresh independent reviewer judges the corrected revision in a separate verdict file that carries its own result and bound revision. This file states no result for that review.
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
  (`closure_condition` and its basis are untouched; no closure condition was written). On this item's base blob 49 TRIAGED rows
  became INGESTED (45 from the first correction, 4 from the second, below) and 22 INGESTED rows gained the blocker
  `CLOSURE_CONDITION_TEMPLATE`: 71 rows. On current development 10 of those 71 rows are CLOSED by other items (3 of the 45,
  7 of the 22) and are not touched (the gate does not recompute CLOSED rows), so the committed register changes 61 rows
  relative to development before this item (the first correction changed 57 of them, the second 4 more).
- Result by the item's own computation on the pinned base: **143 TRIAGED, 924 INGESTED, 6 CLOSED**. The live register
  on development plus this item reads **127 TRIAGED, 911 INGESTED, 35 CLOSED**. Both are correct; see N5 below.
- Second verdict (`V_AUD_INDEPENDENT_VERIFICATION_2.md`, kept unchanged, FAIL) and its corrections:
  - N1: EDER-F-0098, -0114, -0115, -0127 share one CODE_FIX sentence ("Fix merged after the PDC window under a ticket; negative
    tests + regression pass; independent audit at the exact SHA preserved; consistency check green.") that names nothing
    row-specific. I checked the four rows: each has a row-specific recommendation (what to fix) but no row-specific closure
    criterion in the register or the cited records, and I invented none. The sentence is now registered in the gate
    (`REGISTERED_TEMPLATES`) as the CODE_FIX template, so the four are INGESTED with `CLOSURE_CONDITION_TEMPLATE`. Missing
    input: a row-authored closure condition (acceptance test) from the row owner.
  - Last search of the remaining TRIAGED rows for shared closure sentences (exact text, then sentence level). Shared: (a) the
    CODE_FIX sentence above, 4 rows, decision INGESTED (N1); (b) the accepted-limitation template sentence, EDER-F-0024 and
    EDER-F-0169, decision stay TRIAGED, because each continues with a different, row-specific AND clause (FRZ-PRD decisions
    A3-025/A7-019 and PT-D10 for -0024; re-executed TENANT-X/COMPAT-X counters PT-Q06/PT-Q07 for -0169); (c) the suffix
    "independent audit at wave head" in EDER-F-0118, -0126, -0144, -0145, decision stay TRIAGED, because each row's condition
    also names its own negative tests and facts. No other sentence of 25 or more characters is shared among TRIAGED rows.
  - N2: template detection ignores whitespace and letter case.
  - F2/N4: `--check` now checks CLOSED rows on the live register; a placeholder (TBD, n/a, "-", no letter or digit) is no
    closure condition and gives `CLOSURE_CONDITION_TEMPLATE`.
  - N3: the figure is 10, as shown above. M12: historical counts now also cover a digest of the whole `origin` object.
  - N5: the S3-14 outputs count the live register (907/131/35 before this correction, now 911/127/35 with it; S3-14 and
    S3-15 `--check` use it); the S3-15 outputs count the pinned base with the gate applied (924/143/6). They differ because
    35 versus 6 rows are CLOSED: development closed 29 more rows after the base, and the pinned "after" is deliberately
    independent of them.
  - F5: the claim is now "not a template by basis, not equal (ignoring whitespace and case) to a register or registered
    template text, not a placeholder". It is not a proof that every TRIAGED closure condition is well authored.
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
| INGESTED | 878 | 924 |
| TRIAGED | 195 | 143 |
| CLOSED | 0 | 6 |
| total | 1073 | 1073 |

Rows with a recorded blocker (`triage_blockers`), before: AUDIT_NEED_UNDECIDED 482,
CLOSURE_CONDITION_TEMPLATE 825, IMPACT_UNKNOWN 489, SEVERITY_UNRATED 37, TRACK_UNCLASSIFIED 423 (before); after
the correction CLOSURE_CONDITION_TEMPLATE is 896 (+71 = 49 rows moved to INGESTED + 22 INGESTED rows that gained it) and the
others are unchanged. The 924 INGESTED rows alone: AUDIT_NEED_UNDECIDED 480, CLOSURE_CONDITION_TEMPLATE 896,
IMPACT_UNKNOWN 486, SEVERITY_UNRATED 36, TRACK_UNCLASSIFIED 423; by number of blockers per row: 1 blocker 372, 2: 98, 3: 91,
4: 335, 5: 28.

Delta (`delta.json`): 77 rows changed, 996 unchanged. 71 are this item's gate correction (49 TRIAGED->INGESTED, 22
INGESTED->INGESTED with a new blocker; `changes_by_this_item`). 6 are earlier closures made by other items: 3 INGESTED->CLOSED
(EDER-F-0091, EDER-N-0001, EDER-N-0002) and 3 TRIAGED->CLOSED (EDER-F-0134, -0158, -0159). EDER-F-0091, -0134, -0158 and -0159
were closed in the AFS-W2-03 commit, EDER-N-0001 and EDER-N-0002 in the ECS-S5-39 commits. Only closure fields, `disposition`,
`lifecycle_state`, `independent_audit_ref` and `reviewed_by` changed (EDER-N rows also `canonical_refs`, `current_head_evidence`).

## 4. Disposition of 1073 rows

| Class | Rows | Meaning |
|---|---|---|
| TRIAGED | 143 | all six criteria hold (confirmed owner, rated severity, known impact, classified track, closure condition that is not a template by basis and not equal to a register template text, decided audit need); 0 blockers; 90 of them need an independent audit |
| INGESTED_WITH_REASON | 924 | at least one criterion fails; each row's `reason` and `blockers_recorded` name it; recorded blockers equal the gate recomputed from the row |
| CLOSED_OUTSIDE_GATE | 6 | already CLOSED by other items; the gate only recomputes INGESTED/TRIAGED rows; no CLOSED row was changed |

Rows with non-empty `triage_blockers` are the 924 INGESTED rows plus 3 CLOSED rows (EDER-F-0091, EDER-N-0001,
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
- Acceptance is read from the verdict files, each against its own bound revision; this document claims none of them.
- 924 rows remain INGESTED by design; resolving them needs owner, rating, impact, track, closure and audit decisions that
  are outside this item.

## 8. Later corrections (after verdict 3)

- N6: closure texts are compared after removing trailing punctuation, so `tbd.` is a placeholder and a template without its
  final period is still a template. Limit (kept, stated): the comparison is exact after normalisation; a template with one
  changed word is not detected, and no fuzzy matching is attempted.
- The live CLOSED-row check also requires `closed_at_sha` and `closed_by`, because `register_schema.json` requires
  `closure_evidence`, `closed_at_sha`, `closed_by` and `reviewed_by` for CLOSED. All 35 live CLOSED rows already hold them; no row fails
  and none was edited.
- No row changes state because of these two corrections: the gate check, the pinned outputs and the ECS-S3-14 check are
  unchanged after them, and the register was not rewritten. Counts stay pinned 143 / 924 / 6 and live 127 / 911 / 35.

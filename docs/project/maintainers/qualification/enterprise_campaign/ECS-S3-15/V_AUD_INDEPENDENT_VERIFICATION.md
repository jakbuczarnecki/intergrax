# ECS-S3-15 V-AUD independent verification

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, requirement R14; contract C-AUD; evidence V-AUD).

Subject revision: `ec8993ec2eb5a22519bf1abb1588db53e753b40b` (PR 1653, branch `ecs-s3-15-disposition-closure`); HEAD matched at start.
Independence: a separate sub-agent of the same orchestrating host session. It had no part in producing the work and edited no producer file and not the register. It shares the host session and the repository with the producer, so this is not an independence of organisation or model.
Binding text used for the six criteria (not the gate): `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` section "Evidence-debt rows (C05)" and `enterprise_debt_register/README.md` section 5 state table.

## Verdict

| # | Point | Verdict |
|---|---|---|
| 1 | Every row dispositioned; six TRIAGED criteria; INGESTED reasons | FAIL (scoped: 45 of 192 TRIAGED rows) |
| 2 | Delta exact, reproducible; "before" justified | PASS (with a stated limit) |
| 3 | Historical counts unchanged | PASS |
| 4 | CLOSED rows have resolving evidence; treatment stated correctly | PASS |
| 5 | Negative controls fail on the defects they name | PASS (scoped: coverage gaps listed) |
| 6 | EVIDENCE.md overclaims | FAIL (one overclaim; freeze-counter and unknown-impact statements are accurate) |
| | **Overall** | **FAIL** |

The overall FAIL rests on point 1 (and its echo in point 6). Everything else the producer states checks out. The item cannot be accepted until the 45 rows are settled by the register owner (see Findings).

## Method

Throwaway scripts under `.tmp/vaud/` (not committed): `verify.py`, `v2.py`, `seed.py`. `verify.py` and `v2.py` do not import the producer's script or `ec_register_triage.py`; they read `register.jsonl` extracted with `git show <rev>:<path>` at the two claimed revisions (`before.jsonl`, `after.jsonl`) and the committed `disposition_table.jsonl`. Only `seed.py` imports the producer's module, because it tests the producer's checks.

Own derivation of the six criteria, from the binding text: (1) `owner_status == CONFIRMED`; (2) `severity` not `UNRATED`; (3) `frz_arch_freeze_impact` not `UNKNOWN`; (4) `next_track` not `UNCLASSIFIED`; (5) `closure_condition` present and not a template (judged by basis prefix `TEMPLATE` and, as a second test, by the text itself); (6) `needs_independent_audit` is `yes` or `no`.

## Commands and results

- `git fetch origin ecs-s3-15-disposition-closure`; `git switch -C ecs-s3-15-verdict FETCH_HEAD`; `git rev-parse HEAD` = subject revision.
- `git rev-parse c44eadcab:<register>` = `d6b46b9d...`, `b791a25aa:<register>` = `19e3daa1...`, equal to the pinned blobs; `HEAD:<register>` = `19e3daa1...` (the live register equals "after").
- `python .tmp/vaud/verify.py`, `python .tmp/vaud/v2.py`, `python .tmp/vaud/seed.py` (read only).
- `uv run pytest tests/unit/governance/test_ecs_s3_15_disposition.py -q`: 8 passed (run once).
- `derive_disposition.py --output-dir` run twice into `.tmp/`: both outputs sha256-equal to each other and to the three committed files (`delta.json` `7be6e644...`, `summary.json` `cf7fd330...`, `disposition_table.jsonl` `f4764454...`).
- `uv run python scripts/qualification/eder_freeze_counters.py --check`: exit 1; 1042 UNDISPOSED, 25 DEFERRED, 6 FIXED.

## Point 1: dispositions and the six criteria

Counts (own derivation): 1073 rows, 1073 unique ids, table ids equal register ids. After: 192 TRIAGED, 875 INGESTED, 6 CLOSED.

- Mechanical check: all 875 INGESTED rows fail at least one of my six tests, and the set of failed criteria equals both the row's `triage_blockers` and the table's `blockers_recorded`. The 11 distinct reason strings map one to one to the failed criteria (every failed criterion is named; none is invented). 0 mismatches.
- Mechanical check: all 192 TRIAGED rows pass tests 1-4 and 6 and have a non-`TEMPLATE` basis. Each has a reopen condition. 133 of them have audit need `yes`.
- All 6 CLOSED rows are in `CLOSED_OUTSIDE_GATE`, none in the gate.
- **Finding F1 (FAIL, severity MEDIUM, register data plus gate rule).** Criterion 5 asks for "non-template closure conditions". The gate (`ec_register_triage.triage_blockers`) tests only whether `closure_condition_basis` starts with `TEMPLATE`. 45 of the 192 TRIAGED rows have a `closure_condition` text that is byte-identical to one of the five `TEMPLATE_BY_TRACK` texts and carry the basis `WP12_MASTER_ROWS:WP-6/rows.jsonl:<n> (generic closure text)` instead. By the text, these rows hold a template closure condition. They are: 31 `DOC_PATCH`, 13 `VERIFY_TEST`, 1 `DECISION`; impact 18 BLOCKS, 11 CONDITIONS, 16 NONE; 39 of them audit need `yes`. Examples: EDER-F-0009, -0011, -0012 ... EDER-F-0161, -0164, -0222. Six further TRIAGED rows carry the "generic closure text" basis with text that is not a template text; those are not flagged. If the basis relabel is accepted as authoring, criterion 5 is empty for the 45; if the text is what counts, the 45 are INGESTED and TRIAGED is 147, INGESTED 920. The producer neither noticed nor disclosed this, because it reuses the gate's own function as the criterion (`disposition_table.jsonl` `criteria_met` is the gate recomputed, so it cannot disagree with the gate). The ECS-S3-15 task asks for an independent re-derivation; this one disagrees on 45 rows. The verifier does not decide the register's meaning of "template"; it reports that the stated binding text and the register data disagree.

## Point 2: delta and "before"

- Own diff of the two blobs: 1067 rows identical, 6 changed (EDER-F-0091 INGESTED to CLOSED; EDER-F-0134, -0158, -0159 TRIAGED to CLOSED; EDER-N-0001, -0002 INGESTED to CLOSED), with the same changed fields as `delta.json`. State counts before 878 INGESTED / 195 TRIAGED, after 875 / 192 / 6 CLOSED. Blocker counts per type (all rows): identical before and after (825, 489, 482, 423, 37); for the 875 INGESTED rows: 825, 486, 480, 423, 36; blockers per row 1:345, 2:76, 3:91, 4:335, 5:28. All match EVIDENCE.md. 878 rows with a non-empty `triage_blockers` = 875 INGESTED + 3 CLOSED (F-0091, N-0001, N-0002), as stated.
- Reproducible: two independent runs and the committed files are sha256-identical; `--check` passes on pinned blobs and fails on a tampered `delta.json` ("missing or stale").
- "Before" `c44eadcab` (2026-12-10) is the specification baseline (spec line 6), is an ancestor of "after", and the only register changes between them are the six closures (AFS-W2-03 commit `a402a40c5` for F-0091/-0134/-0158/-0159; ECS-S5-39 commits `8e1aa6875`, `56eaa3275` for N-0001/-0002). Justified.
- Limit: the "before" register is already post EC-14 gate (195 TRIAGED, as the README D1 line records). The delta therefore shows only the six closures; it does not show the earlier move from all-INGESTED to 195 TRIAGED. EVIDENCE.md describes the pins correctly and does not claim otherwise. The delta against the spec baseline is exact; it is not a delta of the triage step itself. The statement about a parallel PR 1648 was not verifiable here; the live register equals "after" at the subject revision, so it does not affect the pinned result.

## Point 3: historical counts

Rows 1073, id prefixes F 239 / D 786 / X 44 / N 4, `record_type` and `register_class` distributions: equal before and after in my own count. The producer pins only `record_type`, `register_class` and the prefix; other historical fields (for example `origin.kind`, `title`) are not covered (see point 5).

## Point 4: CLOSED rows

All six have `closed_at_sha`, `closed_by`, `reviewed_by`, `closure_evidence` and an `independent_audit_ref` of the form `<path>@<sha>`. Every `closed_at_sha` and every `<path>@<sha>` is an existing commit that is an ancestor of HEAD, and `git cat-file -e <sha>:<path>` succeeds for each file (also present at HEAD). The audits are V-AUD files that name the finding: ECS-S5-19 (EQOA-A3-011 CONFIRMED), ECS-S5-20 (EQOA-A4-025 CONFIRMED_SCOPED, EQOA-A5-002 CONFIRMED), ECS-S5-15 (EQOA-A5-003 CONFIRMED_SCOPED, blocker cleared), ECS-S5-39 (N-0001 and N-0002 MET). Treatment is stated correctly: they are `CLOSED_OUTSIDE_GATE`, the gate does not recompute CLOSED rows, 3 rows (F-0091, N-0001, N-0002) keep the pre-closure `triage_blockers` (IMPACT_UNKNOWN; plus AUDIT_NEED_UNDECIDED, SEVERITY_UNRATED for N-0001/N-0002) which are stale, not open blockers; F-0134/-0158/-0159 have empty blockers. Limit: the verifier checked that the cited audit files exist and name the finding; it did not redo those closures.

## Point 5: negative controls

The test file passes (8 passed). Own seeded defects, run through the producer's `table_rows`, `violations` and `live_violations` on mutated in-memory copies of the "after" rows (`.tmp/vaud/seed.py`), plus a tampered output file:

| Seeded defect | Detected |
|---|---|
| S2 INGESTED row with `triage_blockers` emptied | yes (2 violations) |
| S3 unknown-impact row promoted to TRIAGED | yes |
| S7 row dropped | yes |
| S8 duplicate `reg_id` | yes (id mismatch; live check also) |
| tampered `delta.json` (`rows_changed` 6 to 5) in a copy | yes (`--check` exit 1) |
| S1 template-text row relabelled with a non-`TEMPLATE` basis and promoted | **no** (0 violations; this is F1 in miniature) |
| S4 CLOSED row with `closure_evidence`, `reviewed_by`, audit ref removed | **no** (CLOSED rows are not checked at all) |
| S5 INGESTED row whose `reason` text is replaced by unrelated text, blockers unchanged | **no** (reason text is not compared to the blockers) |
| S6 `origin.kind` and `title` of a row changed | **no** (historical counts cover only prefix, `record_type`, `register_class`) |

The six named controls do fail on the defects they name. The in-test controls for "TRIAGED with a missing criterion" and "INGESTED without a reason" mutate the table directly (not the register), so they test the validator, not the derivation; acceptable but weaker. Coverage gaps S1, S4, S5, S6 are findings F2-F4 below; none turns the item red by itself.

## Point 6: overclaims in EVIDENCE.md

- Freeze counter: accurate. The counter exits 1 with 1042 UNDISPOSED, 25 DEFERRED, 6 FIXED and `partial: NOT_ESTABLISHED` (6 of 1073 assessed), as written; the file does not edit or weaken it and does not say TRIAGED or INGESTED means freeze-disposed. Accurate.
- Unknown impact: accurate. 486 INGESTED rows plus 3 CLOSED = 489 UNKNOWN rows; none is moved to TRIAGED or to an exception; the claim "only the ARCH-FREEZE owner can classify" is taken from ECS-S3-14, which says the same. (The ECS-S3-14 file counts 484 undisposed with unknown impact, a different population, not a contradiction.)
- **Overclaim (F1 echo):** section 4 says TRIAGED means "all six criteria hold (... authored closure condition ...)" and the header says "derivation and checks complete". For 45 TRIAGED rows the closure condition is, by text, a template. The producer's check cannot see this.
- The header correctly says the independent review is not done by the producer; this file is that review.

## Findings

| # | Severity | Finding |
|---|---|---|
| F1 | MEDIUM | 45 TRIAGED rows have a closure condition text identical to a `TEMPLATE_BY_TRACK` text under a relabelled basis ("generic closure text"); criterion 5 holds only by the gate's basis-prefix test. The register owner must decide: re-basis them as template (they become INGESTED with `CLOSURE_CONDITION_TEMPLATE`; TRIAGED 147, INGESTED 920) or record that the generic text counts as authored. The producer's disposition and counts are correct under the gate, not under the plain reading of "non-template". The list was computed in `.tmp/vaud/` and is reproducible with a text-equality test against the five template texts. |
| F2 | LOW | `violations` and `--check` do not check CLOSED rows (no test that closure evidence, reviewer and audit ref remain). |
| F3 | LOW | The INGESTED `reason` text is not compared with the blockers; a wrong reason with the right blockers passes. |
| F4 | LOW | Historical counts cover three keys only. |

## Limits

Independence is not of organisation or model (same host session). The verifier did not re-derive the severity, impact, track or audit-need values themselves (they are inputs from ECS-S3-11 to S3-14), did not redo the six closures, and did not read the ECS-S3-14 derivation. The seeded defects were run in memory and in `.tmp/` copies; nothing in the register or the producer's files was changed. The register meaning of "template" is a register-owner decision and is not made here. The first pytest invocation with `-p no:cacheprovider` failed for an unrelated option error (`cache_dir`) and was repeated without it; the one reported run is the second.

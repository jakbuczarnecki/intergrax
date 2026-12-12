# ECS-S3-15 V-AUD independent verification, fourth verdict

Revision reviewed: `f55c0bc862dcbc253b3169ca97e31228dcbdf14c` (PR 1653, branch `ecs-s3-15-disposition-closure`).
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, item ECS-S3-15, section 1.8, contracts C-DSP, C-DOC, C-AUD, stage S3.

The commit that adds this file changes nothing else. Proof (after the commit, must print only this path):
`git diff --name-only f55c0bc862dcbc253b3169ca97e31228dcbdf14c HEAD`

## Independence and its limits

A fresh AI agent session; it wrote neither the work nor verdicts 1 to 3 and did not read them before forming its own view (own scripts under `.tmp/v4/`, not committed). Limits: same repository, same model family and same orchestrating setup as the producer, so this is not independence of organisation or model. Verdict 3 was opened only after my own opinion was formed (section "Comparison").

## Verdict: PASS (four LOW findings, none blocking)

| Clause | Result |
|---|---|
| 1073/1073 rows dispositioned, none missing, none double | PASS: 1073 rows, 1073 unique ids in the live register and in `disposition_table.jsonl` |
| TRIAGED only when all six criteria hold, else INGESTED with reason | PASS: my own recomputation (owner CONFIRMED, severity rated, impact not UNKNOWN, track classified, closure text not a template by basis nor equal to a register or registered template text, audit need yes/no) over all 1038 INGESTED/TRIAGED rows: 0 differences in state and 0 in recorded blockers |
| Delta reproducible | PASS: `derive_disposition.py --check` exit 0 (pinned blobs, 143 TRIAGED / 924 INGESTED / 6 CLOSED) |
| Delta independently reviewed | PASS (this record, bound to the revision above; limits above) |
| Historical counts unchanged | PASS: `--check` covers row count, id prefixes, record_type, register_class, origin.kind, titles |
| C-DOC (no unsupported claim, counts recomputed) | PASS, see EVIDENCE.md section below |
| C-AUD (bound to exact revision, severity on findings) | PASS for this record |

## Commands (exit codes)

| Command | Exit |
|---|---|
| `git fetch origin ecs-s3-15-disposition-closure`; `git switch -C verify-s3-15-v4 FETCH_HEAD`; `git rev-parse HEAD` = f55c0bc86... | 0 |
| `uv run pytest` once: `tests/unit/governance/test_ecs_s3_15_disposition.py`, `tests/unit/qualification/test_ec_register_triage.py`, `tests/unit/governance/test_ecs_s3_14_exceptions.py`, `tests/unit/governance/test_eder_freeze_counters.py` | 0 (62 passed) |
| same run with `tests/unit/governance/test_check_enterprise_debt_register.py` instead of the freeze-counter test | 0 (59 passed) |
| `uv run python scripts/qualification/ec_register_triage.py --check` | 0 (127 TRIAGED, 911 INGESTED, 35 CLOSED) |
| `uv run python docs/.../ECS-S3-15/derive_disposition.py --check` | 0 (OK) |
| `uv run python docs/.../ECS-S3-14/derive_impact_exceptions.py --check` | 0 (OK) |
| `uv run python scripts/qualification/eder_freeze_counters.py --check` | 1 (1013 UNDISPOSED, 25 DEFERRED, 35 FIXED; as EVIDENCE section 6 states) |
| `ec_register_triage.py --check` on the register of the clean merge of current `origin/development` and this head (`git merge-tree`, tree 22340be1a) | 0 (63 CLOSED, 895 INGESTED, 115 TRIAGED) |

Note: the brief and this record's "four test files" are those of verdict 3 (the two named in EVIDENCE.md plus the S3-14 and freeze-counter tests); EVIDENCE.md itself names only two.

## 1. Acceptance clauses

All clauses PASS at this revision (table above). Not claimed: that every TRIAGED closure condition is well authored; the gate rule is the item's own criterion and it holds.

## 2. Register: recomputation and own sample

- Recomputed states and blockers on every INGESTED/TRIAGED row: 0 mismatches. CLOSED rows: all 35 hold `closure_evidence`, `closed_at_sha`, `closed_by`, `reviewed_by`, `independent_audit_ref`.
- TRIAGED (127): all `owner_status` CONFIRMED and all `owner_ref` in the 55-id owner vocabulary; no severity UNRATED; impact BLOCKS 64, CONDITIONS 41, NONE 22; every row has a reopen condition (DEFAULT_POLICY); closure basis `WP12_MASTER_ROWS` on all 127; no two TRIAGED rows share a closure text; shared sentences only in EDER-F-0024/-0169 (template-derived accepted-limitation prefix, each followed by a different row-specific AND clause) and EDER-F-0118/-0126/-0144/-0145 (tail "independent audit at wave head", each with its own facts). Similarity search of all 127 texts against the six template texts: no near copy (best ratio 0.62, EDER-F-0169, the prefix case above); no zero-width or no-break characters.
- Stratified sample: 17 TRIAGED rows across all six tracks (up to 3 per track, 2 for ACCEPTED_LIMITATION, seed 415), plus 8 TRIAGED-to-INGESTED rows and 8 random INGESTED rows (33 rows read in all), judged against title and recommendation. TRIAGED draw: EDER-F-0155, -0106, -0123, -0105, -0117, -0219, -0047, -0025, -0072, -0024, -0151, -0120, -0126, -0112, -0124, -0192, -0171. All name a row-specific acceptance fact or artefact, an owner in the vocabulary and a rated severity. Doubtful: EDER-F-0025 ("As EQOA-A2-001." is a pointer to another finding, not a criterion in the row) and EDER-F-0117 (closure waits on an Operator input, which is a legitimate condition but not yet met). Terse but row-specific: EDER-F-0004, -0010, -0017, -0018, -0038, -0053, -0058, -0063, -0069, -0071, -0077, -0123, -0138, -0156, -0235 (16 texts under 60 characters or pointers in all). I judge them authored, not template; see F2.
- INGESTED sample (8 random rows and 8 of the 46 TRIAGED-to-INGESTED rows read; the 61 changed rows by group: 46 TRIAGED to INGESTED, 11 and 4 INGESTED rows gaining a blocker, all with `CLOSURE_CONDITION_TEMPLATE` under a `WP12_MASTER_ROWS` basis): the blocker is deserved in every case read (owner-patch, bounded-verification and CODE_FIX sentences are generic).
- Four CODE_FIX rows (EDER-F-0098, -0114, -0115, -0127) are INGESTED with `CLOSURE_CONDITION_TEMPLATE` as EVIDENCE states.
- Six closed rows: EDER-F-0091, -0134, -0158, -0159, EDER-N-0001, -0002 CLOSED; the three with retained blockers are EDER-F-0091, EDER-N-0001, EDER-N-0002, as stated.

## 3. Diff

Against the merge-base with development (`f26e37470`, the last development state this branch merged): the register has 61 changed rows, only keys `lifecycle_state` and `triage_blockers` (46 TRIAGED to INGESTED, 15 INGESTED with a new blocker), 1073 rows, same ids, same order. The 16 files in `git diff --name-status f26e37470 HEAD` are all intended: ECS-S3-14 outputs (3, regenerated), ECS-S3-15 records and outputs (8 incl. the three earlier verdicts), debt-register README (one sentence) and `register.jsonl`, gate script, two test files. A two-dot diff to the current development tip shows 28 further CLOSED rows only because development moved on (AFS-W2-03 closures); the three-way merge is clean (`git merge-tree` exit 0) and the gate passes on the merged register. The PR is `MERGEABLE`.

## 4. Gate mutation results (temporary copies under `.tmp/v4/`, gate `render` plus `live_violations` plus `check_enterprise_debt_register.py`)

Rejected (INGESTED or schema red): exact template text under a foreign basis; template with trailing `..`; `--`; `YES` audit need; unknown owner_ref, severity, impact, track values (schema check exit 1, not the gate); state typos and junk CLOSED fields (schema exit 1).

Bypasses that work (TRIAGED, gate and S3-15 live check green, schema check also green unless noted):
1. Template text plus one added word or sentence ("... Done."), or one word changed.
2. Template with a zero-width space inside.
3. A two-character or one-digit closure text ("ok", "1") under a non-TEMPLATE basis.
4. `owner_status=CONFIRMED` with `owner_ref=null` (gate and schema both accept).
5. Invalid enum values for severity, impact, track pass the gate (the separate schema check rejects them).
6. A CLOSED row passes the S3-15 live check with any truthy placeholder evidence (the schema check rejected my junk values).
Current rows using any bypass: none (checks in section 2; owner_ref complete and in the vocabulary; no zero-width characters; no near-template text; shortest texts judged above).

## 5. EVIDENCE.md and PR body

Checked true at this head: counts 143/924/6 (pinned) and 127/911/35 (live); 49/22/71 and 10 of 71 CLOSED elsewhere (61 changed rows against the merge-base); blocker totals (896 on the pinned base, 886 live); 6 closed rows and their blockers; the four CODE_FIX rows; freeze counter exit 1 with 1013/25/35; TRIAGED needing audit (pinned 90, live 83 are different bases and EVIDENCE states the pinned one); verdict 3 reviewer statement (not verifiable by me, and EVIDENCE states it is not relied on). PR body matches (192/875/6 before correction, 195/878 baseline). No contradiction with committed files found. EVIDENCE.md names two test files only (F4).

## Findings

| # | Severity | Finding | Blocks |
|---|---|---|---|
| F1 | LOW | Gate hardening gaps, no current row uses them: texts with an added or changed word, zero-width character, 1 to 2 character text, `owner_ref` null with CONFIRMED (also accepted by the schema). Smallest repair: require owner_ref in the vocabulary, minimum length and a letter-count bound, strip zero-width characters in `normalize_text`, optional similarity bound against templates. | No |
| F2 | LOW | Weak but row-specific closure texts: EDER-F-0025 ("As EQOA-A2-001."), EDER-F-0138 ("Status line patched."), EDER-F-0077 ("Basis statement published."), EDER-F-0004, -0010. They name no verifiable artefact; row owners should restate them. Not template, so TRIAGED stands. | No |
| F3 | LOW | All 127 TRIAGED rows carry an impact class whose `frz_impact_basis` says the owner and ARCH-FREEZE owner have not confirmed it. The README rule (impact not UNKNOWN) is met, so TRIAGED is deserved under it; the class is a derived one and may still change. Also `README.md` line 39 ("no row may be moved past INGESTED" until vocabulary) predates the DP-47 confirmation in the same file. | No |
| F4 | LOW | ECS-S3-14 outputs count the live register, so they are already stale against development (re-render on the development tree differs) and will be stale after this merge (differ on the merged tree); the `--check` is green only at this head. Pre-existing pattern, not introduced here. EVIDENCE.md names two test files; verdict-3 run set is four. Smallest repair: pin the S3-14 outputs as S3-15 does, or regenerate at merge. | No |

Blocking reasoning: the acceptance is the disposition of the 1073 rows now, reproducibly and independently; every disposition equals my derivation and every sampled TRIAGED row has a row-specific closure condition. The findings concern future inputs or wording.

## Comparison with verdict 3

Agree: PASS, same counts, N6/N7 residue (one-word variants, hard-coded CODE_FIX template), terse rows. Differ or add: verdict 3 judged N6 not fixed for trailing punctuation; it is fixed now (`tbd.`, template without final period rejected), but one-word and added-word variants and zero-width characters still pass (F1). I add F1 items 3 and 4, F3 (unconfirmed impact bases) and F4 (S3-14 staleness against development and the merged tree), and I list EDER-F-0025 as the weakest text where verdict 3 named EDER-F-0145 (I judge -0145 row-specific). Verdict 3's four test files ran green for me as well.

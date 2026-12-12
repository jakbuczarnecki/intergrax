# ECS-S3-15 V-AUD independent verification, second verdict

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, requirement R14; contracts C-DSP, C-AUD; evidence V-DSP, V-AUD).

Subject revision: `1ebdf03dd93e802fb307bcf5be0a8b7db7d8e9ea` (PR 1653, branch `ecs-s3-15-disposition-closure`); HEAD matched at start. `origin/development` at the time: `609ff979b1632acece11d411c071a778aaf25730`.
Independence: a separate AI agent session started by the same orchestrator that started the producer and the first verifier. It produced none of this work and edited no producer file, no register, gate, specification, rule or goal. It shares the orchestrator, the repository and the model family with the producer, so this is not an independence of organisation or model.
Binding text used for the six criteria (not the gate): spec line 667 and 672; `ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md` section "Evidence-debt rows (C05)"; `enterprise_debt_register/README.md` section 5.

## Verdict: FAIL

| # | Point | Result |
|---|---|---|
| 1 | Every row dispositioned; six criteria; INGESTED reasons | FAIL (scoped: 4 live TRIAGED rows hold a generic closure condition) |
| 2 | Delta exact, reproducible, independently reviewed | PASS (limits listed) |
| 3 | Historical counts unchanged | PASS |
| 4 | Negative controls fail on the defects they name | PASS (gaps listed, one is a real rule gap) |
| 5 | Regenerated ECS-S3-14 outputs | PASS (follow from the register; one presentation inconsistency) |
| 6 | EVIDENCE.md accuracy | PASS with one wrong number (7 vs 10) |

The overall FAIL rests on one point: criterion 5 ("non-template closure conditions") is still not met for EDER-F-0098, -0114, -0115 and -0127, which the gate leaves TRIAGED. The producer made no claim about them; the verdict is mine from the spec wording (see N1).

## Method

Throwaway scripts under `.tmp/v2/` (not committed): `own.py` (six criteria from the spec text, reading the JSONL directly, no import of the gate or of `derive_disposition.py`), `cmp.py` (field diff of two registers), `mut.py` (mutations; only this one imports the producer module, because it tests the producer's checks). Registers extracted with `git show <rev>:<path>`: `c44eadcab` (before), `b791a25aa` (base), `5b50fdb8d` (HEAD's first parent), `origin/development`, HEAD.

My criteria: (1) `owner_status == CONFIRMED`; (2) `severity` not `UNRATED`; (3) `frz_arch_freeze_impact` not `UNKNOWN`; (4) `next_track` not `UNCLASSIFIED`; (5) `closure_condition` non-empty, basis not `TEMPLATE*`, and text (whitespace and case normalised) not equal to any text of a row whose basis starts with `TEMPLATE` (5 such texts); (6) `needs_independent_audit` in `yes`/`no`.

## Commands and results

| Command | Result |
|---|---|
| `git fetch origin ecs-s3-15-disposition-closure development`; `git switch -C verdict2-s3-15 1ebdf03dd...` | ok |
| `uv run python .../ECS-S3-15/derive_disposition.py --check` | exit 0, `OK` |
| `uv run python .../ECS-S3-14/derive_impact_exceptions.py --check` | exit 0 |
| `uv run python -m scripts.qualification.ec_register_triage --check` | exit 0; live: 1073 rows, CLOSED 35, INGESTED 907, TRIAGED 131 |
| `uv run python scripts/qualification/eder_freeze_counters.py --check` | exit 1 (expected); UNDISPOSED 1013, DEFERRED 25, FIXED 35; partial NOT_ESTABLISHED (35 of 1073 assessed) |
| `uv run pytest` once, four explicit files: `tests/unit/governance/test_ecs_s3_15_disposition.py`, `tests/unit/qualification/test_ec_register_triage.py`, `tests/unit/governance/test_ecs_s3_14_exceptions.py`, `tests/unit/governance/test_eder_freeze_counters.py` | 44 passed (9.6 s) |

Note: EVIDENCE.md names only the first two test files; the other two are my choice as related (S3-14 outputs regenerated; freeze counter that EVIDENCE says stays red).

## Point 1: six criteria for all 1073 rows

Own recomputation, on the pinned base blob (`19e3daa1...`) and on the live register (HEAD):

| Register | TRIAGED | INGESTED | CLOSED | Mismatches vs my own state and blockers |
|---|---|---|---|---|
| base blob with the corrected rule (pinned "after") | 147 | 920 | 6 | 0 of 1067 gated rows; table (`disposition_table.jsonl`) equals my result for state and blockers on all 1073 |
| live register at HEAD | 131 | 907 | 35 | 0 of 1038 gated rows (state and `triage_blockers` equal my set) |
| live register at `origin/development` | 173 | 865 | 35 | 57 (42 TRIAGED that hold a template text, 15 INGESTED lacking the blocker), exactly the PR's change |

All 1073 rows have an owner status CONFIRMED. Every INGESTED row has a non-empty reason that names its failed criteria (11 distinct reason strings). All 6 (pinned) or 35 (live) CLOSED rows keep `closure_evidence`, `reviewed_by`, `independent_audit_ref`.

Template rule. The register has 5 template texts (VERIFY_TEST, DOC_PATCH, DECISION, UNCLASSIFIED, ACCEPTED_LIMITATION) and none for CODE_FIX. Among the 131 live TRIAGED rows: 0 equal a template text; 0 equal one after whitespace/case normalisation; Jaccard token similarity to a template >= 0.6: only EDER-F-0024 and -0169 (prefix, see below). Texts shared by several TRIAGED rows: one text, shared by 4 rows.

The six rows named in the order:

| Row | Track | Closure text | My decision |
|---|---|---|---|
| EDER-F-0024 | ACCEPTED_LIMITATION | template sentence, then "AND the per-row FRZ-PRD decisions (A3-025, A7-019) are recorded in the FRZ checklist (PT-D10) and independently reviewed (PT-AUD-DOC); a standalone acceptance does not close it (C8)" | non-template: names row-specific decisions, a checklist and a consumer |
| EDER-F-0169 | ACCEPTED_LIMITATION | template sentence, then "AND both re-pinned counters (TENANT-X, COMPAT-X) are re-executed independently at FCS (PT-Q06, PT-Q07); impact floor CONDITIONS until then" | non-template: names the counters, the nodes and a floor |
| EDER-F-0098 | CODE_FIX | "Fix merged after the PDC window under a ticket; negative tests + regression pass; independent audit at the exact SHA preserved; consistency check green." | template-class (generic) |
| EDER-F-0114 | CODE_FIX | same text, byte for byte | template-class |
| EDER-F-0115 | CODE_FIX | same text | template-class |
| EDER-F-0127 | CODE_FIX | same text | template-class |

Reasons for the four: the same sentence is the closure condition of exactly 4 rows (all 4 are TRIAGED, all 4 carry the basis `... (generic closure text)`, which is the register's own label for it); it names no file, test, gate, row, decision, SHA or condition of the row (compare the row titles: a dangling citation, a dependency ownership gate, a tenant propagation gate, a direct SDK use); it is the CODE_FIX equivalent of the five template texts, which are sentences of the same kind ("Owner patch merged under a ticket; ... consistency check green"). The spec asks for "non-template closure conditions" and the register README for "closure conditions authored for this row (not template)". The text is not authored for these rows. The gate does not see it because the register has no template text for CODE_FIX and the rule takes template texts only from rows whose basis starts with `TEMPLATE`. The producer states this limitation ("text-equality test; does not prove those texts are well authored"), but it still counts the four as TRIAGED.

Other short TRIAGED texts (for example EDER-F-0004 "Map row present.", EDER-F-0138 "Status line patched.", EDER-F-0025 "As EQOA-A2-001.") are weak but each is specific to a row (an artefact, a status line, a referenced row). I do not flag them; I record that I judged them only by reading.

## Point 2: delta, reproducibility

- Field diff `origin/development` vs HEAD register: same 1073 ids in the same order; 57 rows changed; changed fields only `lifecycle_state` (42 rows, TRIAGED to INGESTED) and `triage_blockers` (57 rows; 15 rows INGESTED stay INGESTED and gain `CLOSURE_CONDITION_TEMPLATE`). Identical diff against `5b50fdb8d`. Nothing else, including `closure_condition` and its basis.
- The pinned delta (`delta.json`): 73 changed, 1000 unchanged; 67 by this item (45 TRIAGED to INGESTED, 22 INGESTED stay); 6 earlier closures. I reproduced the 67 from the base blob with my own rule (0 mismatches). Of those 67, 10 are CLOSED on the live register (3 of the 45, 7 of the 22), so the live diff is 57. EVIDENCE.md section 0 says "7 of those rows"; the number is 10 (see N3).
- `--check` passes (exit 0); outputs are pinned to blobs by `git cat-file`; the `--check` reads blob ids that are verified against their commits.
- Independent review: this file and the first verdict. Limits as for the first verdict (same orchestrator, not of organisation or model).
- Limit: "before" (`c44eadcab`) is already past the EC-14 gate (195 TRIAGED); the delta cannot show the earlier move to TRIAGED. EVIDENCE.md says so.

## Point 3: historical counts

Rows 1073, id prefixes F 239, D 786, X 44, N 4, `record_type`, `register_class`, `origin.kind` and the title digest: equal before, base and after in my own comparison (`dev` vs HEAD differ only in the two gate fields). Spec requires them unchanged: met. `origin.*` fields other than `kind` are not covered (mutation M12 undetected); only `kind` and `title` are claimed.

## Point 4: negative controls and my mutations

The 44 tests pass. Mutations I ran, in memory on the pinned base rows through the producer's functions (nothing written to the register):

| Mutation | Result |
|---|---|
| M3 TRIAGED row with `owner_status` PROPOSED | detected (table and live) |
| M4 TRIAGED row with `severity` UNRATED | detected (table and live) |
| M5 INGESTED row with `triage_blockers` emptied | detected (3 table, 2 live violations) |
| M6 CLOSED row loses `independent_audit_ref` | detected in the pinned table check; **not** by `live_violations` (0): a CLOSED row on the live register is never checked |
| M7 row dropped | detected (live) |
| M10 / M11 title or `origin.kind` changed | detected |
| M12 other `origin` field changed | not detected (not claimed) |
| M9 TRIAGED row closure text replaced by "TBD", state kept | not detected (0 violations); the gate accepts any text that is not equal to a template |
| M1 INGESTED template-text row, text with doubled spaces and lower case, basis relabelled "generic closure text" | gate gives **TRIAGED**: text equality is exact, whitespace and case variants of a template pass |
| M2 / M2b the same row with only a trailing space or changed punctuation | gate gives INGESTED (the producer's `strip` / compare handles these) |

M1 is the real gap: the template test is exact equality, not normalised. No current register row exploits it (my normalised comparison found 0 such rows), so it is a latent rule defect.

## Point 5: regenerated ECS-S3-14 outputs

Diff `5b50fdb8d` to HEAD of `ECS-S3-14/`: `row_table.jsonl` 71 rows, only the field `lifecycle_state` (42 INGESTED rows that were TRIAGED, 29 now CLOSED by other items); `summary.json` lifecycle counts only (CLOSED 6 to 35, INGESTED 875 to 907, TRIAGED 192 to 131); `open_for_ecs_s3_15.json` counts of pending dispositions fall by the closed rows (for example `DOC_PATCH_PENDING` 178 to 155, `VERIFICATION_PENDING` 36 to 34). `impact_unknown` stays 489, `accepted_exceptions` 0, `accepted_exceptions_unknown_impact` 0, impact classes unchanged. The change follows from the register (35 CLOSED, 57 gate rows) and does not contradict the accepted S3-14 result (no impact, exception or decision field changes). `--check` of ECS-S3-14 passes. I did not run S3-14 at `origin/development` to confirm that it was red there (the producer's claim); the lifecycle differences of 29 closures are consistent with it.

Presentation inconsistency (not a defect of the data): the S3-14 summary now says 907 INGESTED / 131 TRIAGED / 35 CLOSED (live), the S3-15 pinned summary says 920 / 147 / 6 (the base blob plus the gate). EVIDENCE.md explains the pin; a reader of the two files sees two different "after" counts.

## State of F1-F6

The first verdict file defines F1 to F4 in its Findings table. Its remaining items I number F5 and F6 so that every point it raised is settled: F5 the overclaim in EVIDENCE.md section 4 (the "echo" of F1); F6 the limits on the delta (the "before" register is post EC-14; the parallel PR 1648).

| # | Finding | State | Evidence |
|---|---|---|---|
| F1 | 45 TRIAGED rows with a template text under a relabelled basis | Partly corrected | All 45 are INGESTED (42) or CLOSED by others (3); 0 TRIAGED rows equal a template text, also normalised; 57-row diff exact. Not fully: EDER-F-0098, -0114, -0115, -0127 are still TRIAGED with a generic text (N1), and the rule is exact text equality (M1) |
| F2 | CLOSED rows not checked | Partly corrected | Pinned table check detects a CLOSED row without evidence (M6); `live_violations` does not check CLOSED rows (35 live CLOSED rows, all hold the fields now) |
| F3 | INGESTED reason text not compared with blockers | Corrected | `violations` compares reason with the text derived from recomputed blockers (M5 detected); all 920 / 907 reasons match |
| F4 | Historical counts cover only three keys | Corrected | `origin.kind` and the title digest added; M10 and M11 detected; other `origin` subfields uncovered (stated, not claimed) |
| F5 | EVIDENCE.md overclaim "authored closure condition holds for all TRIAGED rows" | Corrected in wording, still not true | Section 4 now says "not a template by basis and not equal to a register template text", and section 0 says the check does not prove authoring; but 4 TRIAGED rows are generic (N1) and the PR counts them TRIAGED |
| F6 | "Before" is post EC-14; PR 1648 parallel changes | Accepted limit, stated | EVIDENCE.md section 7 and section 2 state both; the pins make the result independent of parallel closures; the live register differs from the pinned "after" by 29 closures, stated |

## New findings

| # | Severity | Finding |
|---|---|---|
| N1 | MEDIUM | EDER-F-0098, -0114, -0115, -0127 are TRIAGED with the shared generic CODE_FIX sentence (basis "generic closure text"). By the spec wording (criterion 5, "non-template closure conditions"; README "authored for this row") they should be INGESTED with `CLOSURE_CONDITION_TEMPLATE`. Correct counts then: live 127 TRIAGED / 911 INGESTED / 35 CLOSED; pinned 143 / 924 / 6. The register owner may instead record a decision that this sentence counts as authored; the rule must then say so. I do not decide the register's repair. |
| N2 | LOW | Template detection is exact text equality (M1: whitespace and case variants of a template pass), and the template set comes from the register's own `TEMPLATE*` rows (there is none for CODE_FIX, which is how N1 arises). No current row exploits the first. |
| N3 | LOW | EVIDENCE.md section 0: "7 of those rows are CLOSED by other items"; the figure is 10 (3 of 45, 7 of 22); the 42 + 15 = 57 given next to it is right. |
| N4 | LOW | `live_violations` and `--check` never check CLOSED rows on the live register (F2 remains open for the live register); M9: any non-template text keeps a row TRIAGED, so criterion 5 is a negative test only. |
| N5 | INFO | Sibling summaries show two "after" pins (S3-14 live 907/131/35; S3-15 pinned 920/147/6). |

## What is not proven

- Whether the closure conditions of the 127 other TRIAGED rows are well authored; I judged by text equality, normalised equality, sharing across rows and reading the six named plus the short ones, not by checking each against its source finding.
- Severity, impact, track, audit-need and owner values (inputs from ECS-S3-11..14), and the six earlier closures; not redone.
- That the S3-14 `--check` was red on `origin/development`, and that `ECS-S3-13/derive_audit_refs.py` fails for a reason unrelated to this diff (EVIDENCE.md reports it; not run here).
- Independence of organisation or model.
- No full or broad runs were made; the four test files are the ones named.

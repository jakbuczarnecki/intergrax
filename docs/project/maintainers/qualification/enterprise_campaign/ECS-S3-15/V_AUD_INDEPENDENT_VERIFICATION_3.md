# ECS-S3-15 V-AUD independent verification, third verdict

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-15, requirement R14; contracts C-DSP, C-AUD; evidence V-DSP, V-AUD).

Reviewed revision: `d40339827aab8cc7da1346975e0eafba3917759b` (PR 1653, branch `ecs-s3-15-disposition-closure`), range `adbf70703..d40339827`; HEAD matched at start. `origin/development` compared: `f2b0667c2ef47ad16a2cbb8bc7f5af0e2fe35d84`.
Independence: a separate AI agent session started by the same orchestrator as the producer. It is the same session that wrote the second verdict (`V_AUD_INDEPENDENT_VERIFICATION_2.md`), so it is also the reviewer of its own earlier findings. It produced none of the work under review, and edited no producer file, no register, gate, specification, rule or goal. It shares the orchestrator, repository and model family with the producer; this is not independence of organisation or model. The first and second verdict files are untouched (`git diff adbf70703 HEAD` empty for both).

## Verdict: PASS (with open LOW findings, none blocking)

| Acceptance clause (spec line 672) | Result |
|---|---|
| 1073/1073 rows dispositioned | PASS |
| TRIAGED only when all six criteria hold, else INGESTED with reason | PASS |
| Delta reproducible | PASS |
| Delta independently reviewed | PASS (three verdicts; this one closes it; limits below) |
| Historical counts unchanged | PASS |

Remaining findings N6, N7 are LOW rule-hardening gaps that no current row exploits; they do not change any of the 1073 dispositions and do not block acceptance. They must be handled as follow-up (see Findings).

## Method

Throwaway scripts under `.tmp/v2/` (not committed): `own3.py` (six criteria from the spec text, reading JSONL directly, no import of the gate or of `derive_disposition.py`), `cmp.py` (field diff of two registers), `mut3.py` (mutations; this one imports the producer's functions because it tests them). Registers via `git show <rev>:<path>`: `c44eadcab`, `b791a25aa` (pinned base), `adbf70703`, `f2b0667c2` (development), HEAD.

My criteria: (1) `owner_status == CONFIRMED`; (2) `severity` not `UNRATED`; (3) `frz_arch_freeze_impact` not `UNKNOWN`; (4) `next_track` not `UNCLASSIFIED`; (5) closure text non-empty, basis not `TEMPLATE*`, text (whitespace and case normalised) equal to none of the 5 `TEMPLATE*` texts of the register nor to the CODE_FIX sentence I identified as generic in the second verdict (my own set, 6 texts); (6) `needs_independent_audit` is `yes` or `no`.

## Commands and results

| Command | Result |
|---|---|
| `git fetch origin ecs-s3-15-disposition-closure`; `git switch -C verdict3-s3-15 d40339827...` | ok |
| `derive_disposition.py --check` (ECS-S3-15) | exit 0 |
| `derive_impact_exceptions.py --check` (ECS-S3-14) | exit 0 |
| `python -m scripts.qualification.ec_register_triage --check` | exit 0; live 1073 rows: CLOSED 35, INGESTED 911, TRIAGED 127 |
| `eder_freeze_counters.py --check` | exit 1 (expected, unchanged) |
| `uv run pytest` once: `test_ecs_s3_15_disposition.py`, `test_ec_register_triage.py`, `test_ecs_s3_14_exceptions.py`, `test_eder_freeze_counters.py` | 56 passed (12.9 s) |

## 1. N1 and the shared-sentence search

- Register `adbf70703` to HEAD: exactly 4 rows changed (EDER-F-0098, -0114, -0115, -0127), fields `lifecycle_state` (TRIAGED to INGESTED) and `triage_blockers` (`CLOSURE_CONDITION_TEMPLATE`); their `closure_condition` is byte-identical to before. No closure text was written or edited anywhere in the register.
- Counts, own code: live 127 TRIAGED / 911 INGESTED / 35 CLOSED, 0 mismatches against `lifecycle_state` and `triage_blockers` on all 1038 gated rows. Pinned base blob with my rule: 143 / 924 / 6; `disposition_table.jsonl` equal to mine on state and blockers for all 1073 rows; per-blocker counts equal (896, 486, 480, 423, 36 over INGESTED; 372/98/91/335/28 blockers per row); 90 TRIAGED rows need audit (pinned), 83 live.
- Search among the 127 live TRIAGED rows: no identical closure text shared by two rows; no text equal to a template after punctuation is also stripped; the only sentence-level overlaps (split at `;`, `.`, `AND`, 25+ characters) are the accepted-limitation template sentence (2 rows) and "independent audit at wave head" (4 rows), the two groups the producer names. Token similarity to a template >= 0.5: none apart from EDER-F-0024 and -0169.
- Two groups judged on their own row text:
  - EDER-F-0024, -0169 (accepted limitation): after the template sentence each adds an "AND" clause with row facts (FRZ-PRD decisions A3-025/A7-019 and checklist PT-D10 with PT-AUD-DOC; re-executed TENANT-X/COMPAT-X counters at FCS with PT-Q06/PT-Q07 and a CONDITIONS floor). Non-template. Stay TRIAGED.
  - EDER-F-0118, -0126, -0144, -0145 (CODE_FIX): each names its own acceptance facts ("no AGENT_SELECTED with fallback_used in STRICT"; "'object.stub' cannot appear without LAB provenance"; "ELASTIC doc line 179 reconciled"; "env var documented") before the shared tail "independent audit at wave head". The tail is shared, the condition is not. Non-template. EDER-F-0145 ("Negative tests pass; env var documented; ...") is the weakest of the six; it still names a row-specific item. Stay TRIAGED.
- Short texts that remain TRIAGED (EDER-F-0004 "Map row present.", -0010, -0077, -0138): terse but each names something of its row; not flagged, judged by reading only.

## 2. Mutations

Rerun on the pinned base rows in memory (nothing written):

| Mutation | Result now |
|---|---|
| M1 DOC template text, doubled spaces and lower case, basis relabelled | INGESTED (was TRIAGED) |
| M9 closure text "TBD" | INGESTED (was undetected) |
| M12 `origin.dossier_class` changed; M12b `origin.ws` changed | detected (origin digest) |
| Live CLOSED row loses `closure_evidence`, `reviewed_by`, `independent_audit_ref` (each separately) | `live_violations` reports it (was 0) |
| Placeholders `N/A`, `...`, whitespace, `To be defined`, `???` | INGESTED |
| V2 template with newlines and tabs | INGESTED |
| **Fresh V1** CODE_FIX template in upper case without the final period | **TRIAGED** (not caught) |
| **Fresh** placeholder `tbd.` (with a final period) | **TRIAGED** (not caught) |
| Fresh V3 template with one word changed ("a ticket" to "an issue"); V4 template plus a suffix "AND done."; V5 template with `;` replaced by `,` | TRIAGED (near variants, not caught) |
| Fresh V7 live CLOSED row without `closed_at_sha`; V8 CLOSED row with `closed_by == reviewed_by` | not reported (the live check covers three fields only) |

The baseline live register has 0 violations. Named mutations M1, M9, M12 and the live CLOSED check now fail as required.

## 3. EVIDENCE.md statements at this head

Checked with my own numbers: N3 (10 of the 71 rows are CLOSED on development: 3 of the 45, 7 of the 22; committed diff 61 = 57 + 4): true. N5 (S3-14 outputs hold the live register 911/127/35; S3-15 the pinned 924/143/6; they differ by 29 closures made after the base): true, and the pinned numbers in section 3 (924/143/6; 896 template blockers; 372/98/91/335/28; 90 audit-yes; delta 77 changed, 996 unchanged, 71 by this item, 49 TRIAGED to INGESTED) are all equal to my recomputation. N1 narrative (four rows checked, no closure condition invented, missing input named, sentence registered in the gate as `REGISTERED_TEMPLATES`): true; the register diff holds only the two gate fields. F5 (claim now "not template by basis, not equal ignoring whitespace and case, not a placeholder; not a proof that every TRIAGED text is well authored"): true as worded. Two statements are only partly true and drive N6: "template detection ignores whitespace and letter case" (true; punctuation and a trailing period are not ignored) and "a placeholder (TBD, n/a, -, no letter or digit) is no closure condition" (true for those exact forms, not for `tbd.`).

## 4. Diff and register against development

- Register `f2b0667c2` vs HEAD: same 1073 ids in the same order; 61 rows changed; fields only `lifecycle_state` (46 rows, TRIAGED to INGESTED) and `triage_blockers` (61 rows, 15 of them INGESTED rows gaining the blocker).
- `git diff --name-only f2b0667c2...HEAD` lists 15 files: the ECS-S3-14 outputs (3), ECS-S3-15 records and outputs (7, including the two earlier verdicts, which are new files relative to development), the debt-register README and `register.jsonl`, `scripts/qualification/ec_register_triage.py`, and the two test files. All intended. No wide formatting change is present; the ruff-format revert is not visible in the diff. A two-dot diff to the current development tip also shows one unrelated test file (`tests/integration/applications/test_unified_execution_entry_j3.py`), only because development moved after the producer's last merge; it is not part of the PR.
- `adbf70703..HEAD` also contains the merge of development (`16533be31`, ECS-S5-34 files and others) that is not this item's.

## 5. Six criteria over all 1073 rows

Own recomputation, state and blockers, equal to the register for all gated rows (live 0 of 1038, pinned base 0 of 1067, table 0 of 1073); owner CONFIRMED for 1073; all 35 live CLOSED rows keep `closure_evidence`, `reviewed_by`, `independent_audit_ref`. Historical counts (rows, id prefixes F 239 / D 786 / X 44 / N 4, `record_type`, `register_class`, `origin.kind`, titles, now also the origin digest) are equal before and after.

S3-14 regeneration since `adbf70703`: `row_table.jsonl` and `summary.json` only, 8 and 4 lines (lifecycle counts 907/131 to 911/127); `impact_unknown` stays 489, accepted exceptions 0. Follows from the 4 rows; does not contradict the accepted S3-14 result.

## State of earlier findings

| Finding | State |
|---|---|
| F1 / N1 (template-class rows TRIAGED) | Corrected: 49 rows (45 + 4) INGESTED or CLOSED; none left that I can find |
| F2 / N4 (CLOSED rows not checked live) | Corrected for the three named fields; closed_at_sha and reviewer independence are not checked (V7, V8; INFO) |
| N2 (exact text equality) | Partly corrected: whitespace and case now normalised; punctuation, trailing period and one-word variants pass (N6) |
| N3 (7 vs 10) | Corrected |
| N5 (two "after" pins) | Explained and true; accepted |
| M9 (placeholder) | Partly corrected: `TBD`, `N/A` etc. fail; `tbd.` passes (N6) |
| M12 (other origin fields) | Corrected |
| F5 (overclaim) | Corrected; the claim is now bounded as above |

## Findings

| # | Severity | Finding | Blocks acceptance |
|---|---|---|---|
| N6 | LOW | The template and placeholder tests compare normalised text (whitespace, case) only. A template with the final period removed, a placeholder with a final period (`tbd.`), or a template with one word changed is accepted as an authored condition. No current row does this (my punctuation-stripped and token-similarity searches over 127 TRIAGED rows found none). Follow-up: normalise punctuation, or add a similarity bound. | No |
| N7 | LOW | The template list for CODE_FIX is a hard-coded sentence in the gate (`REGISTERED_TEMPLATES`) because the register has no `TEMPLATE` row for that track; a second generic sentence for another track would again be invisible to the gate. The producer's last search found none. | No |
| N8 | INFO | Four TRIAGED rows have terse closure texts (EDER-F-0004, -0010, -0077, -0138); EDER-F-0145 is weak. They name something of the row and I judged them only by reading. | No |

Blocking reasoning: acceptance is about the dispositions of the 1073 rows now and their reproducible delta. Every disposition equals my independent derivation. N6 and N7 concern future inputs, not a row of the present register.

## What is not proven

- That the 127 TRIAGED closure conditions are well authored; only that none equals a template or placeholder, none is shared, and the six named groups read as row-specific.
- Severity, impact, track, audit-need and owner values (inputs from ECS-S3-11..14) and the earlier closures; not redone.
- Whether the S3-14 check was red on development before the regeneration, and the `ECS-S3-13/derive_audit_refs.py` failure the producer reports; not run.
- Independence of organisation or model; this reviewer also wrote verdict 2.
- No broad or full runs; the four test files are those named.

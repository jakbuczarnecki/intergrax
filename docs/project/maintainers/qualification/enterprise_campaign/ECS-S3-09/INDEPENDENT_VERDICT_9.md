# ECS-S3-09 independent verdict 9: W4 rows changed since verdict 8 (PR 2005, 2016, 2024)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (item ECS-S3-09, section 1.8).

## Subject and independence

- Base: `2172be0a0` (verdict 8 ingested). Subject: `origin/development` at `fd3faf049` (includes PR 2005 `984c8dc48`, PR 2016 `06afce84b`, PR 2024 `fd3faf049`).
- This is a separate AI agent session (role verifier, item ECS-S3-09-V9). It produced none of the checked files. It may share a model family with the producer. It is not a human signature, not an Operator decision and not a qualification status.
- Only this file is added. No accounting, builder, register or roadmap file was edited.

## 1. Rows that differ (computed by me)

Method: parsed `W4_ACCOUNTING.jsonl` at `2172be0a0` and at `fd3faf049`, compared the 186 rows by `finding_id`, whole-row equality. 16 rows differ, 170 are byte-equal. The `independent_verdict` field of all 16 is unchanged (they still carry the verdict of the old text; see V9-1).

EQOA-A1-011, A2-015, A2-029, A2-044, A2-046, A3-017, A4-011, A5-006, A7-008, A7-010, A7-014, A7-015, A7-018, A7-023, A7-034, A8-014.

Changed fields: 12 rows `blocker`, `opd_application`, `blocker_check` (disposition unchanged); A3-017 disposition `EXACT_BLOCKER` to `OPERATOR_ACCEPTED_LIMITATION`; A5-006 and A8-014 `EXACT_BLOCKER` to `SETTLING_OWNER_DECISION` with a `consequence_route`.

## 2. Per-row verdicts

Quote check: every `decision_quote` is a verbatim cell of `OPERATOR_DECISIONS_2026-12-14.md` section 2 (OPD-03, -04, -05, -06, -11), and the row's `effect` is no wider than that cell.

| Finding | Verdict | Basis |
|---|---|---|
| A1-011 | CONFIRMED | Quote OPD-03 is real. OPD-03 makes an owner and a reopening condition part of the acceptance and names neither; the row therefore stays `EXACT_BLOCKER` (not a disposition). Blocker names revision `e9145de37` (ancestor of HEAD), evidence, owner Operator, unblock route. The S3-06 decision record names ARCH-FREEZE only as `source_owner`, which supports "no proposal" |
| A2-044 | CONFIRMED | As A1-011 (evidence gap of W4 T4-T9/T11/W5 lists). Stays blocker; correct not to turn it into a limitation without owner and condition |
| A2-046 | CONFIRMED | As A1-011 (W7 run #4 node ids). Same reading |
| A2-015 | CONFIRMED | OPD-06 orders an audit and nothing more (section 3a). The audit record exists (`audits_20261214/AUDIT_A2_015_...md`): F7 "NOT MET" at line 26, substance F2-F6, F8 confirmed. The Operator fact missing (accept the retrospective audit or relabel the roadmap row) is real. The cited roadmap line is 2021 in the audit; at HEAD the row sits at line 2049 (stale line number, not a defect of substance). A relayed confirmation is not shown as an Operator decision |
| A2-029 | CONFIRMED | Audit record exists, verdict "NOT ESTABLISHED (negative on independence; substance partly confirmed)". The blocker names the missing auditor identity, owner Operator, three unblock options. Commit `98c38e95a` (PR 2011) is titled as making the EBH-6 typing gate green; the row says the audit was not re-run on it; true |
| A3-017 | CONFIRMED_SCOPED | OPD-03 quote is real but states no owner or condition. The row takes both from the tracked pre-decision record: owner PDC-X, condition "a transport pause entry point exists". `DS4_DECISION_RECONCILIATION_RECORD.md` line 31 (DP-38: HRN-08 to PDC-X) and `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` line 553 support PDC-X as owner of FRZ-HRN-08. Both exist, so the limitation is not ownerless. Scope: whether the Operator's chat package carried exactly these two items cannot be seen in the record; the row says so itself (`not_settled`). Accepted as a disposition only on that reading; if the Operator meant another owner or condition the row must be amended. Contrast: A1-011, A2-044, A2-046 have no tracked proposal, so treating them differently is consistent |
| A4-011 | CONFIRMED_SCOPED | OPD-04 quote real ("Owner: ARCH-FREEZE. For each gap, a closing criterion."). Blocker is genuine: criterion not yet met, owner ARCH-FREEZE, unblock named. Scope: the criterion text is a relay of the ARCH-FREEZE orchestrator (session id given, "not an Operator decision" stated, correctly labelled). No tracked record of that confirmation exists; the session id appears in ARCH-FREEZE implementer records only. The criterion is therefore the producer's relayed text, not a verified agreement |
| A7-008 | CONFIRMED_SCOPED | As A4-011. Four gap ids (GAP-TEN-SEM-854, GAP-FRZ-IMPACT, GAP-LAYER-L9, GAP-LOCAL-UNTRACKED) are in `EBH_7_GAP_REGISTER.md`. Accepted-limitation route correctly left as a D-2 Operator decision |
| A7-010 | CONFIRMED_SCOPED | As A4-011 |
| A7-014 | CONFIRMED_SCOPED | As A4-011 (43 PDC gap rows, per-row re-verdict) |
| A7-015 | CONFIRMED_SCOPED | As A4-011 |
| A7-018 | CONFIRMED_SCOPED | As A4-011 (seven HIST queue items) |
| A7-023 | CONFIRMED_SCOPED | As A4-011. The revision `e9145de37` predates PR 2022 (`8a8008025`, owners of four WB08 modules under OPD-04); I did not check whether that PR touches an A7-023 entry. The blocker may be partly stale; it is not false |
| A7-034 | CONFIRMED | I recomputed: `register.jsonl` has 37 rows with `severity=UNRATED`; the 37 ids in the blocker equal them exactly. `severity_rating_log.jsonl`: 25 carry "Proposed HIGH", 12 do not; the two id lists in the row match. OPD-05 quote is real and says "Confirm the 25 rows with proposed HIGH as HIGH; order an ARCH-FREEZE assessment for the 12". The row writes no severity, keeps the blocker, names owner ARCH-FREEZE and the register-owner step. The row correctly says the 25 need only entry by the register owner, resolving V8-2 |
| A5-006 | CONFIRMED_SCOPED | See section 3. The decision (add the list) is real and delivered as a companion record; the consequence is only partly executed (10 of 23 stages incomplete), which the row states (`consequence_route.state = EXACT_BLOCKER`, owner ARCH-FREEZE owner program). Counting it as `SETTLING_OWNER_DECISION` is within 1.8 only for the decision; the closure of the finding is not reached |
| A8-014 | CONFIRMED_SCOPED | See section 4 |

Rejected: none.

## 3. A5-006

- Recomputed from `A5_006_STAGE_GATE_FILES.jsonl`: 23 stages; coverage `ESTABLISHED` 13, `PARTIAL` 7, `NOT_ESTABLISHED` 3. 7 + 3 = 10 of 23 remain; this equals the 10 stages named in the blocker text. The "10 of 23" count holds.
- Checked all 238 listed paths with `git ls-files`/the filesystem: 0 missing. Every `closure_shas` value of every row occurs in the roadmap.
- Sample of 8 stages read in detail:

| Stage | Class | Check |
|---|---|---|
| EBH-2E | established | 31 gate files equals the 31 tracked `test_ebh_2e_*` files; one enforcement directory with a stated basis |
| ADR3-IMP-05 | established | 1 gate, 1 enforcement, bases stated |
| AW-7C | established | files named in the stage record `AW_7C_...QUALIFICATION.md` |
| EBH-2G | partial | 5 gate files equals the 5 tracked `test_ebh_2g_*` files; enforcement `NOT_ESTABLISHED` |
| ADR3-IMP-03 / M4 | partial | 1 gate file by name; enforcement not established |
| HARNESS-W4 | partial | gate files named in its recertification record; enforcement not established |
| ADR3-IMP-03-R1 | not established | both lists `NOT_ESTABLISHED` with a stated reason |
| S24-GAP-04-P2 | not established | both lists `NOT_ESTABLISHED`; no tracked file matches `s24_gap_04_p2` by name |

- The "gate files" for several stages rest on a file-name heuristic ("file name carries the stage id"). The basis is stated per path. I did not verify that no other test enforces a stage, so "established" means "named from a stated basis", not "complete".
- OPD-11 text "add the list of gate files" is carried out; the roadmap section 2.6 pointer (line 419) adds no status. The producer's note that the closure-matrix JSON does not hold these stages was not independently re-run.

## 4. A8-014

- The ten satellite packages in the roadmap section 2.6 (lines 408-418) equal exactly the ten rows of `campaign_a/A4/package_map.jsonl` with `classification = DOCUMENTED_DOMAIN_OUTSIDE_CONCERN_LIST` (10 of 10, no extra, none missing): `intergrax/autonomous_work`, `cli`, `codecraft`, `harness`, `prompts`, `runtime/adaptive`, `runtime/attestation`, `runtime/codecraft`, `runtime/middleware`, `runtime/runtime_intelligence`. The owner document of each equals the `owner_doc` of the map.
- A8 `domain_rows.jsonl` `packages`: nine are listed under the stated parent domain (`autonomous_work` under two, AUTONOMOUS_WORK and CAPABILITY_CATALOG_AND_DISCOVERY, as the row says). `intergrax/runtime/runtime_intelligence` is listed in no A8 domain row; the roadmap says "parent domain not recorded", names owner document `ENTERPRISE_RUNTIME_INTELLIGENCE.md` and stage HARNESS-W6. No domain was invented.
- Is an unrecorded parent enough for `EXECUTED`? Judgement: yes for the decision as worded (OPD-11: "describe the 10 packages as satellite domains"): path, owner document and responsibility are recorded for all ten, and the missing parent is stated openly. It is not enough to claim that every package has a recorded parent domain. Hence CONFIRMED_SCOPED. The gap (an A8 domain for the runtime-intelligence package) stays visible in the row and the roadmap text; it is an A8 model gap, not hidden.

## 5. Unchanged rows, counts, checks

- 170 rows are byte-equal to the base, so they carry the same verdict source. Verdict totals recomputed: `CONFIRMED` 139, `CONFIRMED_SCOPED` 35, none for the 12 S5 rows (174 routed with a verdict, 0 without).
- Summary recomputed from rows: 186 unique; 174 W4-routed = 150 with a 1.8 disposition + 24 exact blockers (`EXACT_BLOCKER` 17 + `BLOCKED` 7); 12 listed for S5 tasks (ECS-S5-03: 2, -34: 2, -35: 1, -36: 1, -37: 1, -40: 5). `by_disposition` equals the stored summary. Since verdict 8: blockers 27 to 24 (A3-017, A5-006, A8-014), dispositions 147 to 150.
- The builder has no `--check` option (`main()` ignores arguments, as in verdict 8). A plain run `uv run python .../build_w4_accounting.py --check` exited 0 and left `git status` clean (no tracked change): reproduction holds.
- `uv run pytest tests/qualification/enterprise_campaign/s3_09 -q`: 56 passed, exit 0 (output piped through `tail`; the exit code is the pytest one from `PIPESTATUS`).
- `igx_goal test-claim`/`test-record` were not run for this verdict.

## 6. Findings

| ID | Severity | Finding |
|---|---|---|
| V9-1 | LOW | All 16 changed rows still carry `independent_verdict` = `CONFIRMED`/`CONFIRMED_SCOPED` from earlier verdicts, issued for the old text; each `opd_application` says the verdict covers the row as it was. Until this file is ingested the clause "every disposition independently verified" is not met for the changed text. The per-row table above is the fresh verdict the builder may ingest (first word of the verdict cell). |
| V9-2 | LOW | A4-011, A7-008/010/014/015/018/023: the closing criteria are text confirmed by the ARCH-FREEZE orchestrator by relay; no tracked record of that confirmation exists. Labelled correctly, but the criteria are unverifiable from the repository. |
| V9-3 | INFO | A3-017 is the only row where owner and condition were taken from a tracked proposal. Unprovable from `OPERATOR_DECISIONS_2026-12-14.md` that the Operator's package carried it. Amend if the Operator meant otherwise. |
| V9-4 | INFO | A5-006 and A8-014 count as `SETTLING_OWNER_DECISION` while the consequence is partial (10 of 23 stages; one package without parent). Acceptable under 1.8 for the decision; the finding's closure is not complete. |
| V9-5 | INFO | The A2-015 blocker cites roadmap line 2021 (the audit's pinned SHA); at HEAD the row is at line 2049. |

## 7. Remaining exact blockers (24) and what unblocks each

Operator: A1-011, A2-044, A2-046 (owner and reopening condition of the OPD-03 limitation); A2-015 (accept the retrospective audit or relabel the roadmap row; the row is Operator-tier); A2-029 (auditor identity and independence basis, or re-accept/downgrade); A2-033, A2-036, A7-027 (named decision per row, section 3a of the OPD record); A3-001 (status-qualifier decision for 8 off-vocabulary cells); A7-017 (confirmation or re-signature); A7-020 (SIGN-6 published).

ARCH-FREEZE (owner program): A4-011, A7-008, A7-010, A7-014, A7-015, A7-018, A7-023 (record the closing evidence per OPD-04 criterion); A7-034 (assessment of the 12 rows, then register entry of 25 HIGH); A3-002, A7-035 (freeze SHA reached, registers regenerated); A3-014 (independent review at the freeze SHA).

ENT-AUDIT-X owner: A3-030 (run at the closure SHA, then audited); A6-001 (confirmation after A6-002 and A6-006 are settled; the OPD-12 branch-protection setting is Operator-only).

Open consequences behind a `SETTLING_OWNER_DECISION` (not counted above): A5-006 (ARCH-FREEZE owner program names enforcement/gate files for 10 stages, or confirms "not established").

## 8. Acceptance

NOT MET. Reasons: 24 of 174 W4-routed rows are exact blockers and an exact blocker is not a disposition (150 of 174 dispositioned); "34 earlier dispositions unchanged" is not literally true (5 superseded, A2-044 and A2-046 still blockers); for the 16 changed rows the verdicts above are new and not yet ingested. The 186-of-186 accounting (none missing, none double) and the preservation of BLOCKS impacts hold. No row was rejected; this record promotes no status.

## Not verified

- Broad or full test runs; sources of the 24 blockers beyond the fields named above.
- That ARCH-FREEZE confirmed the OPD-04 criteria; any chat package content not in the tracked record.
- Completeness of the A5-006 stage lists beyond the stated bases; whether PR 2022 touched any A7-023 entry; unchanged rows beyond equality to the base.

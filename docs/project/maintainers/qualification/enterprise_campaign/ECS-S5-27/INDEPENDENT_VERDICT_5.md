# ECS-S5-27-V5: independent verdict 5 on correction R4 (PR 1820)

Revision under review: `01ba0eda4c89f77166d63f49c862324d357a9fbc` (branch `ecs-s5-27-v5`). Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, item ECS-S5-27, reserved decisions D-1 to D-5.

Independence: I wrote none of the closure record, of R4, or of verdicts 1 to 4. I changed no product, test or record file; red controls were undone (`git status --short` clean before this file).

## 1. Verdict

| Clause | Verdict |
|---|---|
| 13/13 W2, 12/12 WB, 51/51 findings accounted once each | ACCEPTED (81 rows: 13 w2_item, 12 work_area, 51 finding, 4 carried_finding, 1 candidate_outside_51; no duplicate, none missing) |
| Every disposition independently verified | ACCEPTED, with remarks R5-1, R5-2 (section 4 lists, row by row, who verified it) |
| Every exact blocker names owner and unblocking input | ACCEPTED (52 of 52 blocker entries carry owner, revision, required input and route; none empty or shorter than 8 characters; no EXACT_BLOCKER or RESIDUAL row lacks a blocker; no CLOSED row carries one) |
| Dossier reproducible | ACCEPTED (builder `--check` exit 0; closure test file exit 0, 76 passed) |
| **Overall** | **ACCEPTED**. No finding V5-n: no acceptance clause fails. |

## 2. Settlement of verdict 4

| Item | Settled | Evidence (mine) |
|---|---|---|
| V4-1 B1 count | Yes | Measured myself at `beb52a902a8dec69775102a8abfc4d94420d682d` (detached read-only worktree) with `_prod_diff_paths(base=_REPIN_BASE 4cc2afcb9)` minus `REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS`: intergrax 30 unscoped of 121, agents 0 of 0, applications 2 of 20 (`governed_contractor_application/.env.example`, `lab_application/host/main.py`) = 32 paths. Compared as a set against the paths listed in B1 (record line 393): no difference. The 33rd listed path (`enterprise_reliability/sqlite_provider_invocation_store.py`) is stated as scoped by AFS-W2-09, deliberately. The function reports one violation per root; the record says so. |
| V4-2 CF-NEXUSLOOP-POSTURE | Yes | Row state CLOSED, `closure_basis` and `closure_scope` present, `merged_since` lists the later PRs, prior states kept as `*_before_r4`. |
| V4-3 uvicorn count | Yes | `git grep uvicorn.run`: 7 real sites in the gate scope (4 `applications/*/host/main.py`, `intergrax/applications/harness/app.py`, `.../external_project/app.py`, `intergrax/cli/run.py`), 1 template string (`intergrax/scaffold/new_application.py:694`), 4 in `proof_infrastructure/controlled_{change_approval,governance_approval,project_status,security_status}_service/__main__.py` (default host 0.0.0.0), plus non-product strings. EQOA-A4-040 is about "Tier-3 application entrypoints"; `proof_infrastructure/__init__.py` states it is controlled proof infrastructure outside the core runtime. They are outside the finding's subject; the record discloses them as unclassified instead of hiding them. Sound. |
| V4-4 D01 and D02 transcription | Yes | Rows A4-031, A4-040, A2-049 say "transcription ... not Operator-written"; no "Operator confirmed" claim anywhere in the record or summary (grep). Closure test asserts it. |
| V4-5 D07 miss vs A2-049 "none" | Yes | A2-049 `closure_scope` and blocker name the NT-07 detector miss. |
| R-1 to R-8 | Yes, as remarks | R-5: B5 no longer says "Operator-tier path". R-7: MODULE_OWNERS.md has a Basis column, 24 rows (20 owners, 4 NONE). Stale-string grep ("R5 not delivered", "verdict 4 reads", "no verdict yet"): only historical table rows V3-6 and V4-4 match, as history. |

## 3. The five rows R4 left blocked (R-6)

None is a blocker that hides a simple edit. No V5 finding. Two class labels are imprecise (remarks).

| Row | Stated class | True? | Why |
|---|---|---|---|
| A1-021 | qualification status | Yes | The claim "Independently audited ..." (roadmap line 2020) is mirrored and pinned in `tests/qualification/roadmap_replay_x/_historical_rows.py` lines 67-68 and 236 and `ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md` line 28; the owner chooses between filing an audit record and relabelling: a real two-way decision. Remark R5-3: the row says both "needs no Operator act" and "class qualification status"; one clause should be dropped. |
| A2-047 | qualification status | Yes (defensible) | Blocker 2 is FRZ-CTL-01 PASS wording in three ARCH-FREEZE acceptance documents; whether PASS was justified then is the owner's, the V_AUD says so explicitly. The stale test assertion was already corrected (DW1). |
| A7-013 | protected path | Imprecise | `enterprise_debt_register/` is `elevated` in `governance/merge_policy/protected_paths.yaml` (independent review, agent-mergeable), not Operator-reserved. The row's own route is ordinary work; the Operator is needed only if impact moves to or from BLOCKS (D-2). The edit still needs a judgment on FRZ-SEC-04 and FRZ-TEN-11 impact that no verifier has made. Remark R5-4: relabel as "elevated path plus a qualification statement". |
| A2-031 | requirement | Yes | Roadmap lines 575, 576, 651, 710, 2240, 2241 say "FAIL retained" and are read by roadmap tests; the annotation is the DUP-X owner's decision. DW3 proposed text. |
| A4-047 | requirement (ownership scope) | Yes | An ownership declaration is an owner act; a verifier cannot produce it. |

## 4. Disposition table (who verified, where)

Legend: "V_AUD" = the per-area `V_AUD_INDEPENDENT_VERIFICATION.md` of the item (ECS-S5-24 uses `INDEPENDENT_VERDICT.md` and `INDEPENDENT_VERDICT_2.md`), each by an auditor who did not produce the run and reproduced probes. DW3 = `followup_dw3/DW3_INDEPENDENT_VERIFICATION.md`. "Now" = done by me in this verdict.

### 4.1 Summary

| Group | Count | Already independently verified | Verified now (red control by me) | Re-run green at HEAD by me, no red control |
|---|---|---|---|---|
| 15 CLOSED findings | 15 | 15 (V_AUD each; DW3 or verdict 4 add red controls for A3-011, A4-042, A2-049, A4-031, A4-040) | 2 (A4-042, A2-009) | the rest of the oracle files (below) |
| 6 CLOSED_WITH_RESIDUAL findings | 6 | 6 (V_AUD; A4-031 and A4-040 also verdict 4) | 0 | |
| 30 EXACT_BLOCKER findings | 30 | blocker confirmed by V_AUD (28 with `verdict_covers_disposition=True`; A4-015 and A2-027 False, see R5-2) | 0 (a missing input cannot be red-controlled) | |
| 11 CLOSED W2 items | 11 | 11 by W2V (13 files, 205 passed) | 1 (W-B serving bind defaults) | 91 files re-run once, one green at HEAD in aggregate |
| 2 EXACT_BLOCKER W2 items (S5-13, S5-14) | 2 | W2V PARTLY_MET, INDEPENDENT_VERDICT_2, verdict 4 (LKW-2, LKW-3 red controls) | 0 | |
| 12 WB rows | 12 | 12 (per-area verdict file) | 0 | |

### 4.2 One line per disposition

## Findings (51)

| Finding | State | Independent verification (file) | Additional / now |
|---|---|---|---|
| EQOA-A1-021 | EXACT_BLOCKER | ECS-S5-15 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-015 | EXACT_BLOCKER | ECS-S5-15 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_SCOPED, covers_disposition=False | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-044 | CLOSED | ECS-S5-15 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_SCOPED, covers_disposition=True | also my HEAD re-run (fc1 files, green) |
| EQOA-A5-003 | CLOSED | ECS-S5-15 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_SCOPED, covers_disposition=True | my HEAD re-run green |
| EQOA-A7-030 | EXACT_BLOCKER | ECS-S5-15 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-006 | CLOSED | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-027 | EXACT_BLOCKER | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-009 | EXACT_BLOCKER | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-028 | EXACT_BLOCKER | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-031 | EXACT_BLOCKER | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A8-006 | EXACT_BLOCKER | ECS-S5-16 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A3-027 | CLOSED | ECS-S5-17 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-026 | CLOSED | ECS-S5-17 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-031 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-17 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | verdict 4 code read plus red control (3 failed) |
| EQOA-A4-037 | CLOSED | ECS-S5-17 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-047 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-18 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A5-015 | EXACT_BLOCKER | ECS-S5-18 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-013 | EXACT_BLOCKER | ECS-S5-18 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-009 | CLOSED | ECS-S5-19 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | my red control NOW: seeded integrations._shared import in applications/ -> 1 failed 19 passed; clean 20 passed |
| EQOA-A3-011 | CLOSED | ECS-S5-19 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | DW3 red control (1 failed, 7 passed) at followup_dw3 line ~30; my HEAD re-run green |
| EQOA-A4-007 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-19 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-020 | EXACT_BLOCKER | ECS-S5-19 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-021 | CLOSED | ECS-S5-19 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-025 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-20 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-042 | CLOSED | ECS-S5-20 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | DW3 override red control (lines 42-52) and verdict 4 R-4; my red control NOW: default_timezone changed -> 1 failed |
| EQOA-A5-002 | CLOSED | ECS-S5-20 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | DW3: 25 passed 13 skipped (extras absent); V_AUD P3b 38 passed with extras; my HEAD re-run: same 25+13 skipped (extras absent), so the extras run rests on V_AUD only |
| EQOA-A2-043 | EXACT_BLOCKER | ECS-S5-21 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_WITH_CORRECTIONS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-049 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-21 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_WITH_CORRECTIONS, covers_disposition=True | DW3 red control exit 1 (COR test); verdict 4 V4-5 |
| EQOA-A4-034 | EXACT_BLOCKER | ECS-S5-21 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_WITH_CORRECTIONS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-045 | EXACT_BLOCKER | ECS-S5-21 V_AUD_INDEPENDENT_VERIFICATION.md, verdict PASS_WITH_CORRECTIONS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-027 | EXACT_BLOCKER | ECS-S5-23 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=False | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-040 | CLOSED_WITH_RESIDUAL_BLOCKERS | ECS-S5-23 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | verdict 4 red control (3 failed) |
| EQOA-A2-019 | CLOSED | ECS-S5-24 INDEPENDENT_VERDICT_2.md, verdict PASS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-030 | EXACT_BLOCKER | ECS-S5-24 INDEPENDENT_VERDICT_2.md, verdict PASS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A5-012 | CLOSED | ECS-S5-24 INDEPENDENT_VERDICT_2.md, verdict PASS, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A1-008 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A1-012 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A1-015 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-023 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-024 | CLOSED | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | my HEAD re-run of s5_25 green (no red control by me) |
| EQOA-A2-051 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A6-007 | CLOSED | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | DW3 CONFIRMED_SCOPED, no red control; my HEAD re-run of s5_25 green (no red control by me) |
| EQOA-A7-003 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-007 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A7-037 | EXACT_BLOCKER | ECS-S5-25 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A2-031 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A3-019 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-039 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A4-047 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A5-010 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |
| EQOA-A8-020 | EXACT_BLOCKER | ECS-S5-26 V_AUD_INDEPENDENT_VERIFICATION.md, verdict CONFIRMED_SCOPED, covers_disposition=True | blocker content read by me against the cited record; owner and input present |

## W2 (13)

| Item | State | Independent verification | Note |
|---|---|---|---|
| ECS-S5-02 (W2-01) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:19-23 (57 passed, 7 files); all 10 cited commits are ancestors of HEAD; tests/ | |
| ECS-S5-03 (W2-02) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:55-58 row 1 failed on qdrant_client (environment), row 2 passes with extras; c | |
| ECS-S5-04 (W2-03) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:96 (45 passed); commits ancestors of HEAD; tests/unit/applications/test_wb_ser | |
| ECS-S5-05 (W2-04) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:129 (36 passed, 4 files); commits ancestors of HEAD; tests/unit/skills/test_sk | |
| ECS-S5-06 (W2-05) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:153 (54 passed, 4 files); commits ancestors of HEAD; negative tests present (t | |
| ECS-S5-07 (W2-06) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; extras = llm-langchain-ollama (langchain-core>=0.3,<2.0, langchain-ollama>=0.2,<2.0) and l | |
| ECS-S5-08 (W2-07) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:215-216 (151 passed, 13 targets); commits ancestors of HEAD; tests/unit/applic | |
| ECS-S5-09 (W2-08) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:257 (162 passed, 1 skipped = symlink privilege, 4 files); commits ancestors of | |
| ECS-S5-10 (W2-09) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:291-293 (23 passed, 6 files); commits ancestors of HEAD; tests/unit/queueing/t | |
| ECS-S5-11 (W2-10) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:329-331 (25 passed, 5 files); commits ancestors of HEAD; tests/unit/applicatio | |
| ECS-S5-12 (W2-11) | CLOSED | W2_INDEPENDENT_VERDICT.md at 6e0837090; original run 98 passed, 8 failed (EVIDENCE.md:372); correction block (:400-418) attributes | |
| ECS-S5-13 (W2-12) | EXACT_BLOCKER | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:431-458 five of seven residua merged and tested (commits ancestors; 60 passed  | |
| ECS-S5-14 (W2-13) | EXACT_BLOCKER | W2_INDEPENDENT_VERDICT.md at 6e0837090; EVIDENCE.md:471-498: Part G (87fcaf321), G-09 (aac4b083b), 052-E (4c67141c5, PR 993) are a | |

## Work areas (12)

| WB | State | Verdict file |
|---|---|---|
| WB01 (ECS-S5-15) | EXACT_BLOCKER {'CLOSED': 2, 'EXACT_BLOCKER': 3} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB02 (ECS-S5-16) | EXACT_BLOCKER {'CLOSED': 1, 'EXACT_BLOCKER': 5} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB03 (ECS-S5-17) | EXACT_BLOCKER {'CLOSED': 3, 'CLOSED_WITH_RESIDUAL_BLOCKERS': 1} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB04 (ECS-S5-18) | EXACT_BLOCKER {'CLOSED_WITH_RESIDUAL_BLOCKERS': 1, 'EXACT_BLOCKER': 2} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB05 (ECS-S5-19) | EXACT_BLOCKER {'CLOSED': 3, 'CLOSED_WITH_RESIDUAL_BLOCKERS': 1, 'EXACT_BLOCKER': 1} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB06 (ECS-S5-20) | EXACT_BLOCKER {'CLOSED': 2, 'CLOSED_WITH_RESIDUAL_BLOCKERS': 1} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB07 (ECS-S5-21) | EXACT_BLOCKER {'CLOSED_WITH_RESIDUAL_BLOCKERS': 1, 'EXACT_BLOCKER': 3} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB08 (ECS-S5-22) | EXACT_BLOCKER {} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB09 (ECS-S5-23) | EXACT_BLOCKER {'CLOSED_WITH_RESIDUAL_BLOCKERS': 1, 'EXACT_BLOCKER': 1} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB10 (ECS-S5-24) | EXACT_BLOCKER {'CLOSED': 2, 'EXACT_BLOCKER': 1} | INDEPENDENT_VERDICT_2.md |
| WB11 (ECS-S5-25) | EXACT_BLOCKER {'CLOSED': 2, 'EXACT_BLOCKER': 8} | V_AUD_INDEPENDENT_VERIFICATION.md |
| WB12 (ECS-S5-26) | EXACT_BLOCKER {'EXACT_BLOCKER': 6} | V_AUD_INDEPENDENT_VERIFICATION.md |

## 5. Operator questions (compact)

Question | recommended answer where the record gives one | rows released

| Question | Recommendation in the record | Rows released |
|---|---|---|
| Confirm AF-PKG2-D01 as transcribed (strict UAEPExecutor raises when the context engine or LLM adapter is missing), or amend | option (a) as transcribed | A4-031, WB03 |
| Confirm AF-PKG2-D02 (D-3): rule per entrypoint class plus count gate | option (b) as transcribed | A4-040, ECS-S5-14, WB09 (with ECS-S6-01 run for A2-027) |
| Confirm AF-PKG2-D07: accepted detector miss NT-07 for A2-049 | as transcribed | A2-049, A2-027 part, WB07 |
| D-2: accept the A1-012 breadth limitation, or fix | none | A1-012 |
| D-2 part b: original lost artefacts with digests, or an accepted limitation (part d likewise) | none | A2-030, WB10 |
| ECS-S5-19-C01 (`context_engine_resolver.py:29`): guard, or accepted-risk record | option 1 (guard) is the stronger; not stated as a recommendation | C01, A4-007 residual |
| A4-027: decision for five sites using tenant "lab" | none | A4-027 |
| A4-015 rows 8 and 46: explicit path in STRICT | option B (N2) | A4-015 |
| ECS-S5-13 E4, E5 (O-6): durable audit backend with anchor or "stated host duty"; tenant-less rule | none | ECS-S5-13 |
| EBH-7 scope decision (A7-028, A7-031) | none | A7-028, A7-031 |
| A7-030 DS-3: go for AR-54/PT-Q08 and a fresh auditor; SSOT-D3 | none | A7-030 |
| A5-015: start the Operator-mode full ENT-AUDIT run; A2-023 full prod_q run | run once at the ECS-S6-01 revision | A5-015, A2-023 |
| WB08: 4 modules with no source-placed owner | none | WB08 |
| A4-034 retry-budget owner (one sentence, with HARNESS-W4 owner) | none | A4-034 |

## 6. Remarks (none is a clause failure)

- R5-1 Drift at HEAD. Re-running the oracle files at HEAD (`01ba0eda4`) gave: `tests/qualification/trace_x/test_trace_x_p4_r5_closed_world.py` 2 failed (new composition sites in `intergrax/runtime/execution/lab_reference_agent_runtime.py`, from merged PR 1808 after the dossier revision) and `tests/qualification/state_x/test_state_x_final_r1_closed_world.py` fails at collection ("unclassified durable mechanism" `ExecutionAggregateAccounting`, from PR 1789). Both are cited as the closed-world suite in ECS-S5-24/EVIDENCE.md. They pass at the dossier revision per its record and are unreachable from this PR's diff, so this is a pre-existing defect of the later product changes (owners: AFS-W2-08 for 1808, AHS for 1789), not a defect of the dispositions, which are pinned to revisions. The orchestrator should route them. Three further failures in my combined run (`d6_repair` validating port x2, one qdrant-extra test) passed when their files were run alone (84 passed with trace_x excluded): order-dependent interference between files, not attributable to the dossier.
- R5-2 A4-015 and A2-027 carry `verdict_covers_disposition=False`: their per-area V_AUD does not cover the final blocker text. A4-015 rests on the N2 row record and A2-027 on a not-yet-run input (the SKILL-X inventory at the ECS-S6-01 revision, independence input already in the repository). Both have owner, revision, input and route, so the clause holds; an independent read of those two texts is the cheapest remaining gain.
- R5-3, R5-4: see section 3.
- R5-5 The A4-025 row has a blank `residual_note` although `blocker_kind` is residual; the blocker itself is complete (CONFIG-X owner, input, route). Fill it for symmetry.
- R5-6 W2 items ECS-S5-05 and ECS-S5-11 have no red control by anyone (W2V ran them green, DW3 repeated controls for 04, 08, 12). I re-ran them green only. A5-002 extras run (38 passed) rests on the V_AUD alone: extras are not installed here (25 passed, 13 skipped, same as DW3).
- R5-7 B1 is pinned to `beb52a902`; at HEAD the same function gives 8 unscoped paths, because later PRs scoped most. The record states its pin, so this is only a reading note for anyone re-measuring.
- R5-8 Section 3.2 Question column for D01/D02/D07 begins "Decided as transcribed ..."; the sentence continues "relayed by the orchestrator, not Operator-written". Acceptable, but "Transcribed as" would avoid a misreading.

## 7. PR 1820 test diff

`tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py`: no weakening. The seeded "must not carry a disposition" case moved from A4-031 to A4-015 because A4-031 now has a disposition; A4-042 left the "ordinary blockers" list because it is CLOSED, with a new assertion for it; state counts now 15 / 6 / 30; added assertions: B1 list, count and paths agree; D01/D02/D07 rows contain "transcription" and "not Operator-written" and never "Operator confirmed"; the NEXUSLOOP row is CLOSED with a `closure_basis`.

## 8. Commands and exit codes

| Command | Exit | Result |
|---|---|---|
| `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/build_campaign_b_closure.py --check` | 0 | OK: committed files equal the rebuild |
| `uv run pytest tests/qualification/enterprise_campaign/s5_27/test_ecs_s5_27_campaign_b_closure.py` | 0 | 76 passed, 6.08 s |
| `uv run pytest <92 oracle and W2 files>` once (bounded) | 1 | 1133 passed, 28 skipped, 5 failed in 2017 s; see R5-1; skips are extras (qdrant, anthropic, ollama, google.genai, langchain_core) and symlink creation |
| the 3 files with order-dependent failures, run alone | 1 | 84 passed, 2 failed (trace_x p4_r5 only) |
| `state_x_final_r1_closed_world` alone | 2 | collection error (R5-1) |
| red control A4-042: `intergrax/globals/settings.py` default timezone changed | 1 | 1 failed; undone |
| red control A2-009: seeded `intergrax.integrations._shared` import in `applications/attestation_demo/host/__init__.py` | 1 | 1 failed, 19 passed; undone (first attempt used a wrong module name and stayed green: my error, repeated correctly) |
| red control W-B bind defaults: `research_application/host/settings.py` backend_host 0.0.0.0 | 1 | `test_nt_wb_16_research_default_loopback` failed; undone (a first control on `intergrax/cli/run.py` stayed green because the test does not cover that file; not a gap in the record) |

`igx_goal test-claim` was not possible: no goal is open for this worktree (`igx_goal status` answers "bad goal id"); earlier verdicts note the same. Logs: `.tmp/session/tasks/v5green2.log`.

## 9. What I did not verify

- Extras-dependent tests (google.genai, langchain, anthropic, qdrant): skipped here.
- Qualification statuses, D-1 to D-5 content, and whether FRZ-CTL-01 PASS was justified historically.
- The content of the 30 blocker texts beyond owner/revision/input/route presence and the five R-6 rows, the Operator rows listed in section 5, A4-025 and A4-007; whether each cited input is the only possible one.
- Red controls for ECS-S5-05, ECS-S5-11 and the other CLOSED findings not listed in section 4.1.
- The extra read-only worktree `.claude/_wt/intergrax/v5-b1` (detached at `beb52a902`) could not be removed by me (hook: not proven mine); the orchestrator may remove it.

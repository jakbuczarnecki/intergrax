# ECS-S1-16: independent qualification statement V4 (V-AUD, C-AUD)

**AI session, not an external audit** (OPD-116; it holds for this final candidate only and is no precedent).

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16, 1.8a, 1.8b)
- Verified revision: `a506e17367c579f60a3123702c3efc3cd94a66e7`, the qualification candidate on `origin/ec-integration`. `origin/development` at the time of the check: `277d417a70050850833c078bab1818be92d36145`, an ancestor of the candidate.
- After the runs started, `origin/ec-integration` moved to `b261ada32f` (two record commits, three files under `docs/`, no product, test or gate path). This statement does not judge `b261ada32f`.
- Date: 2026-12-26. Platform: Windows, Python 3.12, pytest with `-p no:randomly`, no xdist, no Docker, each group through `scripts/hooks/igx_bounded.py`.

## Overall verdict: NOT ACCEPTED

| Clause of the Acceptance | Verdict |
|---|---|
| 1. Each of the five areas names exactly one accountable owner | **MET** |
| 2. OTLP, P2C and strict GCA lifecycle results hold on the product-final revision | **Met on the candidate, waits only for publication** |
| 3. Every binding R19 element has evidence, including an independent qualification statement | **NOT MET** (element 2; element 9 as written) |

Under 1.8b the item could at most be "qualified but not accepted" before publication. It is not qualified, because clause 3 is not met.

## Independence and limits

I wrote none of the earlier evidence, product code or tests, and I changed none of them. I am a sub-agent of the campaign session: the session that briefed me also coordinated the work I judge, I share its GitHub login, and it told me what had changed and what to check. My context was compacted once during the item. This is separation of agent context, not a review by a third party.

## Runs made by me at `a506e17367`

| Set | Content | Exit | Result | JUnit XML SHA-256 |
|---|---|---|---|---|
| A | OTLP, P2C, strict GCA lifecycle, fail-closed endpoint (EVIDENCE.md section 2) | 0 | 98 passed, 1 warning | `3a7b8cefe3e07216cdd1e8d3783ebf4a74fd1f0219d554a1aeb0f380720dbed6` |
| B | authenticated strict GCA, 16 files | 0 | 149 passed, 1 warning | `8edf6a45ec47d0df71def3566d5d2e4ed4517c17e0d7c003356a6d91f27ea4ef` |
| G | replay-x gates and the ENT-AUDIT impact map, 5 files | 0 | 375 passed | `68a2ff57221fea3b47957b0cba366a05478fe6d8408f8f549cd151ad2b3dd346` |
| R | `test_roadmap_replay_x_row_head_freshness.py` | 0 | 16 passed (2973 s) | `59107ddd9bcb064805c834f7e134943ddd445121f4cace2904024092e0655ee2` |
| D | the 8 test files added or changed by D6-11 (replay-x excluded) | 0 | 85 passed | `5e363aa0698134cdcf68a8debad06a27df000f535aacfe6f72549c63c8bcce74` |
| Q | Campaign C dossier gate (R16) and three PDC impact-map tests, 4 files | **1** | **4 failed, 79 passed** | `acb02d43f6b5dc8c274e76a65dcc39d9d88bfb174fa7277521d82973b6988e8a` |

No set reported a skipped test in its summary. The logs and XML files are local (`.tmp/session/s1-16-v4/c2/`) and are not committed.

The three tests that were red in G at the earlier candidate `21aba1987b` (`prod_delta_empty_since_dup_x`, `closure_counters_computed`, `b6_r2_reconciliation_zero`) pass here.

Set Q failures:

- `test_ecs_s5_32_campaign_c_dossier.py::test_committed_output_equals_builder_output`: the committed dossier does not equal the builder output. `ECS-S3-05/FINAL_INDEPENDENT_CHECK.md` on `b261ada32f` records the same failure, its cause (a new M3 pin on `development`) and a repair in `0662986b13`. I did not run the repaired revision.
- `test_p6_impact_map_coverage.py`, `test_p6_impact_tier3_root_rule.py`, `test_xd_12_evol_ent_audit.py`: "46 PDC-touched product modules map to no check". `ECS-S5-40/BLOCKS_VERIFICATION_RECORD.md` records the same assertion and names the owner (PDC-X impact map). I made no baseline run.

## Clause 1: owners

| Area | Accountable owner | Source |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | `EC19_EVIDENCE_RECEIPT.md`, "Owner bindings" |
| Compatibility / replay | `COMPAT-X` (`ROADMAP-REPLAY-X` supplies evidence, it is not a second owner) | same |
| W4 | `ARCH-FREEZE` | `OPERATOR_DECISIONS_2026-12-14.md`, OPD-04, which lists "Area W4" |
| Evidence debt | `QUAL-X` | receipt |
| Strict GCA | `PROD-Q` | receipt |

All five ids are in `owner_vocabulary.proposed.json` (status `CONFIRMED`); I read them there.

On W4 I read OPD-04 as the deciding authority binding one owner to the area. `ECS-S1-16/OPD_04_W4_OWNER.md` left clause 1 to this statement. The relayed confirmation of the ARCH-FREEZE session in that note is not an Operator decision and I do not rely on it. `ARCH-FREEZE` also carries 54 of the 186 W4 findings; that share is not the basis, and the owners of single findings are unchanged. The receipt's table still shows `EC-09 / B2 owner` (finding V4-2).

## Clause 2: lifecycle results

A and B pass on the candidate, which carries the D6-11 product change. The product-final revision is confirmed only when the published product tree equals the qualified tree (1.8b, Publication path, Evidence). If publication changes a product path these sets depend on, they are run again.

## Clause 3: the R19 elements

"Waits for publication" means met on the candidate and not yet true of `development`.

| # | Element | Result | Basis |
|---|---|---|---|
| 1 | Write set accounted, no unaccounted product change | Met on the candidate, waits for publication | G and R green with the RP10 and RP11 rows |
| 2 | Required quality and security gates pass | **NOT MET** | Set Q red at the candidate. No GitHub workflow run and no pull request exists for `ec-integration` (`gh run list`, `gh pr list` returned empty), so the required checks have not run on the candidate. The OPD-131 CI run is not made |
| 3 | Identifiable revision | MET | `git rev-parse HEAD` |
| 4 | Results traceable to their revision | MET | revision, exit codes, counts and digests above |
| 5 | Code and evidence on the integration branch (`development`, C21) | Waits for publication | the candidate is only on `origin/ec-integration` |
| 6 | Evidence bound to the published revision (C11) | Waits for publication | same |
| 7 | Evidence revisions are ancestors | Met on the candidate, waits for publication | `merge-base --is-ancestor` exit 0 for `893ad988b 33214c615 73591e5d2 f581b4321 8ddbff35a a3ca48420 b1eac1bef c7a5253b7 21aba1987b ef79ae447d 277d417a70 ff56e98fb3 bf91b43365`. Publication must be a merge commit (OPD-133). Evidence of other items was not rechecked by me |
| 8 | History stays resolvable | MET | the candidate is reachable from `origin/ec-integration`; the branch has to stay until publication |
| 9 | No required gate bypassed | **NOT MET as written**; the exceptions are recorded (OPD-127) | see below |
| 10 | Independent qualification evidence | Met on the candidate, waits for publication | this statement |

### Element 9: the bypass audit

Method as before: `audit_no_gate_bypass.py` unchanged, over the full campaign range up to `277d417a70` (877 first-parent commits: 863 CLEAN, 14 not clean), plus my own `gh pr view` check of 140 commits (every unusual shape and every ninth plain squash of the range after `3b6cfd043`). The six excepted merges that check did not sample I read one by one with `gh pr view`. The range after `3b6cfd043` is in `NO_GATE_BYPASS_AUDIT_V4.jsonl` (479 rows: 465 CLEAN, 14 not) and its summary file.

- The six commits added since `27efc893fd` (#2345, #2346, #2347, #2349, #2350, #2351) are CLEAN.
- OPD-127 matches my data: required `ci-smoke` red on #2058, #2059, #2060, #2285, #2286, #2287; `held-path-freeze` red without a required red on #2225, #2227, #2228, #2231, #2233, #2293, #2301, #2330. No other merge is not clean.
- Not named in OPD-127: #2231 also had `governance-fast` red and #2330 also had `arch-freeze-manifest-drift` red. Both checks are informational in the policy (finding V4-4).
- All commits with an `ECS-` subject in the range (95 of 95) are CLEAN. The 14 are not Enterprise Campaign deliveries by subject.
- OPD-127 records these as exceptions, "**not** as clean", and its record states that it sets no qualification status. Six merges entered `development` with a required check red, so "no required gate is bypassed" does not hold for the campaign history. I do not turn an exception into a pass.
- OPD-127 also says the final CI run checks the state of the dependencies. That run is not made.
- The 38 commits from `277d417a70` to the candidate are integration-branch commits without pull request or workflow run. That is no bypass (nothing has been published), and it is not evidence that a gate passed (element 2). The merge `a506e17367` resolves conflicts by hand in three COMPAT-X files under `tests/` and two records.

## D6-11 product diff (`ac8ff93c4b..bf91b43365`, `intergrax/`)

I found **no weakened tenant or STRICT control**, no HIGH and no MEDIUM finding.

- `tenant_scope_denial_reason`: compared with the earlier rule, no request-and-resource pair moves from deny to allow. A tenant request on a resource without a tenant is now denied. It is allowed only with `resource_is_global`, which was allowed before as well. A global resource that names a tenant is denied.
- `resource_is_global` is a strict boolean, default false. A search of `intergrax/`, `agents/`, `applications/` found no producer that sets it.
- The graph context path now applies the block of a context-build hook and fails the node; before, the result was ignored.
- Set D: 85 passed. Set A and B (strict GCA): passed.

| Id | Severity | Observation |
|---|---|---|
| D-1 | LOW | `MiddlewarePipeline.run_before` returns at the first non-allow result. After a `MODIFY`, `context_manager` continues, and the later middleware and registry hooks of that point are not consulted; the UAEP path blocks on `MODIFY`. Not a regression (all results were ignored before) |
| D-2 | LOW | The intake denial reason names both tenant ids. Not a regression: the earlier verification report returned the same pair. Whether it reaches the caller was not traced by me |
| D-3 | INFO | At the run-level hook points the resource tenant is now the request tenant itself, so the check there cannot fail. These points passed before too |

## Findings

| Id | Severity | Finding | Owner | Closes it |
|---|---|---|---|---|
| V4-1 | HIGH | Element 2: R16 dossier gate and three PDC impact-map tests red at the candidate; required checks and the OPD-131 run not made | Campaign orchestrator (R16, CI run); PDC-X (impact map) | A candidate on which R16 passes, the PDC failure is fixed or ruled outside the required gates by the deciding authority, and the OPD-131 run is green; affected sets run again |
| V4-2 | LOW | `EC19_EVIDENCE_RECEIPT.md` still binds W4 to `EC-09 / B2 owner` | ECS-S1-16 producer | The current owner table names `ARCH-FREEZE` |
| V4-3 | HIGH | Element 9 does not hold as written; OPD-127 records exceptions and sets no status, so the item has no rule to pass it | Operator | A decision stating whether OPD-127 satisfies element 9 for ECS-S1-16 acceptance, or which range the element covers |
| V4-4 | LOW | OPD-127 does not mention the informational red checks of #2231 and #2330 | Campaign orchestrator | A note in the record |
| V4-5 | LOW | The COMPAT-X five were not run by me and I have no result for this revision; the merge `a506e17367` edited three COMPAT-X files under `tests/` | ECS-S2-01 | A recorded run of the five files at the candidate that is published |
| V4-6 | LOW | Clauses 2 and 3 (elements 1, 5, 6, 7, 10) wait for publication | Campaign orchestrator (OPD-133) | Merge-commit publication with an unchanged product tree, or a rerun of the affected sets |

Earlier findings: W-1 (W4 owner) is closed by the clause 1 judgement; W-2 (set D of V3, COMPAT-X) is not reassessed here (V4-5); W-3 (replay-x red) is closed by G; W-4 (the five not named) is closed, the files are `tests/qualification/compat_x/test_compat_x_{pdc_x_p7_repin_delta,event_evolution_r3_r1_gates,rp4_pin_negatives,versioning_r1_r3_identity_gates,versioning_r1_r5_semantic_identity_reconciliation_gates}.py`; W-5 (revision not pinned) is closed for the candidate, which this statement names.

## What I did not verify

The COMPAT-X five; the full regression, `ci-smoke` and `boundary-gates`; the OPD-131 and OPD-132 runs; `b261ada32f`; the evidence of other items; the commits outside the `gh pr view` sample beyond what the audit script read; enforcement by GitHub rulesets (the rollup also keeps only the latest run per check). Nothing here is a pass for something not run.

# ECS-S1-16: independent qualification statement V3 (V-AUD, C-AUD)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16, acceptance lines 436-448, R19)
- Subject: [EVIDENCE_V3.md](EVIDENCE_V3.md), merged as #1737 (`c7a5253b7`), against [INDEPENDENT_VERDICT.md](INDEPENDENT_VERDICT.md) (V-1..V-7).
- Verified revision (HEAD): `3b6cfd043e6c9dada58194223d0c5883e45b07fe` (`git rev-parse HEAD` after `git switch -C ecs-s1-16-v3 3b6cfd043...`; equals `origin/development` at fetch).
- Platform: Windows, Python 3.12.11, pytest 8.4.2, `uv run pytest -p no:randomly -v -rs`, no xdist, no Docker.

**Overall verdict: NOT ACCEPTED.** Clause 1 BLOCKED on the W4 owner; clause 2 MET for OTLP, P2C and strict GCA (A and B green on HEAD) but the product-final revision is not pinned and required gate set D is red; clause 3 NOT MET (elements 2 and 10).

## Independence and limits

I wrote none of the evidence, product code or tests. I reran the runs and rebuilt the audit sample with my own script (`.tmp/v3/sample.py`, read-only git and `gh pr view`). Limit: I am a sub-agent that received the producer's claims in the brief and share the GitHub login; this is separation of agent context, not a `review-record`.

## Runs (one combined run, HEAD `3b6cfd043`)

Command: `uv run python scripts/hooks/igx_bounded.py run --name s116v3 --limit 1800 -- uv run pytest -p no:randomly <explicit files> -v -rs`. 35 files (set A with the `s1_03` directory expanded to its two files, set B, five compat_x files). Exit code 1 (the compat_x files), 383 s, **342 passed, 14 failed, 1 warning**. Log: `.tmp/session/tasks/s116v3.log` (not committed).

| Set | Files | Exit | Result |
|---|---|---|---|
| A (EVIDENCE.md section 2: OTLP, P2C, strict GCA lifecycle, fail-closed endpoint) | 12 | all passed | **98 passed** (matches 98) |
| B (authenticated strict GCA, 16 files) | 16 | all passed | **149 passed** (matches 149) |
| D (COMPAT-X, five files, see below) | 5 | red | 95 passed, **14 failed** |

Sum 98 + 149 + 95 = 342. No failure outside D. Number differences: none for A and B. I reran A and B together with D in one pytest process; exit 1 is caused by D only.

Set D file choice: REPIN_5.md section 7 names "COMPAT-X five" without paths. I took the five compat_x files REPIN_5.md names or that the RP4/RP5 commit (`bee0afd05`) changed: `test_compat_x_pdc_x_p7_repin_delta.py`, `test_compat_x_rp4_pin_negatives.py`, `test_compat_x_versioning_r1_gates.py`, `test_compat_x_persisted_r2_p0_gates.py`, `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py`. This mapping is my reading; if the owner meant other files the result for them is not covered.

### Set D failures (all 14)

- `test_compat_x_pdc_x_p7_repin_delta.py`: 6 (balanced substitution, every added surface/exclusion present, nothing unclassified, current-head inventory gate at the repinned counters, legacy projected pin, remainder fingerprint).
- `test_compat_x_rp4_pin_negatives.py`: 4 (`test_the_pinned_exclusions_are_satisfied_by_the_inventory` and three parametrised RP5 exclusion pins).
- `test_compat_x_persisted_r2_p0_gates.py`: 3 (closed-world inventory gate, mechanical discovery counts, adversarial redis classified).
- `..._r1_r5_semantic_identity_reconciliation_gates.py`: 1 (`test_cx_r1_r5_closure_mechanical_inventory_and_delta`).
- Assertion values seen: `7600 == 7597` (raw candidates, measured 3 above the RP5 pin), `1999 == 1996` (semantic surfaces), `521 == 519`, `14 == 0`, remainder fingerprint `c6256fb6... != f7985729...`, raw candidate tuple not empty.

Attribution: REPIN_5.md pinned 7597 raw candidates at base `564af5d48` and states itself that it is not chased on later `development` (its section 7 records the replay gate as RED there and COMPAT-X as pinned only at that base). Between `564af5d48` and HEAD seven product commits changed `intergrax/agents/applications`: `a473a6c87` (#1796 AHS-XP-07), `988423ae3` (#1834 AHS-XP-04), `835dadafe` (#1831 AFS-W2-08-P56), `577e62b78` (#1837 AHS-XP-03), `5c10fa9d4`/`1fd30668f` (ECS-S5-34-T1), `67b261562` (#1842 AHS-XP-02), `3b6cfd043` (#1835 AHS-XP-01). The +3 raw candidates arise in this range; I did not measure which commit added which candidate (not bisected), so the exact commit is not attributed. The re-pin owner is COMPAT-X (ECS-S2-01 re-pin item); the producing owners are the items above. Red stays red; ECS-S2-01/GATE_VERDICT.md is not cited.

## Findings V-1..V-7 of the previous verdict

| Id | State | Evidence |
|---|---|---|
| V-1 W4 owner | **OPEN** | No Operator decision record exists on HEAD naming a W4 owner (`git grep` over qualification, coordination: only generic hits; `W4_OWNER_DERIVATION.json` is the same histogram, 186 findings, 43 owners, `ARCH-FREEZE` 54). EVIDENCE_V3.md also says open. |
| V-2 independent statement | **PARTLY** | This statement is the new one; it is NOT ACCEPTED, so element 10 is not met by an accepting statement. |
| V-3 impact map | **RESOLVED** | `git grep` on `intergrax/platform/enterprise_audit/impact_map.py` and `changed_since_impact_map.v1.json` shows no entry for `sqlite_provider_invocation_store`, `provider_invocation_lifecycle`, `policy_learning_approval` (default deny restored); test `test_unproven_runtime_modules_stay_default_deny` exists at `tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py:211`. I did not run that file (not in the brief's required test set; its exit is the producer's claim, 12 passed). |
| V-4 compat-x / revision | **OPEN** | Set D red on HEAD (above). Evidence V3 branch commits `3d33bb950`, `9ec5ae046` are not ancestors of HEAD (squash `c7a5253b7` is, exit 0); sets A and B are now rerun on HEAD, which resolves the pre-merge-revision part only. |
| V-5 CRLF | **RESOLVED** | `git ls-files --eol` for the replay-x row files: `i/lf w/lf`. |
| V-6 allowed head | **RESOLVED (not rechecked in depth)** | EVIDENCE_V3 cites row head `3d33bb950`; I did not rerun the replay-x gate files, so the head check itself is not independently verified. |
| V-7 audit range | **RESOLVED for the stated range, extended by me** | Audit to `2bfbe6943`; I checked the 103 first-parent merges after it (below). |

## Clause 1: five areas, exactly one accountable owner: BLOCKED on the W4 owner

| Area | Owner | Verdict |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | one owner, as in EVIDENCE.md section 1 (vocabulary id) |
| Compatibility / replay | `COMPAT-X` | one owner (`ROADMAP-REPLAY-X` supplies evidence) |
| Evidence debt | `QUAL-X` | one owner |
| Strict GCA | `PROD-Q` | one owner |
| W4 | none bound | **BLOCKED** |

I re-read the table and did not re-derive the four vocabulary ids against `owner_vocabulary.proposed.json` in this run (taken from the earlier verdict, which checked them).

Exact blocker for W4: missing input = one accountable owner id from the confirmed owner vocabulary for the W4 area (186 findings, 186 register rows, 43 distinct owners; no single owner is confirmed for the area); who decides = the Operator (DP-47 named assignments, C-DEC); revision = HEAD `3b6cfd043` has no such record; unblocking input = an Operator decision record naming one vocabulary id that the next evidence record cites. This statement does not choose the owner, and the plurality (`ARCH-FREEZE` 54 of 186) is not one.

## Clause 2: lifecycle results on the product-final revision: MET for the results, with a pinning condition

A and B pass on HEAD (98 and 149). The product-final revision is not pinned in a record: any later product change invalidates the result (Q6), and `development` product code moved after `c7a5253b7`. Condition for MET: HEAD stays the product-final revision or A and B are rerun. Set D (R19 element 2) is red, so this clause is not accompanied by an all-gates-green revision.

## Clause 3: every binding R19 element: NOT MET

| # | Element | Claim | What I did | Result |
|---|---|---|---|---|
| 1 | Write set accounted | EVIDENCE_V3: met on branch, run R shows an unscoped `#1730` path | Did not rerun replay-x files. REPIN_5.md section 7 states 22 plus 9 unrowed/stale product paths of other owners at its base and `1fd30668f`, so the replay gate is red upstream | **NOT MET** (open, owner AFS-W2-08-P53 / ARCH-FREEZE, per REPIN_5.md; not verified by me) |
| 2 | Required gates pass | Not claimed | Ran set D | **NOT MET**: 14 failed on HEAD, owner COMPAT-X re-pin; replay-x red per REPIN_5.md |
| 3 | Identifiable revision | HEAD `3b6cfd043` | `git rev-parse` | MET |
| 4 | Results traceable | Commands, exit codes, counts | Section Runs | MET |
| 5 | Code and evidence on integration branch | `c7a5253b7` | `merge-base --is-ancestor c7a5253b7 HEAD` exit 0; HEAD = `origin/development` | MET for code; this statement only once merged |
| 6 | Evidence bound to published revision | `origin/development` | `git fetch`, HEAD equals it | MET |
| 7 | Ancestry | Evidence revisions are ancestors or rerun | `merge-base --is-ancestor <sha> HEAD`: exit 0 for `893ad988b 33214c615 73591e5d2 f581b4321 8ddbff35a a3ca48420 b1eac1bef da692d36e 11896252c 67c506525 38e947003 aa63f4585 b791a25aa 4cc2afcb9 54615418b 2bfbe6943 564af5d48 01ba0eda4 65338a36b 1fd30668f c7a5253b7`; exit 1 for `4deb64a5c b286cac6d f239f70ff 60e7d0f6c 24e8a6f10 3d33bb950 9ec5ae046` (pre-squash branch heads; their results are superseded by reruns A and B on HEAD, and #1737 squash `c7a5253b7` is an ancestor) | MET (non-ancestors are rerun or superseded) |
| 8 | History resolvable | Revisions resolve | Ancestor revisions resolve in `git`; non-ancestors are branch heads not needed by a result | MET |
| 9 | No gate bypass | 295 of 295 CLEAN to `2bfbe6943` | Own sample and extension below | MET for the policy's required set to HEAD |
| 10 | Independent evidence | Pending | This statement, verdict NOT ACCEPTED | **NOT MET** (no accepting statement) |

### No-gate-bypass audit, own work

- Sample: 30 merges from `NO_GATE_BYPASS_AUDIT_V3.jsonl`, excluding the 15 PRs the earlier verdict sampled (every sixth remaining row, offset 1). For each: `git rev-parse <merge>^1:governance/merge_policy/protected_paths.yaml` equals the row `policy_blob`; `gh pr view` shows state MERGED, `mergeCommit` equal to the merge sha, `headRefOid` equal to the row `pr_head_sha`, and both required checks (`Regression gate / ci-smoke`, `boundary-gates / boundary-gates`) SUCCESS. **30 of 30 match.**
- Extension: all 103 first-parent commits `2bfbe6943..3b6cfd043` (102 single-parent, 1 two-parent): PR number from the subject, `gh pr view`: all 103 MERGED, merge commit equal, both required checks SUCCESS; policy blob equal to `42c89fd1b` in all 103 and at HEAD (unchanged since the audit). **103 of 103.** The audit script itself was not rerun by me.
- Limits unchanged: rollup holds the latest run per check, a re-run hides an earlier red; the `development` ruleset requires no status check, so this shows guard behaviour, not enforcement. 25 commits lack the guard sentence (listed in the summary); I did not check them individually beyond the sample.

## Findings of this statement

| Id | Severity | Finding | Owner | Closes it |
|---|---|---|---|---|
| W-1 | HIGH | W4 has no bound owner | Operator | Decision record naming one vocabulary id |
| W-2 | HIGH | Set D red on HEAD: 14 failures, raw candidates 7600 vs pin 7597, produced by product commits after pin base `564af5d48` (not bisected) | COMPAT-X (re-pin, ECS-S2-01); producing items listed above | Re-pin at a revision, rerun D to exit 0 |
| W-3 | MEDIUM | Replay-x gate red upstream on the pending paths of other owners (REPIN_5.md section 7); I did not rerun it | ARCH-FREEZE (AFS-W2-08-P53), per REPIN_5.md | Rows for the pending paths, rerun gate files |
| W-4 | LOW | "COMPAT-X five" is not defined by file path in REPIN_5.md | ECS-S2-01 | Name the files |
| W-5 | LOW | Product-final revision still not pinned in a record | Orchestrator | A record naming it, rerun A and B if product code changes |

## Verdict per acceptance clause

| Clause | Verdict |
|---|---|
| 1 five areas, one accountable owner each | **BLOCKED on W-1 (Operator decision for W4)**; four areas have one owner each |
| 2 OTLP, P2C, strict GCA lifecycle results on the product-final revision | **MET** on HEAD `3b6cfd043` (A 98, B 149 passed), conditional on W-5 |
| 3 every binding R19 element, incl. independent statement | **NOT MET** (elements 1 and 2 open, element 10 not accepting) |
| Overall | **NOT ACCEPTED** |

## What I did not verify

The four vocabulary owner ids against the vocabulary file; `test_changed_since_impact_map.py` and the replay-x gate files (not run); the audit script rerun; guard-sentence-less commits individually; the exact commit that added the three raw candidates; PR-time behaviour of non-required jobs; ECS-S2-01/GATE_VERDICT.md (another verifier; not cited). Nothing here is PASS for something not run.

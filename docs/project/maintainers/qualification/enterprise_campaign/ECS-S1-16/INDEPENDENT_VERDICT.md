# ECS-S1-16: independent verdict on evidence record v2 (V-AUD, C-AUD)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S1-16, 1.7, 1.8, C-DOC, C-AUD)
- Object: PR 1657, branch `ecs-s1-16-closure`, head `24e8a6f10b56299933813125a7300232703a901d` (checked with `git rev-parse` after `git switch -C verify-s1-16 FETCH_HEAD`). Claimed product-final revision of the record: `60e7d0f6c`; `git diff --stat 60e7d0f6c 24e8a6f10` shows one file (EVIDENCE_V2.md), no product or test file.
- Development at verification: `24a990d15` (`git diff --stat 16533be31 24a990d15 -- intergrax agents applications` is empty); the only product path in the unscoped delta since the replay-x re-pin base `4cc2afcb9` is `sqlite_provider_invocation_store.py` (#1649).
- Platform: Windows, Python 3.12, `.venv` python `-m pytest -p no:randomly`, no xdist, bounded runs, named files once.

**Overall verdict: NOT ACCEPTED.** Clause 1 FAIL, clause 2 FAIL, clause 3 FAIL.

## Independence and its limits

I did not write the record, the product change or the tests. I reran every claimed result and recomputed the audit and the owner histogram. Limits: I am a sub-agent of the same orchestrating session family as the producer, got the producer's claims in my brief, and share the GitHub login. This is separation of agent context, not a `review-record` and not host or login independence. The earlier INDEPENDENT_STATEMENT.md is not reused (clause 3).

## Clause 1: five areas, exactly one owner each: FAIL

| Area | Value | Verdict |
|---|---|---|
| Observability | `DOMAIN:OBSERVABILITY` | PASS (unchanged from the earlier statement's check) |
| Compatibility / replay | `COMPAT-X` | PASS |
| W4 | `ARCH-FREEZE` (derived) | FAIL: needs an owner decision |
| Evidence debt | `QUAL-X` | PASS |
| Strict GCA | `PROD-Q` | PASS |

W4 derivation is not sound. Recomputed (script of my own, `.tmp/v/w4.py`, output equal to `W4_OWNER_DERIVATION.json`): 186 findings, 186 register rows, 186 CONFIRMED, 43 distinct owners; `ARCH-FREEZE` 54 of 186 (29 %), `OPERATOR` 35. Defects: (a) a plurality is not an accountable owner of the area; the other 132 findings are confirmed to other owners, so "exactly one" is contradicted by the register the derivation cites. (b) The supporting citation misreads the specification: line 44 (S-D) says "residue of EC-10..EC-13 delivered by ARCH-FREEZE", a different item from "R13 (186 W4 findings, EC-09)"; line 494 routes 174 of the 186 to EQO-W4-02..05 and the other 12 to ECS-S5 tasks. (c) The record itself concedes "no record names one owner for the W4 area". Only the Operator can bind it (DP-47 named assignments; D-2). Smallest repair: an Operator decision record (C-DEC) naming one vocabulary id; the record must then cite it, not a histogram.

## Clause 2: lifecycle results hold on the product-final revision: FAIL (results green, revision not final)

Reruns at head `24e8a6f10` (product tree identical to `60e7d0f6c`):

| Set | Exit | Result |
|---|---|---|
| A: OTLP, P2C, strict GCA lifecycle, fail-closed endpoint (EVIDENCE.md section 2 list) | 0 | 98 passed, 1 warning |
| B: authenticated strict GCA (ECS-S1-13 list) | 0 | 149 passed, 1 warning |
| C: harness_01, prod_q package B, xd12 | 0 | 67 passed, 1 warning |
| replay-x mechanical + ec03 disposition + changed-since impact map | 0 | 59 passed |
| compat-x repin-delta | 1 | 21 passed, 4 failed |

The OTLP, P2C and strict GCA results themselves reproduce. But the evidence is at `60e7d0f6c`, a branch commit that is not on `development`. By 1.7 the product-final revision is the one after the last EC product change; this PR contains product changes (`impact_map.py`, its JSON), so the product-final revision is the post-merge revision, which does not exist yet, and the evidence is at a pre-merge revision of the same tree, not at it. Still open: (1) rerun or re-bind A/B on the merge result; (2) compat-x red (below) keeps R10..R12 / S2 and the gate set unmet on every revision containing #1649; (3) the F-2 product change is not proven (below), so "last product change" may change.

## Clause 3: every binding R19 element has evidence: FAIL

- Element 2 (required gates pass): not met, compat-x 4 failures (below). The record says so itself.
- Element 1 (write set): the product change has no demonstrated red test (below); the replay-x row is true but the CRLF churn is unexplained (below).
- Element 9 (no gate bypass): PASS for the policy's required set; reproduced (below).
- Element 10 (independent statement): INDEPENDENT_STATEMENT.md does not apply: its subject is EVIDENCE.md of head `f239f70ff`, qualified revision `38e947003`, verdict NOT ACCEPTED on findings F-1..F-6; the current content (EVIDENCE_V2.md, new owner derivation, new product change, new audit) did not exist. EVIDENCE_V2 itself lists element 10 as pending. This verdict is the only statement on the current content, and it is NOT ACCEPTED, so the element is not met.
- Elements 3..8: PASS as far as checked (head SHA verified, base and merged `aa63f4585` on `origin/development`; PR checks at head all SUCCESS: ci-smoke, boundary-gates, ent-audit-pr-gate, governance-changes, held-path-freeze and others).

## Product change: impact_map.py and JSON

- Correct and fail-closed? Not shown. Six exact-file entries (provider_invocation_lifecycle, recovery_execution_validation, sqlite_provider_invocation_store, orchestration_consequential_effect_reliability_boundary, adaptation_executor, policy_learning_approval). Before: `check_ids_for_changed_path` gives 0 ids for each at `development` (probe `.tmp/v/probe.py`); an unmapped product path escalates CHANGED-SINCE to the FULL check set (`changed_since.py` lines 176-193). After: 7 to 9 ids. So the change turns a fail-closed FULL escalation into a narrowed selection. Sibling entries for later waves use "FULL impact"; these do not. The chosen ids are plausible but the sqlite store is referenced by prod_q and GCA tests while no selected id is a strict-GCA gate (the manifest has none), so narrowing is a real loss of selection.
- Red without it? No. At `origin/development` (`24a990d15`, no mapping) `test_changed_since_impact_map.py` passes (11 tests; the only failures in that run are three replay-x tests). With the development JSON map loaded on the branch tree, `unmapped_fail_closed_paths` over the 7711 changed paths is empty (`.tmp/v/probe2.py`). `_FAIL_CLOSED_PREFIXES` cover platform paths only, so these runtime paths never trip that test. The PR adds no test. The record's claim that the test "failed on six modules" is not reproducible on current development (it may have held on the stale base `b791a25aa`). C-PROD / Q3 (red-first, negative case) is not met.
- Severity: MEDIUM (unneeded and unproven narrowing of a default-deny). Smallest repair: drop the six entries and the JSON hunks, or make them FULL-impact like the siblings and add a test that asserts the selected set for these paths.

## Replay-x disposition row (`_prod_delta_disposition.py`)

- Against the #1649 diff (`b7cc95a8b`, one commit, one file): tenant required for reads (`_require_tenant`, both getters), conflict for an existing invocation id under another tenant (intent and outcome), in-place schema 1 to 2 migration with the empty marker for legacy rows (read queries filter `AND tenant_id = ?`, so legacy rows are invisible to a tenant). Payload encoding and ordering lines are untouched. Every statement is true. The evidence path `test_afs_w3_18_provider_invocation_tenant.py` exists. The head `aa63f4585` is an ancestor of the branch and contains #1649; the regression evidence was run at `60e7d0f6c`, a merge of it ("run green at aa63f45" is approximate: LOW).
- Gate effect: without the row, `development` is red on `test_replay_x_prod_delta_empty_since_dup_x` ("intergrax: [sqlite_provider_invocation_store.py]"), `test_replay_x_closure_counters_computed` and `test_replay_x_b6_r2_reconciliation_zero` (reproduced at `24a990d15`); with it, 59 passed. Widening: the row scopes that one path (path-exact membership in `REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS`); the new allowed head only widens what a future row may cite, since the head check is per row and no other row uses it. It is not bound to the path (LOW). Any further change to the same path is now invisible to the unscoped gate (inherent to all scoped rows).
- After merge, new unscoped path from the PR's own product change? No: `impact_map.py` and the JSON are already scoped rows (`_pre_ent_l3_prod_delta.py` lines 97 and 109, `_w06_eqo_prod_delta.py` lines 552 and 564). `git diff --name-only 4cc2afcb9..HEAD -- intergrax agents applications` lists exactly those three paths. But the scoped status means later edits there also pass unseen.
- Finding: the file was committed with CRLF line endings; `origin/development` has LF, so the diff is 205+/183- for a 22-line change (`git diff -w` shows 22 additions). LOW; smallest repair: restore LF so the diff is the real 22 lines.

## No-gate-bypass audit

`audit_no_gate_bypass.py --head b791a25aa --out-dir .tmp/v/audit`: exit 0, `{"first_parent_commits": 214, "verdicts": {"CLEAN": 214}, "distinct_policy_blobs": 2}`; sorted JSONL rows and the summary JSON are identical to the committed files (empty diff). Recomputed from the rows: 214 rows, 211 single-parent, 3 two-parent, all 214 with `ci-smoke` and `boundary-gates` SUCCESS, one required set in all rows, 16 rows with informational non-green, 23 without the guard sentence, 213 distinct PRs (#1438 twice, as recorded). Sample of 15 rows (index 3, 17, ..., 199 step 14): for each, `git rev-parse <merge>^1:governance/merge_policy/protected_paths.yaml` equals `policy_blob`, `git log -1` subject equals, the commit is on the first-parent line, and `gh pr view` shows the same head SHA, state MERGED, merge commit equal, and both required checks SUCCESS: 15 of 15 match (PRs 1644, 1630, 1619, 1601, 1558, 1578, 1564, 1548, 1497, 1464, 1507, 1496, 1484, 1438, 1445). PASS for the stated range. Gaps (LOW): the range ends at `b791a25aa`; 8 first-parent merges up to `16533be31` are not audited, although the evidence is bound to a tree that includes `aa63f4585`. The `development` ruleset requires no status check (the record admits it), so this proves guard behaviour, not enforcement.

## compat-x: producer attribution to #1649 confirmed

Failing node ids run alone at `origin/development` `24a990d15` (branch `verify-s1-16-dev`, then switched back): exit 1, 4 failed in 36.72 s, the same four as on the PR branch (21 passed, 4 failed there):

- `test_the_legacy_projected_pin_matches_the_reconciliation_closure`: `AssertionError: assert 1989 == 1987`
- `test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory`: `assert '7d517b618ab0...cc2accc96e913' == '0254fbb90c80...7f407820ca75f'`
- `test_the_current_head_inventory_gate_is_green_at_the_repinned_counters`: `assert ('raw_candida...ba5d0a27337)') == ()`
- `test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation`: `assert 7585 == 7583`

So the reds exist at `development` without this PR's changes; #1649 is the only intergrax change after the pin base (`git log 4cc2afcb9..origin/development -- intergrax agents applications` shows only `b7cc95a8b`). A separate item must re-pin. The record's "open observation" (five failures at `4cc2afcb9`, unexplained) is outside this check and is not resolved here.

## Findings

| Id | Severity | Finding | Smallest repair |
|---|---|---|---|
| V-1 | HIGH | W4 owner derived by plurality from a misread specification line; area has 43 confirmed owners | Operator decision naming one id; record cites it |
| V-2 | HIGH | Independent statement on current content: none acceptable (old one applies to EVIDENCE.md at `38e947003`; this one is NOT ACCEPTED) | New verdict after V-1, V-3, V-4 are repaired |
| V-3 | MEDIUM | impact_map change: no red test without it at development; narrows FULL escalation for six paths; no added test | Drop it or make it FULL-impact with a selection test |
| V-4 | MEDIUM | Required gate compat-x red (4 tests, #1649); evidence is at a pre-merge branch revision, not the product-final revision | Re-pin item, then rerun A, B, C, D on the merge result |
| V-5 | LOW | `_prod_delta_disposition.py` stored with CRLF (diff churn 205/183 for 22 lines) | Restore LF |
| V-6 | LOW | New allowed head not bound to the row; "green at `aa63f4585`" was run at `60e7d0f6c` | Bind head per path or cite the run revision |
| V-7 | LOW | Audit range stops at `b791a25aa`, 8 later merges unaudited | Extend `--head` and rerun |

Not verified: PR-time behaviour of non-required jobs; a re-run replacing an earlier red in the rollup (limit of the audit method).

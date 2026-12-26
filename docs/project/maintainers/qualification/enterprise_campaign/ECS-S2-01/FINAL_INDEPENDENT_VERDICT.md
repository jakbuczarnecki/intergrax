# ECS-S2-01 Exact compat-membership delta - final independent verdict (ECS-S2-01-FV)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S2-01; R10)
- Candidate judged: `a506e17367c579f60a3123702c3efc3cd94a66e7` (`ec-integration`)
- Correction checked afterwards: `957adb4496d16c517286bdfb97c55cb5ada32299` (`ec-integration`, test only)
- Date: 2026-12-26
- Verifier: AI session, not an external audit. It wrote none of the work under review and changed no product code,
  test, gate, fixture or existing record.

## Verdict per clause

| Clause of the Acceptance | At `a506e17367` | At `957adb4496` |
|---|---|---|
| 1. Recorded delta equals exactly the reviewed member list (28 added, 2 removed) | **MET** | MET (delta inputs unchanged) |
| 2. Classifier logic unchanged from the baseline | **MET** | MET (inputs unchanged) |
| 3. Each negative control fails the gate | **MET** | MET (inputs unchanged) |
| 4. COMPAT-X gates exit 0 | **NOT MET** (26 files exit 0, 1 file exit 1; finding F1) | **MET** (the red file rerun, exit 0; the 26 others reused) |

The Acceptance as a whole is **not met at `a506e17367`** and is met at `957adb4496`. The reuse of the 26 results rests
on the selective invalidation rule (1.6 Q6, 1.8a): the correction changes one evidence line number. Four other test
files import the changed module; they read finding counts, assessments and ids, not evidence line numbers, so they
were not run again.

## Clause 1 - membership

Computed with the classifier at `a506e17367` (`build_closed_world_report`, discovery kind `compat.shim`), with a
session script that compares sets by name:

- 474 historical candidates, 528 current; against the historical pin `0612c2a7`: 57 added, 3 removed.
- Against the accepted members of the basis record (29 added, 1 removed, all still live): **28 added, 2 removed**.
- `COMPAT_EXACT_DELTA.json`: 28 and 2 entries, all unique. Live but not recorded: none. Recorded but not live: none.
- The accepted fixture equals the live delta against the pin; the reconciliation gate returns no violation.
- Parallel authority: 528 candidates inspected, 0 uninspected, 0 parallel.
- Per-change counts and names: the commit history of `accepted_shim_delta_replay_x_05549f9.json` adds, group by
  group, exactly the clause's members: 3+1 removed (`179e25822`), T-IGX-236-A 2+1 removed (`2d599ce3f`), KR-15 5
  (`2b94ab4a2`), AFS-W3G-09 2 (`b7b6dce70`), P19 12 (`4308b265e`), P27 1 (`fa40bf204`), COMPAT-REPIN 2 (`1183937cef`),
  P126 1 (`e7d7c26ae`). Every path the clause names is the path recorded. The two later commits that touch the fixture
  change no path.

Cited decisions:

- OPD-125 is a row of `OPERATOR_DECISIONS_2026-12-26.md` (amend the Acceptance to 28 and 2); PR 2347 changes one line
  of the specification and is merged.
- OD-AF-49 (2026-12-22) ruling 4 names the two COMPAT-REPIN paths. OD-AF-64 point 10 names `document_parser.py`.
  OD-AF-67 (2026-12-25) ratifies OD-AF-64.
- PR 1980 is merged and states the twelve members and the Operator decision of 2026-12-14. PR 1595 (2026-12-11),
  PR 1985 and PR 2061 (2026-12-14) are merged.

The clause text is true at the candidate.

## Clause 2 - classifier

- `_compat_x_ast_signals.py`, `_compat_x_classifiers.py`, `_compat_x_discovery.py`, `_compat_x_shim_authority.py`:
  git blob ids equal at the baseline `c44eadcab` and at the candidate.
- `_compat_x_closed_world.py`: the diff `c44eadcab..a506e17367` has the same `git patch-id` as the diff of
  `b7b6dce70` for that file; `git log c44eadcab..HEAD` over the five files lists only `b7b6dce70`.
- The helper it imports from, `testing_support/relocated_application_modules.py`, has no commit after `b7b6dce70`.

## Clause 3 - negative controls

- `test_ec04_compat_exact_delta_negative_controls.py`: exit 0, 12 passed.
- Own seeds against the live candidate set (no file written into the tree): unseeded 528 paths, 0 violations; extra
  path, 1 violation naming it; hidden removal, 1 violation naming it; balanced substitution (still 528), 2 violations
  naming both paths.

## Clause 4 - COMPAT-X gates

At `a506e17367`, each `tests/qualification/compat_x/test_*.py` file in its own process, at most 3 at a time:
`uv run --no-sync pytest <file> -q -rfEsx`. Driver run `s2-01-fv-compat` under `igx_bounded.py`: 1713 s; the driver
itself exits 0, the per-file codes below are the results. Total: 27 files, 435 tests, 434 passed, 1 failed.

| Test file | Exit | Result | Seconds |
|---|---|---|---|
| `test_compat_x_ast_static_version_resolution.py` | 0 | 7 passed | 13 |
| `test_compat_x_deprecation_r5_p0_gates.py` | 0 | 37 passed | 1588 |
| `test_compat_x_deprecation_r5_shim_reconciliation_pure.py` | 0 | 5 passed | 13 |
| `test_compat_x_event_evolution_ecs_s2_01_f1_skill_lifecycle_site.py` | 0 | 3 passed | 54 |
| `test_compat_x_event_evolution_f35_security_audit_trail_site.py` | 0 | 7 passed | 106 |
| `test_compat_x_event_evolution_r3_p0_gates.py` | 0 | 37 passed | 29 |
| `test_compat_x_event_evolution_r3_r1_gates.py` | 0 | 49 passed | 123 |
| `test_compat_x_event_evolution_stage_lifecycle_site.py` | 0 | 6 passed | 77 |
| `test_compat_x_extension_schema_gate.py` | 0 | 15 passed | 22 |
| `test_compat_x_inventory_gates.py` | 0 | 35 passed | 43 |
| `test_compat_x_pdc_x_p7_repin_delta.py` | 0 | 26 passed | 52 |
| `test_compat_x_persisted_memory_experience_families.py` | 0 | 5 passed | 148 |
| `test_compat_x_persisted_r2_final_gates.py` | 0 | 14 passed | 201 |
| `test_compat_x_persisted_r2_p0_gates.py` | 0 | 31 passed | 199 |
| `test_compat_x_persisted_r2_r1_gates.py` | 0 | 8 passed | 196 |
| `test_compat_x_persisted_r2_r1_r1_gates.py` | 0 | 3 passed | 185 |
| `test_compat_x_persisted_r2_r2_gates.py` | 0 | 2 passed | 16 |
| `test_compat_x_persisted_r2_r2_r1_gates.py` | 0 | 7 passed | 20 |
| `test_compat_x_persisted_r2_r2_r1_r1_gates.py` | 0 | 8 passed | 23 |
| `test_compat_x_persisted_schema_reconciliation.py` | 1 | 1 failed, 22 passed | 43 |
| `test_compat_x_plugin_provider_r4_gates.py` | 0 | 27 passed | 943 |
| `test_compat_x_registry_state_determinism.py` | 0 | 9 passed | 12 |
| `test_compat_x_rp4_pin_negatives.py` | 0 | 8 passed | 27 |
| `test_compat_x_versioning_r1_gates.py` | 0 | 32 passed | 36 |
| `test_compat_x_versioning_r1_r3_identity_gates.py` | 0 | 6 passed | 28 |
| `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py` | 0 | 13 passed | 58 |
| `test_ec04_compat_exact_delta_negative_controls.py` | 0 | 12 passed | 34 |

At `957adb4496`: `uv run --no-sync pytest tests/qualification/compat_x/test_compat_x_persisted_schema_reconciliation.py -q`
exit 0, 23 passed.

## The last merge (`a506e17367`, second parent `277d417a70`)

- Files under tests changed on both sides: the repin fixture, `_compat_x_semantic_identity_reconciliation.py` and
  `test_compat_x_pdc_x_p7_repin_delta.py`. All three equal the `development` version in the merge.
- Against the branch parent `28c9cbee86`: the only value changed in the two Python files is
  `PDC_X_P7_REPIN_MEASURED_AT_SHA` (to `524805e7c0`, an ancestor of the candidate); the rest is comments. No counter,
  fingerprint, assertion, tolerance or negative control changes.
- The fixture differs by the measurement SHA and seven added plus seven removed wire exclusion ids, each a line-number
  move. No list got shorter.
- The note at the end of `EVIDENCE.md` is **true**: counters and fingerprint equal, seven extra line-only moves, the
  `development` fixture and constants taken unchanged, and no fixture list names the `partial_results.py` move
  (105 to 115).

## Findings

| Id | Severity | Finding |
|---|---|---|
| F1 | Blocking at `a506e17367`; corrected at `957adb4496` | `test_the_live_findings_equal_the_reconciliation_table` failed with `evidence_moved ... checkpoint_resume_validation.py:42`. `CANONICAL_TASK_CHECKPOINT_SCHEMA_VERSION` is on line 42 at `c44eadcab` and `277d417a70` and on line 43 at the candidate (an added import), while the reconciliation table still cited 42. The producer changed 42 to 43. `b261ada32f..957adb4496` is that one line; `a506e17367..957adb4496` adds only ECS-S3-05 and ECS-S5-32 records, so product code is identical. |
| F2 | Low | `EVIDENCE.md` is outdated on clause 1: its "Membership delta" section says the specification still names 24 added, and its Acceptance table still says "Not met". Since PR 2347 the specification names 28. |
| F3 | Low | `test_ec04_fixture_matches_ec03_exact_accepted_membership` takes the later members from `COMPAT_EXACT_DELTA.json` itself (at the baseline T-IGX-236-A was hard-coded). It proves fixture and record agree, not that they equal the reviewed list; a joint edit of both would pass. The equality with the clause was checked by hand here. |
| F4 | Info | The clause's description of `b7b6dce70` leaves out that two file walks became `python_files(root)`, with its import. `EVIDENCE.md` records it. The clause's "differs only by the AFS-W3G-09 change" is correct. |
| F5 | Info | For the 2026-12-11 and 2026-12-14 decisions I found no standalone decision-register row in the places searched; they are quoted in `EVIDENCE.md` and in the PRs. Agents and the Operator share one GitHub login, so a merge by that login is not by itself proof of who acted. |
| F6 | Info | The record says `measured_at_sha` `76083e9643`, not the candidate. Its counts equal the ones measured at the candidate. |

## Not checked

- Whether each member is semantically a shim or only a heuristic hit (the TRANSLATION_ONLY reviews were not repeated).
- The Operator's chat messages behind the decision records.
- No negative control was run by placing a real extra or missing module in the tree.
- No test outside `tests/qualification/compat_x/`, no CI run, no `prepush`.
- The R10 register status and any qualification status: this file sets none.
- The test runs were not registered with `igx_goal test-claim` or `test-record`.

Verifier: AI session, not an external audit

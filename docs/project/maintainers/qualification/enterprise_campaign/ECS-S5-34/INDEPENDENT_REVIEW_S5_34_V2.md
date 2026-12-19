# ECS-S5-34-V2: independent re-check of the ECS-S5-34-T2 corrections (findings N1-N4, E1-E3)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34 only.

## Reviewer identity and scope

The reviewer is an AI session (`igx-implementer` sub-agent, model Sonnet 5.5, `claude-sonnet-5-5`), worktree branch `ecs-s5-34-v2`. It wrote none of the reviewed material and fixed nothing. Whether an AI session counts as independent is an Operator decision (see `EVIDENCE_CURRENCY_RECORD.md`); this record does not decide it. It sets no qualification status.

Reviewed revision: `7a96960f7b14dcb662e36f9b77df5b7241bf22b2` (merge of PR 1849, ECS-S5-34-T2). The producer's change is the diff of that commit against `ec29c10fd`. Short paths: T = `tests/qualification/dist_scale_x`, D = `docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-34`.

No physical workload, Docker, RabbitMQ, vendor, secret or production configuration was used. The seven P1-P6 `*_qualification_batch.py` files and `test_dist_scale_x_p2_l3_l4_qualification.py` were NOT run: they start the physical workloads (PostgreSQL, RabbitMQ, Celery).

## Runs

| Run | Exit | Result |
|---|---|---|
| Baseline, one invocation: `test_dist_scale_x_review_defects.py`, `test_dist_scale_x_wl07_followup_defects.py`, `test_dist_scale_x_l1_catalog_integrity.py`, `test_dist_scale_x_l2_evidence_contract_gates.py` | 0 | 111 passed (82 s); the earlier verdict had 105, T2 added 6 |
| `test_dist_scale_x_worker_dsn_not_in_argv.py`, `test_dist_scale_x_p2_e01_lkw_trace.py`, `test_p4_wl5_gate_phase_seq.py` (need no service; the first imports `_p2_support.py`) | 0 | 33 passed |
| 14 single-test runs (13 mutations + 1 control, table below) | 1 x9, 0 x5 | 4 survivors, 1 control |
| `sha256sum -c` on both `SHA256SUMS.txt` | 0 | all OK (0 non-OK lines) |
| `git merge-base --is-ancestor` x 3 commits x 2 refs | see E1 | |

Every mutation was applied to one file, run as one test id, and restored with `git checkout -- <file>`; `git diff` was empty (0 bytes) after each. Nothing was committed from a mutation.

## Mutations

R = `T/test_dist_scale_x_review_defects.py`.

| Id | Mutation | Test id (in R) | Exit | Result |
|---|---|---|---|---|
| M5b | `p5_network_unavailable.py:88` `recovered=True` | `test_pg_pause_scenario_reports_not_recovered_when_the_post_unpause_write_fails` | 1 | killed |
| N1 | `metrics_for` drops `envelope_profile` in the `disposition_for` call | `test_wl07_metrics_pin_the_envelope_keys_the_locked_records_name` | 1 | killed |
| N3a | `fault_selected` back to built-in `hash(logical_id) % 100` | `test_wl6_fault_selection_is_stable_across_processes` | 1 | killed |
| N3b | `record_effect` no longer counts a duplicate (`if False:`) | `test_wl6_duplicate_effect_is_observable_and_counted` | 1 | killed |
| N3c | storm: the `assert duplicate_effects == 0` line deleted | `test_wl6_broker_storm_fails_on_a_duplicate_effect` | 1 | killed |
| N3d | storm: the `"duplicate_effects"` metric key removed | same | 1 | killed |
| **N3e** | storm: `assert duplicate_effects == 0 or True` | same | **0** | **SURVIVES** |
| **N3f** | storm: `duplicate_effects = 0` instead of reading the metric | same | **0** | **SURVIVES** |
| N4a | WL-5 writer `disposition=EvidenceDisposition.PASS` | `test_disposition_exempted_files_pass_a_derived_disposition_to_the_manifest` | 1 | killed |
| N4b | WL-7 writer `disposition=EvidenceDisposition.PASS` (in the call) | same | 1 | killed |
| N4c | WL-7 `disposition = EvidenceDisposition.PASS` (the variable) | same | 1 | killed |
| **N4d** | WL-5 `FAIL if False else PASS` | same | **0** | **SURVIVES** |
| **N4e** | WL-7 `disposition = (disposition_for(...), EvidenceDisposition.PASS)[1]` | same | **0** | **SURVIVES** |
| ctrl | WL-7 constant PASS against the OLD ordering test `test_no_manifest_is_written_before_the_assertions_it_states` | that test | 0 | the old gate alone does not see it; the new N4 test does (N4b) |

## Findings

### N1: CLOSED

`wl07_profile.py:536-539` now passes `envelope_profile` to `disposition_for`; the added case (80 s run, 1 h profile, `envelope_complete=True`) asserts `soak_complete_envelope == 0.0`. Mutation N1 is killed. The writer in `wl_07_soak_mixed_load.py:226` and `metrics_for` now derive from the same call.

### N2: CLOSED

`test_pg_pause_scenario_reports_not_recovered_when_the_post_unpause_write_fails` fails under `recovered=True` (M5b, exit 1), with the outcome showing `errors=3, successes=0, recovered=True`.

### N3: CLOSED WITH RESIDUE

Fixed and bitten: `record_effect` returns whether the row was new and counts the duplicate in `wl6_metrics`; `read_wl6_celery_metrics` exposes `duplicate_effects`; `fault_selected` uses SHA-256 (two `PYTHONHASHSEED` values; N3a, N3b killed). The storm file was not run (needs RabbitMQ/Celery).

Residue:

1. The storm's own assertion is covered by a source-text test only. Two behaviour-neutralising mutations (N3e `or True`, N3f hard-coded 0) survive. The part of the correction that matters physically, "the storm fails on a duplicate", is therefore not tested by behaviour. Deleting the line or the key is caught.
2. `T/p3_rabbit_multiprocess_worker.py` keeps the same two patterns: `_transient_fault` uses built-in `hash()` (line 76) and `_record_effect_once` returns a bool the handler discards (line 108). Nothing in code references this file (grep), so it looks unused, but it is not removed and not marked.
3. Duplicate detection counts a second write of the effect row; it does not detect an effect that ran twice without writing a second row. Not run physically.

### N4: CLOSED WITH RESIDUE

A constant PASS written directly to `disposition=` or through a plain variable is now rejected in the WL-5 and WL-7 writers (N4a-N4c), and the negative unit case works. Gaps, confirmed by mutation:

1. The check is a substring test on the unparsed value, so `FAIL if False else PASS` (N4d) and an expression that mentions `disposition_for(` but returns PASS (N4e) pass.
2. It takes the last assignment of a name in `ast.walk` order, not data flow, and ignores a `disposition=` value that is not a `Name` (call, attribute) other than by substring.
3. It scans any `disposition=` keyword in the function, not only the manifest writer call.

The producer stated this limit ("syntactic, names only"); the record is accurate. The assessment: it removes the exemption's trivial hole and no more.

### E1: CLOSED

Recomputed. `86b896c34370e530afdad6104700ae001339af3b` (the `code_sha` of `wl02-p3-92fd56364304`): `git merge-base --is-ancestor` exit 1 against both `7a96960f7` and `origin/development`; only a local worktree branch contains it. `4cc2afcb9f38...` (`code_sha` of `wl02-p3-415fcdbb892f`, `wl02-p3-f7e057e1d86d`, `wl03-hot-06cf5f6971c4`, `wl03-hot-2537c10bb214`) and `16533be31` are ancestors (exit 0). The record (`DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md`, the T2 block) now says the manifest binds to a non-ancestor and must be cited only with that statement. Manifests and `SHA256SUMS.txt` are untouched (digests verify). Minor: the record does not repeat the earlier tree-diff note (`_p2_support.py` only, +5/-3).

### E2: CLOSED WITH RESIDUE

Recomputed from all 23 manifests. The pgphys2 manifests `wl02-p3-f7e057e1d86d` and `wl03-hot-06cf5f6971c4` carry the Docker `postgresql:16.6 + rabbitmq:3.13-management` text and no "out of locked profile" label; they stay in the directory and the digest list, and the record says they must not be cited as locked-profile evidence. The other WL-2/WL-3 manifests (`415fcdbb892f`, `92fd56364304`, `2537c10bb214`, and `7fd2918d8bed`, `0dde1c8da034` of 12-13) carry the label. Every manifest also contains `NOT_LOCKED`, which tempers the original reading, but the Docker text is a locked-profile claim in the string. The harness change works: without the variable, `LOCK_ENV_DEFINITION` ends with `ACTUAL RUN ENVIRONMENT NOT DECLARED` (test extended, passes, also via `worker_dsn_not_in_argv`).

Residue: the environment is still not detected, only declared; the "NOT DECLARED" string still begins with the Docker label text; the two mislabelled manifests remain in the evidence directory; P4/WL-5 manifests still do not name the native server.

### E3: CLOSED

Recomputed from the logs and manifests: `pgphys3.log` "1 failed, 1 passed", `hot share out of envelope: measured=0.8909` (exactly 49/55; no WL-2 manifest). `pgphys4.log` "1 passed in 198.35s", and `wl02-p3-415fcdbb892f.json` has `disposition PASS`, `hot_share 0.8667`. pgphys5 is `wl02-p3-92fd56364304`, 0.8551. The record now assigns the failure to pgphys3 and calls pgphys4 a pass of the pytest run with an uncommitted change in the tree. Consistency note: the manifest of pgphys4 binds the clean `4cc2afcb9` although the tree was dirty; the record discloses the dirty tree, the manifest does not.

## Not covered by the corrections

- `_p2_support.py` tests: the P1-P6 batch files and the L3/L4 file launch physical workloads; they were not run and are not run-able without services. The only importers that run offline passed.
- The T2 disposition record (`DIST_SCALE_X_FINDING_DISPOSITION.md`) states every row "corrected, awaiting independent re-check"; this record is that re-check for code, text and mutation behaviour only.

## Scope for DIST-SCALE-X

The corrections close the seven findings at the level of harness code and record text; none changes what was physically proven. The earlier verdict, ACCEPTED AT A SCOPED CEILING, stands unchanged and is not widened. Outside the ceiling: every RabbitMQ, Celery and Docker target (including the WL-6 storm and its new duplicate assertion), WL-7 at any duration including the 14400 s soak, the locked profile, and a physically proven duplicate-effect check. Within it: PostgreSQL-only native runs (out of the locked profile, native PostgreSQL 17.6), read with E1 and E2 conditions: do not cite the two pgphys2 manifests; read `wl02-p3-92fd56364304` with its non-ancestor `code_sha`.

## Verdicts

| Finding | Verdict |
|---|---|
| N1 | CLOSED |
| N2 | CLOSED |
| N3 | CLOSED WITH RESIDUE |
| N4 | CLOSED WITH RESIDUE |
| E1 | CLOSED |
| E2 | CLOSED WITH RESIDUE |
| E3 | CLOSED |

Overall: **CLOSED WITH RESIDUE**. No finding is NOT CLOSED. Four of thirteen mutations survive (N3e, N3f, N4d, N4e); they are residue of N3 and N4, not new defects in product code.

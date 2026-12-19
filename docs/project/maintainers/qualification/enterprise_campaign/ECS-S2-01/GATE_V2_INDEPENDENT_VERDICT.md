# ECS-S2-01-GATE-V2 independent verdict on the COMPAT-X exact delta

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, task ECS-S2-01 (about lines 455-466).
- Verified revision: `e8d278577ca7466acfe0e3130afa3167de330afb` (`origin/development`, 2026-12-14). It contains PR 1985 (`e8d278577`, criterion 24 added / 2 removed) and PR 1980 (`4308b265e`, twelve members). Branch `ecs-s2-01-gate-v2`.
- Verifier: independent; wrote none of the evidence. Only this file is added. No test, pin, ledger, script, governance file or specification was changed.
- Directory check: `git grep` over `tests`, `scripts`, `governance` found no gate that enumerates `enterprise_campaign/ECS-S2-01/`; the only reader of the directory is `test_ec04_compat_exact_delta_negative_controls.py` (path to `COMPAT_EXACT_DELTA.json`). Adding this file cannot turn a gate red.

## Verdict

**NOT ACCEPTED.** Clauses 1 to 3 hold. Clause 4 (COMPAT-X gates exit 0) does not: 23 tests in 6 of the 25 gate files are red at the verified revision. No red test is caused by a wrong or unreviewed member of the 24 / 2 delta. The same 22 tests (the five files I could run) were already red at `4308b265e` (PR 1980).

Acceptance must be confirmed again at the joint qualification revision of ECS-S6-01 (Q6: any later product change re-runs this acceptance).

## Clause table

| # | Clause | Command / method | Real exit code | Finding | Result |
|---|---|---|---|---|---|
| 1 | Recorded delta equals the reviewed member list, 24 added / 2 removed | Own script with the repository discovery (`production_shim_set_delta()`, `build_closed_world_report`) compared with `COMPAT_EXACT_DELTA.json`, the accepted fixture and the EC03 basis record | 0 | Live delta against the historical pin `0612c2a7`: 53 added / 3 removed. Fixture: same 53 / 3, set-equal. Live = EC03 `accepted_added` (29) + record (24 added) and live = `accepted_removed` (1) + record (2 removed), both exact, no overlap, no member left over either side. Record sections: R10 3/1, T-IGX-236-A 2/1, KR-15 5/0, AFS-W3G-09 2/0, P19 12/0 = 24/2 | PASS |
| 2 | Classifier unchanged | `git rev-parse <rev>:<path>` at `c44eadcab` and HEAD; `git diff c44eadcab HEAD`; `git log c44eadcab..HEAD` | 0 | `_compat_x_ast_signals` `2047e4f7`, `_classifiers` `f5048034`, `_discovery` `8d3c5e93`, `_shim_authority` `275c735f`: identical blobs. `_compat_x_closed_world.py` `8c2464c9` to `2165a102`; only `b7b6dce70` touches it (12 added, 10 removed lines). Content: `RELOCATED_APPLICATION_MODULES` added to the discovery roots; one unused local (`version = signal.version_literal or "unknown"`) removed; three expressions reformatted (wire `candidate_id`, one `elif`, one `if` in `_merge_surface`). Two further mechanical parts of the same commit that the clause does not list: the import of `python_files` and `rglob("*.py")` replaced by `python_files(root)` in two walks; both belong to the roots change. The helper `testing_support/relocated_application_modules.py` is outside the five-blob check (as in GATE_VERDICT F7) | PASS |
| 3 | Each negative control fails the gate, for the intended reason | Read `test_ec04_compat_exact_delta_negative_controls.py`; run `gv2-rest` | 1 (other files in the same run) | The file itself: 12 passed. Extra path: `shim_reconciliation_gate_violations(current_paths=... | {extra})` must contain "unexpected added shim paths" and the extra path. Hidden removal: a retained historical path is removed; must contain "removed historical shim paths" and the path. Balanced substitution: same size, must contain both messages. The failing assertion is the gate's delta comparison (`shim_delta_accepted_r5_gate_violations`), not a count; all seeding is in memory. `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` passed | PASS |
| 4 | COMPAT-X gates exit 0 | 25 files named explicitly (derived from `tests/qualification/compat_x/test_*.py`), runs below | 124, 1, 1 | 23 red tests in 6 files, see "Red tests". `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` and `test_r5_p0_closed_world_gate_passes_on_current_head` are green | FAIL |

## Member table (all 26 members, from the record; every one confirmed in the live delta)

Added (24):

| # | Path | Attribution |
|---|---|---|
| 1 | `intergrax/applications/_shared/host_orchestration_backend_spec_builder.py` | original R10 |
| 2 | `intergrax/applications/_shared/host_orchestration_environment_resolution.py` | original R10 |
| 3 | `intergrax/contracts/host_orchestration_environment.py` | original R10 |
| 4 | `intergrax/runtime/events/tool_event_summary.py` | T-IGX-236-A |
| 5 | `intergrax/runtime/events/transport_read.py` | T-IGX-236-A |
| 6 | `intergrax/applications/_shared/hosted_asgi_serving.py` | AFS-W3-22 KR-15 |
| 7 | `intergrax/applications/_shared/queue_active_work.py` | KR-15 |
| 8 | `intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py` | KR-15 |
| 9 | `intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py` | KR-15 |
| 10 | `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py` | KR-15 |
| 11 | `intergrax/applications/harness/app.py` | AFS-W3G-09 |
| 12 | `intergrax/applications/harness/yaml_loader.py` | AFS-W3G-09 |
| 13 | `.../agent_design_search/canonical_execution_adapter.py` | AFS-W3-22-P19 |
| 14 | `.../agent_design_search/experience_port_adapter.py` | P19 |
| 15 | `.../agent_design_search/experience_strategy.py` | P19 |
| 16 | `.../agent_design_search/lab_experience_composition.py` | P19 |
| 17 | `.../agent_design_search/owner_accounting_adapter.py` | P19 |
| 18 | `.../agent_design_search/search_controller.py` | P19 |
| 19 | `.../agent_design_search/stage_lifecycle.py` | P19 |
| 20 | `.../agent_design_search/w2_search.py` | P19 |
| 21 | `intergrax/runtime/execution/budget/execution_usage_records.py` | P19 |
| 22 | `intergrax/runtime/observability/reconstruction/bundleless_policy_decisions.py` | P19 |
| 23 | `intergrax/runtime/task/root_execution_port.py` | P19 |
| 24 | `.../agent_design_search/search_evaluator.py` | P19 (twelfth member, PR 1967) |

(`...` = `intergrax/runtime/adaptive/agent_design_search`, except rows 21 to 23 which are spelled out.)

Removed (2): `intergrax/contracts/host_profile_slices.py` (original R10); `intergrax/runtime/events/trace_bridge.py` (T-IGX-236-A).

### "53 added / 3 removed" reconciled

It is the live delta against the historical pin `0612c2a7`, not against the EC03 basis. 53 = 29 members already accepted in the EC03 basis record (`accepted_added`) + 24 of this acceptance. 3 = 1 (`inference_composition.py`, EC03 `accepted_removed`) + 2 (this acceptance). The accepted fixture carries the same 53 / 3. The record's own counts say the same (`added_vs_historical_pin` 41 + 12 = 53). The EVIDENCE.md figure "52 added measured, 41 accepted" is the same measure taken before the twelfth member. No member of the 53 / 3 is unreviewed: the difference between live and (EC03 accepted + record) is empty on both sides.

## Runs (revision `e8d278577`, `uv run python scripts/hooks/igx_bounded.py run ...`, exit codes from the task records)

| Run | Files | Exit | Result |
|---|---|---|---|
| `gv2-compat` | all 25 files, one process | **124** (timeout 1800 s) | Not a complete run. Stopped at about 73 % inside `test_compat_x_plugin_provider_r4_gates.py`; no traceback. Files before the cut: green except the three named next |
| `gv2-fail3` (`--tb=short -rf`) | `..._f35_security_audit_trail_site.py`, `..._event_evolution_r3_r1_gates.py`, `..._pdc_x_p7_repin_delta.py` | **1** | 17 failed, 64 passed (f35 1, r3_r1 10, p7 6) |
| `gv2-rest` (`--tb=short -rf`) | the 7 files not reached: `plugin_provider_r4`, `registry_state_determinism`, `rp4_pin_negatives`, `versioning_r1`, `versioning_r1_r3_identity`, `versioning_r1_r5_semantic_identity_reconciliation`, `ec04_compat_exact_delta_negative_controls` | **1** (task record; I started it with a console `| tail` by mistake, the exit code is the record's) | 6 failed, 101 passed (rp4_pin_negatives 4, r1_r3 1, r1_r5 1); the ec04 file 12 passed |
| `gv2-base` | same five files at `4308b265e` | 1 | INVALID: `--dir` did not change the cwd, so it tested my worktree; discarded |
| `gv2-base2` (baseline, own worktree `_wt/intergrax/gv2-base`, run from inside it) | f35, r3_r1, p7_repin_delta, rp4_pin_negatives, r1_r3_identity at `4308b265e` | **1** | 22 failed, 73 passed; the same 22 tests as at HEAD for these five files |

Coverage of the 25 files: 19 files outside the six below ran green in `gv2-compat` or `gv2-rest`; the six red files are listed below. The `r1_r5` file was not run at the baseline.

## Red tests at the verified revision (23) and their cause

Shown cause, values from the logs, `gv2-fail3` and `gv2-rest`:

| Group | Tests | Expected vs actual | Cause | Class |
|---|---|---|---|---|
| Pinned counters | p7: `..._legacy_projected_pin_...` (2007 vs 2005 surfaces; 524 vs 522 shim counter), `..._remainder_fingerprint_...` (`7ec884a6...` vs `899fde03...`), `..._current_head_inventory_gate_...`, `..._balanced_substitution_...`, `..._nothing_is_unclassified_...`; r3_r1 `inventory_reconciled`, `r3_candidate_semantic_identity`, probes q, r, s; r1_r3 `inventory_reconciliation`; r1_r5 `closure_mechanical_inventory_and_delta` | raw 7616 vs pinned 7612 (remainder 7615 vs 7611) | Counters pinned at `66f8bfc48` / RP7 were not re-measured. At `4308b265e` raw was 7615 (the planned ARCH-FREEZE value), at HEAD 7616 | (b) waits for the single ARCH-FREEZE re-pin |
| Exclusion id line moves | p7 `..._every_added_surface_and_exclusion_is_present...`; rp4_pin_negatives 4 tests | 16 pinned ids absent. 6 moved by line between `4308b265e` and HEAD (`candidate_selection.py` 92 to 93, `search_controller.py` 1008/1034/1079 to 1027/1053/1098, `invoker.py` 1249 to 1256 and 2390 to 2404) from PR 1982, 1986, 1989 (AHS-W3-02/03, ECS-S5-42-P37). The other 10 (`hooks.py`, `w2_search.py`, `w2_store.py`, rest of `search_controller.py`, others) were already stale at `4308b265e` | Line moves of internal wire calls, no new surface | (b) |
| New candidate | the +1 raw candidate at HEAD: `wire...rubric_assessment.py::module_level.model_dump:46:1` (PR 1986, AHS-W3-03, merged after PR 1980) | 7615 to 7616 | A new exclusion, not a shim; the shim set is identical at `4308b265e` and HEAD (524 paths) | (b), owner AHS-W3-03 for the extra +1 |
| Runtime event site | f35 `..._bypass_count_and_constructor_rule_integrity_are_zero`; r3_r1 `combined_gate`, `reader_sites_closed_world_classified`, `constructor_sites_closed_world_evidence_backed`, `probe_m`, `constructor_evidence_rule_integrity` | `validate_constructor_positive_evidence_rule_integrity() == ()` fails with "production RuntimeEvent constructors without positive evidence (1): `intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py:emit:119`" and "unclassified runtime event reader ... stage_lifecycle.py:119" | `RuntimeEvent(...)` built in `StageLifecycleEmitter.emit`, a site added by `accbaae90` (#1961, AHS-W4-01). It has neither positive evidence nor a reader classification. `stage_lifecycle.py` is also member 19 of the delta, but the failure is the event-evolution inventory, not the shim delta. Red at `4308b265e` too | (c) not a counter: needs evidence or classification of that site |

Not red, checked: no assertion about the 24 / 2 delta, the classifier blobs or the negative controls is among the 23.

## Earlier verdicts: reasons for non-acceptance

| Earlier reason | Now |
|---|---|
| GATE_VERDICT F1: live shim delta 20 added, record 12 (7 RP5 + 1 #1837 members unrecorded); S2-01 evidence test red | GONE. Record and live delta now equal 24 / 2; `test_ecs_s2_01_gate_passes_on_the_unseeded_tree` green |
| GATE_VERDICT F2: no single run of all gates | REMAINS in a weaker form: no run of all 25 files finishes in 1800 s (`gv2-compat` timed out again); the set was covered by three runs and it is red |
| GATE_VERDICT F1 other part: 15 COMPAT-X tests red on pinned counters (7598) | REMAINS with new numbers (23 tests, 7616 vs 7612), see above |
| GATE_VERDICT F3 (replay gate red, ECS-S2-03) | Not examined here; replay-x is not in this acceptance |
| GATE_VERDICT F7 (helper module outside the blob check), F5, F6, F8 | Not part of this clause; F7 still open (helper not checked) |
| REPIN_2 / REPIN_3 verdict findings (registry state, ledger freshness) | Not re-run; the registry-state and extension-schema files pass here |

## Open reasons

| # | Reason | Owner | Unblocking input |
|---|---|---|---|
| 1 | 17 tests red on pinned inventory counters, fingerprint and exclusion-id lines (raw 7616 vs 7612, 2007 vs 2005, 524 vs 522, 16 ids) | ARCH-FREEZE re-pin (AFS-W3-22-P27, planned once at the stabilization point); the extra +1 and 6 line moves come from AHS-W3-02/03 and ECS-S5-42-P37 | Re-pin at a stable head with the live value 7616 (the coordinator's planned 7615 is one short at this head); the re-pin must keep the 24 / 2 record unchanged |
| 2 | 6 tests red on `stage_lifecycle.py:119` `RuntimeEvent` constructor and reader (no positive evidence, unclassified) | Owner of the event-evolution inventory and AHS-W4-01 (#1961) | Positive-evidence rule or reader classification for that site, or a decision that it is out of the COMPAT-X event inventory (decision for the Operator or the owner; not a counter re-pin) |
| 3 | No single complete run exists; the full set exceeds 1800 s | ECS-S2-01 / orchestrator | One run (or documented split) of the 25 explicit files at the re-pinned revision with all exit codes 0 |
| 4 | The helper `testing_support/relocated_application_modules.py` is outside the five-blob identity check | ECS-S2-01 | Optional: extend the identity check, or record the helper as part of `b7b6dce70` |

## Not verified

- The baseline classifier discovery at `c44eadcab` itself (the shim baseline is the frozen `0612c2a7` fixture; I recomputed the live delta against it, and compared classifier blobs with `c44eadcab`).
- `r1_r5` file at `4308b265e` (not run there); its failure at HEAD is the same raw-count assertion.
- Replay-x and trace-x gates (other tasks).
- Per-member TRANSLATION_ONLY review: relied on the reviews recorded in EVIDENCE.md, not re-done.

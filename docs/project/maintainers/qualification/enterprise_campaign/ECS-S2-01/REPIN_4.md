# ECS-S2-01-RP4 re-pin 4: REPLAY-X rows, COMPAT-X pins, TRACE-X registry pin - record (2026-12-13)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S2-01, contract C-GATE).
- Measured revision (`development`, contains #1766): `d977435723d787569f4cf8fb4230946a907b0a7f`. Merged forward (merge
  commit) with `origin/development` at `86848accb` (#1773, #1774, #1775, #1776, #1777, #1779): none of them changed a path
  under `intergrax`, `agents` or `applications` (`git diff d977435 origin/development --name-only`), so the measurement and
  the COMPAT-X and TRACE-X pins hold at the new base. PR #1774 (`ba6b32218`) owns the row of `model_call_attribution.py`
  (`_ecs_x_prodv_r4_prod_delta.py`, head `d977435`); its text matches the file at HEAD, so this PR has four rows of its
  own and no second row for that path.
- Previous re-pin: `REPIN_3.md` (measured at `5da1f1462`, merged to `cee8531e6`). `REPIN_3.md`, its verdict and `GATE_R1.md`
  are not edited. Produced by the implementer; not an independent verification.
- No product code, no `governance/`, `agent-env/`, `scripts/`, roadmap or `conftest.py` was changed.

## 1. REPLAY-X: product paths changed since the pinned base

Method: for every first-parent commit `cee8531e6..d97743572` that changed a path under `intergrax`, `agents`,
`applications`, each changed path was checked for a row whose head contains that commit (ancestor, or same blob at
the row head and at HEAD; the rule of `_row_head_freshness.head_covers`). The freshness gate found five paths at `d97743572` whose
latest change no row covered (four rowed here, one by #1774); every other changed path has a covering row (written by the ARCH-FREEZE session or by
earlier items). Not judged by me: whether each older covering row describes its change well; the gate decides coverage,
not wording.

Product PRs of the window and their paths (from `git diff` per merge): #1730 `spine_payload_codec.py`; #1737 two
enterprise-audit impact files; #1739 `companion.py`, two LKW tests, `colocated_worker.py`; #1734 `agent_engine.py`,
`llm_task_classifier.py`, `rules_task_classifier.py`, `task_classifier.py`, `host_orchestration_planner_classifier_wiring.py`,
, `uaep_executor.py`; #1751 (R2) nine nexus paths; #1749 `deadline_scope.py`, `runtime.py`,
`attestation_demo/host/factory.py`; #1752 `cli/doctor.py`; #1755 ten SQLite store paths; #1764 `graph_executor.py`,
, `posture_contract.py`; #1761 `orchestration.py`, `runtime.py`; #1769 and #1766
`model_call_attribution.py`.

New module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp4_prod_delta.py` (head `d97743572`, wired in
`_prod_delta_disposition.py`, head added to the allowed set). Four rows (the fifth path, `model_call_attribution.py`, is rowed by #1774):

| Path | Latest change | Disposition (short) | Witness |
|---|---|---|---|
| `intergrax/applications/_shared/business_outcome_webhook_verifier.py` | `ac91518e1` (AFS-W2-09-R1) | `hmac.compare_digest` on `str` instead of UTF-8 bytes; same result for ASCII; **behaviour change observed, not repaired (product code is out of scope)**: a non-ASCII signature header raises `TypeError` instead of `ValueError`; still fails closed; no product caller | `tests/unit/applications/test_business_outcome_webhook.py` |
| `intergrax/queueing/providers/document_store/colocated_worker.py` | `204e16d62` (#1739) | `drain_once` delegates to `_drain(claim_slot_held)`; claim slot handed over to the claimed rows once, settled exactly once even if `claim_pending` raises | `tests/unit/queueing/test_document_store_worker_in_flight_count.py` |
| `intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py` | `a546763ac` (#1751), `4d3accabf` (#1734) | classifier gets `spec.production_mode`; planners expose a read-only `production_mode` | `test_ecs_s5_27_n2_posture_rows.py`, `test_ecs_x_prodv_r2_posture_corrections.py` (`tests/unit/runtime/nexus/`) |
| `intergrax/runtime/nexus/uaep/uaep_executor.py` | `4d3accabf` (#1734) | `production_mode` constructor parameter (default False), property, passed to the kernel step context | `test_ecs_s5_27_n2_posture_rows.py` |

Gate changes: `test_roadmap_replay_x_row_head_freshness.py`: the temporary exemption `KNOWN_PENDING_RP4_VIOLATIONS` is
now empty (it held four paths; `model_call_attribution.py` became stale with #1766 after that set was written, so the
real count before this change was five) and `KNOWN_PENDING_RP4_UNROWED_PATHS` stays empty. New seeded negative in the
same file: dropping the four RP4 rows from the real ledger brings back exactly those four paths as unrowed.

The five replay-x files and the five witness files named in the rows were run together after the final edits: exit 0 (138 s).
The rows say "path-exact, not an independent replay", like the earlier modules. The webhook row names a behaviour
that has no test; it is a finding, below.

## 2. COMPAT-X inventory re-measured (clean-state route of GATE-R1)

Route: `tests/qualification/compat_x/_compat_x_clean_registry_state.py` installed on the three inventory readers, registry
read from a fresh child process (the mechanism of `conftest.py`); scratch script `.tmp/session/rp4/dump.py` builds
`build_closed_world_report()` and dumps ids. Two trees, same classifier blobs, each in a fresh process:
`5da1f1462` (the revision the pins were measured at; a scratch worktree, only `_compat_x_clean_registry_state.py`
copied in because that module did not yet exist there) and `d97743572` (this branch).

| Counter | Pinned (`5da1f1462`) | Measured (`d97743572`) |
|---|---|---|
| raw candidates | 7585 | 7585 |
| semantic surfaces | 2086 | 2086 |
| legacy-projected surfaces | 1989 | 1989 |
| exclusions | 5499 | 5499 |
| unclassified | 0 | 0 |
| remainder fingerprint | `7d517b61...e913` | `7d517b61...e913` |
| discovery counts per kind | equal | equal |

Added and removed raw candidates: none. Added and removed surfaces: none. 13 exclusion ids moved by line only (same
call name, same ordinal, same source text at the old line in `5da1f1462` and the new line in HEAD; checked by
`.tmp/session/rp4/moves.py`). No count moved.

| File | Id (call:ordinal) | Old line to new | Cause | Compatibility |
|---|---|---|---|---|
| `intergrax/runtime/nexus/uaep/uaep_executor.py` | `model_dump:1` | 1109 to 1116 | #1734 (`4d3accabf`): +7 lines (`production_mode` parameter, property, step-context argument) | not a break: serialization helper call, same text |
| same | `model_dump:2` | 971 to 978 | same | same |
| same | `model_dump:4` | 938 to 945 | same | same |
| same | `model_dump:5` | 507 to 514 | same | same |
| same | `model_dump:6` | 693 to 700 | same | same |
| same | `model_validate:3` | 507 to 514 | same | same |
| `intergrax/runtime/nexus/llm_task_classifier.py` | `model_validate:1` | 122 to 124 | #1734, #1751 (posture arguments) | same |
| `intergrax/runtime/nexus/orchestration/planning_runner.py` | `model_dump:1` | 357 to 362 | #1751 (`a546763ac`) | same |
| `intergrax/runtime/human/store.py` | `model_dump_json:1` | 124 to 116 | #1755 (`ca45bab16`, SQLite migration lock; file shrinks by 10) | same |
| `intergrax/runtime/long_running/store.py` | `model_dump:2` | 291 to 292 | #1755 | same |
| same | `model_dump:3` | 397 to 398 | #1755 | same |
| same | `model_validate:1` | 975 to 976 | #1755 | same |
| `intergrax/runtime/task_memory/stores/sqlite_task_memory_store.py` | `model_dump:1` | 66 to 63 | #1755 | same |

Classification on the merits: the new keyword parameters and read-only properties of #1734 and #1751 (`production_mode`,
default False) and the lock around the SQLite migration of #1755 add no versioned or persisted surface, no schema or
version constant and no shim; the raw candidate set is identical, which is the machine statement of that. #1739
(`colocated_worker.py`) and #1766 (`model_call_attribution.py`) add no candidate. No compatibility break and no
unapproved shim found in the delta. Not measured by COMPAT-X (observation, as in REPIN_3): fail-closed behaviour
changes of #1734 / #1751 / #1764 (production posture refusals).

## 3. Re-pin of `repin_pdc_x_p7_delta.json`: old id to new id

Only the eight pinned ids that moved (the other five moved ids are not in the fixture). Site text equal before and after
(table above). `measured_at_sha` of the fixture and `PDC_X_P7_REPIN_MEASURED_AT_SHA` set to `d977435723d78...`; no
group, count, added or removed list changed; `test_compat_x_pdc_x_p7_repin_delta.py` is not edited.

| Old id | New id |
|---|---|
| `...uaep_executor.py::module_level.model_dump:1109:1` | `...:1116:1` |
| `...uaep_executor.py::module_level.model_dump:507:5` | `...:514:5` |
| `...uaep_executor.py::module_level.model_dump:693:6` | `...:700:6` |
| `...uaep_executor.py::module_level.model_dump:938:4` | `...:945:4` |
| `...uaep_executor.py::module_level.model_dump:971:2` | `...:978:2` |
| `...uaep_executor.py::module_level.model_validate:507:3` | `...:514:3` |
| `...long_running.store.py::module_level.model_validate:975:1` | `...:976:1` |
| `...planning_runner.py::module_level.model_dump:357:1` | `...:362:1` |

Before: `test_compat_x_pdc_x_p7_repin_delta.py`, exit 1, 1 failed (`test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone`), 6 passed
before `-x` stopped it. After: green (section 6). New file `test_compat_x_rp4_pin_negatives.py`: an altered pinned id
(`+1` line) is not satisfied, an inventory missing one pinned id does not satisfy the pin, and each pinned UAEP id
still names its call at the pinned line. `COMPAT_EXACT_DELTA.json` (shim membership, 512 candidates) is unchanged: the
raw candidate set did not change.

## 4. TRACE-X registry pin of the GraphExecutor router site

The pinned site is the `StrategyExecutionRouter(...)` call in `GraphExecutor.__init__` (kind
`strategy_execution_router_instantiation`). It was pinned at line 282; the verdict of PR 1734 saw it at 286; it is at
**292** at `d97743572` (the `self._router = router or AgentRouter(...)` line named in the brief is at 261 and is not the
registered site). `r5_q04`, `r5_q05` and `r6_q02` failed on the stale line.

Change in `_trace_x_p4_production_composition_registry.py`: the row takes its line from `anchored_call_line(path,
"GraphExecutor.__init__", "StrategyExecutionRouter")`, an AST lookup of the one call of that callee inside that
method. Not weakened: discovery and parity are unchanged; a new or removed site anywhere is still unknown or orphan; the
call moving to another method, a second call in the method, the call gone, the class renamed or the file missing all
resolve to `-1`, which no discovered site has, so the parity gate is red (no guess, no import-time crash). New file
`test_trace_x_p4_anchored_registry_site.py` shows each of these seeded negatives and that unrelated edits above the call
move the resolved line with it. The same was needed for the second router site, `intergrax/runtime/execution/orchestration.py` (`execute_root_task`, pinned 274, now 266 after #1761; found when the first fix still left `q04` red). The other pinned sites keep bare line numbers.

## 5. Findings and what is not green

- Webhook verifier (row 1 above): `hmac.compare_digest(str, str)` raises `TypeError` for a non-ASCII signature header;
  the former bytes comparison returned False and led to the `ValueError`. Product code, left unchanged. Untested.
  The module has no runtime caller today.
- `ROADMAP-REPLAY-X` B6 / PT-PB: `test_roadmap_replay_x_b6_r2_reconciliation.py` ran and passed in this run (section 6); the
  blocked-findings question is the Operator's and the gate was not changed.
- Not run (outside the named scope): the other COMPAT-X files (they read the same unchanged inventory), the
  `dup_x`, `ebh_6`, `s5_30` consumers of the TRACE-X registry, and the full witness set of older rows.
- The COMPAT-X classifier still reads process-global registry state outside the `compat_x` directory (finding of REPIN_3,
  unchanged, owner decision).

## 6. Commands and results

Worktree of this branch, no `-n`, `scripts/hooks/igx_bounded.py run`:

| Group | Files | Result |
|---|---|---|
| COMPAT-X before the change | `test_compat_x_pdc_x_p7_repin_delta.py` | exit 1, 1 failed, 6 passed (`-x`) |
| ROADMAP-REPLAY-X | `test_roadmap_replay_x_row_head_freshness.py`, `..._mechanical_exit_gates.py`, `test_ec03_prod_delta_disposition.py`, `..._repin_window.py`, `..._b6_r2_reconciliation.py` | exit 0, 76 passed (90 s) |
| COMPAT-X | `test_compat_x_pdc_x_p7_repin_delta.py`, `test_compat_x_rp4_pin_negatives.py`, `test_compat_x_registry_state_determinism.py`, `test_compat_x_extension_schema_gate.py`, `test_compat_x_inventory_gates.py` | exit 0, 88 passed (59 s) |
| TRACE-X | `test_trace_x_p4_r5_closed_world.py`, `test_trace_x_p4_r6_closed_world.py`, `test_trace_x_p4_anchored_registry_site.py` | exit 0, 33 passed (186 s) |
| inventory dumps | `.tmp/session/rp4/dump.py` at `5da1f1462` and `d97743572` | exit 0 each |

## 7. Classifier sources, blob ids (`git hash-object`), before and after

| File | Blob before and after |
|---|---|
| `_compat_x_closed_world.py` | `2165a102de9a61b9f0084c7ec0157186a0b311d5` |
| `_compat_x_classifiers.py` | `f50480340abe48a21f945bc2d4d34026b28c034c` |
| `_compat_x_inventory.py` | `a6f390f2413d2f2f8cab4ac16d1503de43a5419c` |
| `_compat_x_discovery.py` | `8d3c5e934466098d102ba40bedbab4839896dde3` |
| `_compat_x_registry_analysis.py` | `00057f8b9002b39013fb7572c88164114d4a671a` |

Identical to `GATE_R1.md` and to `origin/development`; re-checked on the final tree before the commit.

## 8. Merge forward (2026-12-13)

- `git merge origin/development` (`86848accb`), conflict only in `_prod_delta_disposition.py` (both sides added a head, a rows
  list and a ledger entry); resolved by keeping both. The RP4 module lost its `model_call_attribution.py` row (owned by #1774),
  leaving four rows. The freshness seeded negative now expects exactly four paths.
- #1779 requalifies `source_freeze_baseline.json` for `graph_executor.py`; the TRACE-X anchor resolves symbol and expression, not
  a line, so it is unaffected (anchor file run below).
- Same `hmac.compare_digest(str, str)` pattern, observed by reading only, not tested, product code unchanged:
  - `intergrax/http_auth/harness_auth.py:87` (`is_harness_api_key_valid`), value from `X-Api-Key` or `Authorization: Bearer`.
    Callers (`require_harness_api_key`, the admin routes, the MCP principal helper) have no `except TypeError`, so a
    non-ASCII header raises `TypeError` out of the FastAPI dependency; no handler in the module catches it, which by
    reading means an unhandled error (HTTP 500 unless the host installs a global handler; not checked) instead of 401.
  - `slack_signature.py:71` and `teams_signature.py:52`: value from `X-Slack-Signature` and `Authorization`. Called from
    `InteractionIntakeService.intake_http`, whose router (`runtime/interactions/router.py`) catches `TypeError` and
    answers HTTP 422 with the exception text. The request is rejected (fails closed), but with 422 instead of 401.
  - Webhook verifier (section 5): no runtime caller.

## 9. Reconciliation with AFS-W3-23 (#1780, #1781) and later development (2026-12-13)

- Merged base: `origin/development` at `a75edf37c873276a326fa730185ce705ce18fb4a` (merge commits; no rewrite). #1780 and #1781 added paths to the temporary
  exemption sets and changed `uaep_executor.py`, `graph_executor.py`, `agent_engine.py`, `posture_contract.py` after the
  revision measured here; later PRs changed the adaptive promotion files and `tools/invoker.py`.
- Exemption sets, measured with the gate's own functions at the merged HEAD (exact-equality asserts kept):
  `KNOWN_PENDING_RP4_VIOLATIONS` holds twelve stale heads (two application factories, `host_orchestration_planner_classifier_wiring.py`,
  `agent_engine.py`, `graph_executor.py`, `nexus_loop.py`, `posture_contract.py`, `tools/invoker.py`, `uaep_executor.py`, and more); the webhook verifier and
  `colocated_worker.py` entries are gone (rowed here). `KNOWN_PENDING_RP4_UNROWED_PATHS` holds nine unrowed paths (the five of
  #1780/#1781 and the later adaptive, memory, execution and task paths). All of it stays pending and is closed by item ECS-X-PRODV-R5.
- Seeded negative: dropping the four RP4 rows must bring back their four paths on top of the known unrowed set.
- The freshness test file is back in development's line-ending form; `git diff origin/development` shows only the real change.
- COMPAT-X: #1781 added 12 lines above the pinned wire calls in `uaep_executor.py`; six pinned ids moved by line only
  (514 to 526 for `model_dump:5` and `model_validate:3`, 700 to 712, 945 to 957, 978 to 990, 1116 to 1128); re-pinned in
  `repin_pdc_x_p7_delta.json`, `measured_at_sha` and `PDC_X_P7_REPIN_MEASURED_AT_SHA` set to `09cba1adbc75487e949cc7409d77c2c6abc8137b`.
  The five classifier sources are unchanged. TRACE-X: the anchored lookup needs no change.
- Also re-pinned: `tools/invoker.py` `model_dump_json` 2312 to 2319 (#1795, line only).
- Not line-only, not repaired here: later development PRs (adaptive `promotion_authority.py`, `agent_design_search/*`,
  memory trusted-experience files) add new wire candidates. At the merged base the raw count is 7597 against the pinned
  7585 and the remainder fingerprint differs, so the pinned exclusion ids of the adaptive files and the counters need a
  new COMPAT-X measurement and classification of those candidates. The four classifier sources were not changed. That
  re-pin is a separate item; the COMPAT-X inventory gate is red on `development` for the same reason.
- Runs (one run at the previous merged base, a re-run of the freshness file after the last merge; no `-n`, `igx_bounded`): the five replay-x files, the five COMPAT-X files and the three
  TRACE-X files: 185 passed, 12 failed, exit 1. Failed: `test_roadmap_replay_x_mechanical_exit_gates.py` (3) and
  `test_roadmap_replay_x_b6_r2_reconciliation.py` (2), because the pending unrowed and stale paths are unrowed (closed by
  ECS-X-PRODV-R5); `test_compat_x_pdc_x_p7_repin_delta.py` (6) and `test_compat_x_rp4_pin_negatives.py` (1), because of the
  new candidates above. Passing: the freshness file (exact sets), determinism, schema, inventory gates, all TRACE-X tests.

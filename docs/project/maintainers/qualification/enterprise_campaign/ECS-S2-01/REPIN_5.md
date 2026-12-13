# ECS-S2-01-RP5 re-pin 5: REPLAY-X rows, COMPAT-X pins, TRACE-X registry anchors - record (2026-12-13)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S2-01, contract C-GATE).
- Fixed base: `65338a36bdff5943dd4535dfab10ea2a8efa6eb0` (`development` at #1811). The branch is `origin/ecs-s2-01-rp4`
  (PR 1782, `e13b2ac61`) with that commit merged in once (merge commit, fast-forward on the PR branch). `development` was not
  chased afterwards: this record measures one revision.
- Previous re-pin: `REPIN_4.md` (`d977435`). `REPIN_4.md` and earlier records are not edited. Produced by the implementer; not
  an independent verification.

## 1. Result

| Gate | Before (merged base) | After |
| --- | --- | --- |
| REPLAY-X stale row heads | 22 | 0 |
| REPLAY-X unrowed production paths | 31 | 0 |
| `KNOWN_PENDING_RP4_VIOLATIONS` / `KNOWN_PENDING_RP4_UNROWED_PATHS` | 22 / 31 entries | both empty, exact-equality assertions kept |
| COMPAT-X raw candidates | 7597 measured against 7585 pinned | 7597 pinned (remainder 7596) |
| COMPAT-X semantic surfaces / legacy projected / exclusions | 2093 / 1996 / 5504 against 2086 / 1989 / 5499 | pinned at the measured values |
| COMPAT-X unclassified candidates | 0 | 0 |
| COMPAT-X `defect.persisted_without_version` | 6 | 6 (unchanged, no new unversioned persisted write) |
| TRACE-X registry parity (r5 q04, q05; r6 q02) | red: 2 unknown lab sites | green: both sites anchored on symbol and call |

## 2. REPLAY-X: 53 path-exact rows by causing change

Module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp5_prod_delta.py`, head `65338a36b`, wired into
`_prod_delta_disposition.py` (`_ALLOWED_QUALIFICATION_HEADS`, `REPLAY_X_L2_SCOPED_PROD_DELTA`). Every row names the path, the
semantic change read from the real diff of the causing commit, and the witness test that exercises it. Measured with the
gate's own functions (`latest_change_commits`, `row_head_freshness_violations`, `rows_missing_for_changed_paths`).

| Causing change | Rows |
| --- | --- |
| #1780 AFS-W3-23-P3 `3b0c8e485`: serving classification, strict development serving, unwired queue worker | 7 |
| #1788 AFS-W3-23-P4 `9fbd1768d`: NT-13 unconsumed profile values, business agent deployment key | 6 |
| #1809 AFS-W2-03-P13 `74d5e8e7c`: durable security audit trail in the product host | 2 |
| #1808 AFS-W2-08-P41 `91b1293b2`: runtime/execution import hygiene | 11 |
| AHS-XP-01 #1792 `78197ad3d`: Execution-owned root execution port, ADAS adapter | 6 |
| AHS-XP-02 #1789 `b2d31edc1`: aggregate accounting port, price source, ADAS adapter | 2 |
| AHS-XP-03 #1793 `40b235740`: Memory-owned trusted experience port | 6 |
| AHS-XP-04 #1794 `d919674b2`: AHI promotion authority integrity | 2 |
| AHS-XP-05 #1790 `12cadfc31`: stage-aware mandatory evidence for profile promotion | 2 |
| #1800 AFS-W2-03-P7 `a75edf37c`: unset sandbox manager in strict posture | 1 |
| nexus posture: #1781 `09cba1adb`, #1800, #1811 `65338a36b`, #1795 `02f3d12ac` | 8 |
| Total (22 stale heads + 31 unrowed paths) | 53 |

Seeded negative on the real repository (`test_real_ledger_without_the_rp5_rows_is_red_for_exactly_their_paths`): dropping the
RP5 rows brings back exactly the 53 paths, 22 as stale heads and 31 as unrowed. The RP4 negative stays and now expects only
the four RP4 paths. The comment that said a later item closes the rest was removed from
`test_roadmap_replay_x_row_head_freshness.py`: the sets are empty because every path has a row at this base.

## 3. COMPAT-X: 12 new candidates, one by one

Method of `REPIN_4.md` (clean registry state, `_compat_x_clean_registry_state`, fresh process). The new inventory was compared
with the inventory at `d977435` (7585 / 2086 / 5499) id by id; no candidate was removed, no kind changed. The five classifier
sources are byte-identical (blobs `2165a102d`, `f50480340`, `a6f390f24`, `8d3c5e934`, `00057f8b9`, checked with
`git hash-object`); no candidate needed a classifier change, so none is left open.

| Candidate (kind) | Owner change | Classification and reason |
| --- | --- | --- |
| `shim...adaptive.agent_design_search.canonical_execution_adapter.py` (compat.shim, `path.marker:_adapter`) | #1792 | TRANSLATION_ONLY: ADAS adapter over the Execution root execution port; name heuristic, not a compatibility shim |
| `shim...agent_design_search.owner_accounting_adapter.py` (compat.shim, `path.marker:_adapter`) | #1789 | TRANSLATION_ONLY: ADAS adapter over the aggregate accounting port; heuristic hit |
| `shim...agent_design_search.experience_port_adapter.py` (compat.shim, `path.marker:_adapter`) | #1793 | NOT_APPLICABLE (classifier verdict); adapter over the Memory port; heuristic hit |
| `shim...agent_design_search.experience_strategy.py` (compat.shim, `source.contains:adapter`) | #1793 | TRANSLATION_ONLY: the word "adapter" in a docstring; heuristic hit |
| `shim...agent_design_search.search_controller.py` (compat.shim, `source.contains:adapter`) | #1789 | TRANSLATION_ONLY: an import of `canonical_execution_adapter`; heuristic hit |
| `shim...agent_design_search.w2_search.py` (compat.shim, `source.contains:adapter`) | #1792 | TRANSLATION_ONLY: same import; heuristic hit |
| `shim.intergrax.runtime.task.root_execution_port.py` (compat.shim, `source.contains:adapter`) | #1792 | TRANSLATION_ONLY: the docstring names the ADAS adapter; heuristic hit |
| `wire...applications.contracts.business_agent_deployment.py` `model_validate:33:1`, `model_validate:37:2`, `model_dump:37:3` (wire.persistence, 3) | #1788 | in-process validation and dump between the generic host profile and the typed deployment keys; no storage, no wire to an external reader. Exclusion `internal_wire_call_not_public_compat_surface` |
| `wire...agent_design_search.experience_port_adapter.py` `model_dump:81:1` (wire.persistence) | #1793 | the dump is the input of a SHA-256 digest compared with the sealed evidence; never stored. Same exclusion |
| `wire...adaptive.promotion_authority.py` `model_dump_json:48:1` (wire.persistence) | #1794 | the JSON is the input of `package_digest` (SHA-256); never stored. Same exclusion |

Derived: +7 `semantic.shim` surfaces (one per new shim hit), +5 exclusions (the five wire ids), +7 legacy-projected surfaces;
the remainder fingerprint moves from `7d517b61...` to `f7985729ebd5cd45e7394f7fb46b46da0a05db27f2fa8dff6ac8c45d76a17a27`.
Counts never stand alone: `repin_pdc_x_p7_delta.json` records the 12 candidate ids with kind and group (five new groups, one
per last changing commit), the 7 surface ids and the 5 exclusion ids, and the arithmetic tests tie the pins to it.

Other changes of the pin fixture and constants:

- `measured_at_sha` of the fixture and `PDC_X_P7_REPIN_MEASURED_AT_SHA` name `65338a36b`.
- 8 pinned exclusion ids moved by line only and were re-keyed (search_controller 4, w2_search 1, context_manager 3): the old
  ids no longer exist, the new ones name the same calls (#1808 import hygiene and #1792 moved the lines).
- `uaep_executor.py` `model_dump:530:5`: the id is the same string as an old removed id (the call that sat at line 507, then
  514, now at 530 is ordinal 5 again). The id exists in the lineage and now, so it is neither added nor removed: it is dropped
  from both lists (one row from each; the arithmetic is unchanged).
- The `compat.shim` evidence guard moves from previous+14 to previous+21 (519): the seven heuristic hits above.
- Seeded negatives added: for each of three new exclusion ids, an inventory without that id does not satisfy the pin.

`test_nothing_is_unclassified_and_no_persisted_write_lacks_a_version` is green: unclassified 0, `defect.persisted_without_version`
stays 6. The new `sqlite_trusted_experience_store.py` (#1793, owner AHS-XP-03) is not an unversioned persisted write: no
`defect.persisted_without_version` candidate was added, and no product defect is reported for it.

## 4. TRACE-X

The failures named in the order (q04, q05, r6 q02) were not at `orchestration.py` at this base: the `StrategyExecutionRouter`
site there is anchored (RP4) and resolves. The unknown sites were two `RuntimeConfig(llm_adapter=...)` calls in
`intergrax/runtime/execution/lab_reference_agent_runtime.py` (lines 92 and 137 moved to 97 and 142 with the import hygiene of
#1808, five added import lines). Both are already registered lab / non-strict sites (`DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME`,
`build_lab_agent_runtime_config` and `build_stub_agent_runtime_context`); only the line moved, the call and its classification
did not. The two rows are now anchored with `anchored_call_line(path, scope, "RuntimeConfig")` on symbol and call, not on a line.
No site was added to the registry. Seeded negatives: `test_trace_x_p4_anchored_registry_site.py` gets a parity test of both
rows with the discovered keys and a renamed-function case that resolves to the unresolved line (which turns parity red).

## 5. Findings (not repaired here; no product code is in scope)

1. No witness test: `applications/governed_contractor_application/.env.example` (default of the strict-serving key flipped to
   false in #1780): the refusal is tested, the shipped example value is not read by any test.
2. No witness test: `runtime/execution/suspended_operation/agent_governance_reentry_grant.py` (#1808): no test calls
   `prepare_agent_governance_grant_for_reentry`; the row says so.
3. Static witness only: `runtime/execution/trace_persistence_models_bridge.py`: an AST test, the `__getattr__` alias is not
   resolved at runtime by a test. `agent_design_search/sqlite_experience_store.py`: docstring-only change, no test.
4. `contracts/environment_profile/sub_profiles.py` (#1788): `HostDeploymentProfile` lost its typed field
   `business_agents_deploy_enabled` (moved to `BusinessAgentDeployment`); a caller that reads the attribute directly breaks.
5. `agent_design_search/search_controller.py` (#1789): owner accounting is now the default, so reserve and settle always account
   (before: skipped when no settings were injected). Behaviour change of the default path.
6. `nexus/tools/invoker.py` (#1795): the middle failure branch now also honours cooperative cancellation.
7. Carried from `REPIN_4.md`: `hmac.compare_digest(str, str)` raises TypeError for non-ASCII input in several places
   (untested); the COMPAT-X classifier reads global registry state outside the `compat_x` directory (owner decision, the
   classifier sources are Operator-reserved).

## 6. EC03 settled paths (ledger validation)

Two of the 53 paths (`lab_reference_agent_runtime.py`, `presets.py`) are EC03 accounting paths, and `lab_reference_agent_runtime.py`
is one of the five settled residuals whose row must carry the settlement head. The freshness gate needs a row at a head that
covers the later change, so these two paths now carry one additional row at the RP5 head. Changes (all in
`tests/qualification/roadmap_replay_x/`): `scoped_prod_delta_disposition_violations` accepts, for a settled residual path, the
settlement head or the RP5 head and no other head; the EC03 tests read the EC03-era rows (head not RP5) exactly as before and a new
test pins that the later rows are exactly those two paths and that each keeps exactly one EC03-era row. First final run showed
this as 6 failures (`wrong_qualification_head`, partition of the EC03 rows); fixed, not skipped.

## 7. Runs (real exit codes)

Final package on the committed tree (HEAD `23bc28c39`, one `uv run pytest`, no `-n`, bounded runner, 13 files): five REPLAY-X
files (`row_head_freshness`, `mechanical_exit_gates`, `ec03_prod_delta_disposition`, `repin_window`, `b6_r2_reconciliation`),
five COMPAT-X files (`pdc_x_p7_repin_delta`, `rp4_pin_negatives`, `registry_state_determinism`, `extension_schema_gate`,
`inventory_gates`), three TRACE-X files (`p4_r5_closed_world`, `p4_r6_closed_world`, `p4_anchored_registry_site`):
exit 0, 205 passed. The earlier run of the same package before the section 6 fix: exit 1, 198 passed, 6 failed.

## 8. Validity

The result holds at the base `65338a36b` only. `development` after it is measured at the joint revision of ECS-S6-01. The
pre-commit `ECX-X-PRODV-R5` spelling named in the order was not found in any file, commit message or the PR text; the sentence
that said a later item closes the rest was removed (section 2).

# AFS-W3-22-P27 phase A: Replay-X freshness, EE-final pin and COMPAT-X re-pin preparation

Status: preparation record (implementer-authored, not an independent audit). Specification:
`docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Measured at candidate stabilization point S = `development` `008513a0e676a01de4e548a419035b394460ef28` (PR #1999).
S is not final. Nothing in this record is a final pin: the Replay-X rows are written (they stay valid when more
commits land, only newly changed paths need new rows); the EE-final pin and every COMPAT-X / p7 value are NOT moved
or applied. The COMPAT-X path `intergrax/runtime/execution/budget/call_bound.py` is an open Operator decision and is
not added, mapped or excluded anywhere below.

## 1. Replay-X freshness (rows written)

Window base `d0f2a205eba21aa52e36baac7816b1afe5bf15bc`, product roots `intergrax`, `agents`, `applications`.
Gate result at S before the rows (`latest_change_commits`, `row_head_freshness_violations`,
`rows_missing_for_changed_paths` against the full ledger): 34 stale row heads and 57 unrowed paths, 91 paths.

Written: module `tests/qualification/roadmap_replay_x/_afs_w3_22_p27_prod_delta.py`, wired in
`_prod_delta_disposition.py` (import, heads in `_ALLOWED_QUALIFICATION_HEADS`, row list appended). 90 rows in 15
heads (the head is the squash commit of the latest PR that changed the path; the text states the net change read in
the diff). 90 + 1 pending = 91.

| Head | PR | Rows |
| --- | --- | --- |
| `008513a0e` | #1999 AFS-W3-22-P23 (also carries the mechanical #2001 ruff changes in six of its paths) | 29 |
| `4e82be044` | #1966 AHS-W5-01 | 18 |
| `8880aa57a` | #1962 ECS-S5-42-P34 | 11 |
| `47b704125` | #1991 AHS-W3-04 | 5 |
| `28774f9ac` | #1970 ECS-S5-42-P35 (includes the earlier #1955 P32 changes of the same files) | 4 |
| `accbaae90` | #1961 AHS-W4-01 | 4 |
| `c15f0263b` | #1979 ECS-S5-42-P36 | 3 |
| `ce1d02775` | #1989 ECS-S5-42-P37 | 3 |
| `fb6a773a3` | #1983 AFS-W3-22-P29F | 3 |
| `8f7b2df6b` | #1994 AFS-W3-22-P61 | 2 |
| `99887d1b2` | #1990 AHS-W3-02 follow-up (includes #1982) | 2 |
| `736a978d7` | #1965 AHS-W2-04 | 2 |
| `d243c329d` | #1986 AHS-W3-03 | 2 |
| `1725ee5aa` | #1963 AHS-W2-03 | 1 |
| `9fb93a636` | #1967 AHS-W3-01 | 1 |

PRs of the coordinator list that changed no product path: #1964, #1995, #1996, #2000. PRs that changed product paths
but are covered by a later head of the same path, so they have no row of their own: #1955 (redis, in-memory and
sqlite idempotency store, contract; covered by #1970), #1973 (w2_search; covered by #1966), #1982 (blinded and
pairwise comparison; covered by #1990), #2001 (six modules; all six are changed again by #1999). The remaining PRs
of the list (#1961, #1962, #1963, #1965, #1966, #1967, #1970, #1979, #1983, #1986, #1989, #1990, #1991, #1994, #1999)
are the heads above.

Evidence actually run on the tree that carries the rows (one pytest process, 36 files, all named in the rows):
1013 passed, 1 skipped, 148 s. The skip is `tests/unit/runtime/workspace/test_shadow_workspace.py:93` (the OS refuses
link creation); the two #1983 rows that name that file say so. `applications/local_workspace_application/tests/
test_lkw_evidence_live_smoke.py`: 11 passed (it is the evidence of the #1999 rows that name it). No row claims a run
that was not made.

### The PostgreSQL adapter row (kept pending, not rowed)

`intergrax/integrations/providers/relational_store/postgresql/adapter.py`: latest change `5f88e8110` (#1948, P31,
rollback on execute failure); older row exists, so the gate reports `stale_row_head`. The check this environment
lacks: `tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py` fails at collection
with `ModuleNotFoundError` (`from psycopg import pq`), because `psycopg` is not installed in the project venv. Run
here: `tests/unit/integrations/test_ecs_s5_42_p31_postgresql_execute_rollback.py` (2 passed) and
`tests/unit/integrations/providers/relational_store/test_postgresql_cancel_bound.py` (5 passed). CI covers the
missing file: `.github/workflows/unit-tests.yml` installs `--extra integrations-postgresql`
(`psycopg[binary]>=3.1`) and notes that `tests/unit` imports psycopg at collection. Installing a vendor package
locally is outside the environment freeze, so no row is written; the path stays in the known pending set. A row may
be written once the bounded-fetch file has been run where psycopg exists (CI) and its result is cited.

## 2. EE-final pin (prepared, not moved)

Test: `tests/unit/runtime/architecture/test_ee_final_enterprise_execution_engine_certification.py::
test_ee_final_enterprise_no_execution_core_drift_since_revalidation` (red). It runs
`git diff --name-only <REVALIDATION_COMMIT>..HEAD -- intergrax/runtime/execution` and requires empty output. The pin
is `02cebbaf763f72ad179709ef04ba0dbc76c6d28f`, stored in two files:
`tests/unit/runtime/architecture/_ee_final_enterprise_facts.py:56` and
`tests/unit/runtime/architecture/_ee_b2_final_facts.py:15`.

Drift `02cebbaf7..008513a0e` under `intergrax/runtime/execution`: 4 commits, 7 files.

| Commit | Files | What the change does |
| --- | --- | --- |
| `8880aa57a` #1962 P34 | `suspended_operation/pause_required.py` | The frozen dataclass exception is annotated through `interpreter_settable` (so contextlib can set traceback state) and one message is joined. No change of what is raised or when. |
| `8f7b2df6b` #1994 P61 | `context_engine_resolver.py` | An `engine_ref` is checked as identifiers and must be permitted on the registry (`is_engine_ref_permitted`) before any import; otherwise `ContextEngineRefNotPermittedError`. Strengthens the gate (refuses earlier). |
| `4e82be044` #1966 AHS-W5-01 | `budget/aggregate_accounting.py`, `budget/call_bound.py` (new), `budget/consumption.py` | A durable candidate limit with a `CANDIDATES_EXHAUSTED` outcome; a per-call token bound module; a `note_call_charged` hook in consumption accounting. Budget enforcement is added, none removed. |
| `008513a0e` #1999 P23 | `application_graph_spec_to_plan.py`, `host_orchestration_planner_classifier_wiring.py` | A resumed plan is re-seeded only when the paused plan was seeded from this topology; the planner graph is narrowed to the capability's nodes. |

What the test's own contract demands before the pin may move (the P45 and P22 precedent, files named in
`EE_FINAL_EXECUTION_CORE_DRIFT_REVIEW.md` and the certification):

1. Per-commit rows 182 to 185 in `docs/project/maintainers/qualification/EE_FINAL_EXECUTION_CORE_DRIFT_REVIEW.md`
   (the file covers rows 1-181 up to `02cebbaf7`; its closing rule says
   `git log --format=%h 1b130296b..<tip> -- intergrax/runtime/execution` must equal the row count: 181 + 4 = 185 at S),
   a re-check section, an "Evidence tests run" section for this move, and the header lines 3, 6 and 7 (pin, coverage,
   status) updated.
2. The certification table row in `docs/project/maintainers/qualification/
   EE_FINAL_CROSS_SESSION_ENTERPRISE_EXECUTION_ENGINE_CERTIFICATION.md` (rows at lines 44-45, the row that carries
   `02cebbaf7`; the note at line 89) updated to the new pin, still implementer-authored.
3. The pin moved in both fact files to the final S: the one value of final S, no other line.
4. These six evidence files run on that tree and cited: the EE-final certification test,
   `test_ee_b2_final_current_head_ancestry.py`, `test_ee_b2_final_architecture_gate.py`,
   `test_ee_b2_final_fault_matrix.py`, `test_ee_b2_final_invariant_zero_counts.py` (all in
   `tests/unit/runtime/architecture/`) and `tests/unit/docs/test_ee_post_freeze_documentation_gates.py`.
5. The P22 precedent also refreshed three `source_freeze_baseline.json` files and
   `tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py` in the same PR; whether the same files drift at
   the final S was not measured here and is a phase B check.

Pin NOT moved in this phase. A later commit under `intergrax/runtime/execution` adds a row (rule above).

## 3. COMPAT-X re-pin (prepared, not applied)

Measured in a fresh process at S with `_compat_x_clean_registry_state` installed (the same builder the tests use) and,
for the baseline, at `66f8bfc484e4bf03d9fc65fecaad59bd34d1ba7e` in a separate worktree (reproduces the pins:
7612 / 5510 / 2102). Delta by stable identity (wire candidates by `semantic_identity`, the others by candidate id).

| Counter | Pinned (66f8bfc48) | At S | Scenario R: `_persist_report` renamed (see below) |
| --- | --- | --- | --- |
| raw candidates | 7612 | 7641 | 7627 |
| remainder | 7611 | 7640 | 7626 |
| exclusions | 5510 | 5521 | 5521 |
| semantic surfaces | 2102 | 2120 | 2106 |
| legacy projected (closure) | 2005 | 2023 | 2009 |
| `defect.persisted_without_version` | 6 | 20 | 6 |
| `compat.shim` candidates | 522 | 525 | 525 |
| remainder fingerprint | `899fde033240addc...` | `b2d59f0fb4554e12087b8e018fdfbad978378d1a8fe5189ec4e7ca8f9869d561` | `e9dbabf7adf6b54a76890512565d42978a0c98a3c5150bf8b959eed3c6172aa5` |
| unclassified | 0 | 0 | 0 |

The fingerprint and counters move again with every later commit that touches an inventory source; they are
re-measured at the final S. Candidate delta S vs 66f8bfc48: 33 added, 4 removed (7612 + 33 - 4 = 7641).
Added: 15 `wire.persistence` (checkpoint_builder x5 [3 `model_dump`, 2 `model_validate`], selection_report x6,
rubric_assessment, search_controller, stage_lifecycle, tool_invocation_inner_governance), 14
`defect.persisted_without_version`, 3 `compat.shim`, 1 `migration.mechanism`
(`sqlite_aggregate_accounting.py`). Removed: 4 `wire.persistence` (checkpoint_builder.py `model_dump` 8 and 9,
`model_validate` 5 and 6). Surfaces: 18 added (14 `persisted.without_version`, 1 migration, 3 shim), 0 removed.
Exclusions (by id; ids carry the line): 46 added, 35 removed (all `wire`; the ids moved with their lines).

### 3.1 Decision needed before the guards can be re-pinned: 14 new `defect.persisted_without_version`

All 14 are classes of `intergrax/runtime/adaptive/agent_design_search/search_controller.py` (`AdasAccountingSettings`,
`AdasAdmissionContext`, `AdasBudgetAccountingPort`, `AdasEconomicsSettings`, `AdasExperiencePublisher`,
`AdasPublicationSettings`, `AdasSelectionSettings`, `AdasTrialHistoryPort`, `AgentDesignSearchController`,
`ArmMeasurement`, `_ArmMeter`, `_ModelCallRecorder`, `_ModelCallTiming`, `_ModelUsageDrain`). Cause, read in
`_compat_x_closed_world.py` (`_persisted_boundary_without_version`, `_append_persisted_defect`): the module already
had a `model_dump` call, and #1991 added the method name `_persist_report`; the heuristic accepts the substring
`persist_` anywhere in the source as the persistence marker and then flags every unversioned class of the module.
None of the 14 is itself persisted (settings, ports, meters, the controller). Verified by experiment: renaming
`_persist_report` in a scratch worktree at S gives exactly 6 defects again and the Scenario R column above.

Separately, and not a heuristic artefact: `selection_report.py` (#1991) persists a `SelectionReport` through
`SQLiteSelectionReportStore` and its module has no `schema_version` string at all. The closed-world heuristic does not
flag it (no marker in that module). Whether the stored report needs a version is a product question for the owner of
AHS-W3-04, not a re-pin.

Why this is not a plain re-pin: `evidence_guards.defect_persisted_without_version_candidates` is 6 and
`test_nothing_is_unclassified_and_no_persisted_write_lacks_a_version` also asserts that no fixture
`added_candidate_ids` row has that kind, while the fixture equation `previous + added - removed = pin` counts every
raw candidate. Pinning the 20 would require raising that guard and dropping that assertion, i.e. weakening a control.
Options: (R, recommended) a one-line rename of the private method `_persist_report` in `search_controller.py` (product
file, mechanical, outside this item's write set; restores 6 and keeps all guards); (G) raise the guard to 20 with a
class-by-class false-positive analysis recorded and the assertion changed: needs an explicit decision, not
recommended. Phase B follows the decision; the counters below are given for R.

### 3.2 Exact edits (NOT applied; scenario R values, call_bound.py counted as measured)

`tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`

| Line | Old | New | Reason |
| --- | --- | --- | --- |
| 39 | `PDC_X_P7_REPIN_MEASURED_AT_SHA = "66f8bfc4..."` | final S (40 hex) | measurement head |
| 81 | `REPLAY_X_ACCEPTED_REMAINDER_RAW_CANDIDATES = 7611` | 7626 (re-measure at final S) | 7612 - 1 + 33 - 4 - 14 |
| 82 | `...FINGERPRINT_SHA256 = "899fde03...578a"` | `e9dbabf7...72aa5` (re-measure at final S) | inventory changed |
| 83 | `ACCEPTED_CURRENT_HEAD_RAW_CANDIDATES = 7612` | 7627 | 7612 + 19 - 4 |
| 84 | `ACCEPTED_CURRENT_HEAD_SEMANTIC_SURFACES = 2102` | 2106 | 4 added (migration, 3 shim) |
| 85 | `ACCEPTED_CURRENT_HEAD_LEGACY_PROJECTED_SEMANTIC_SURFACES = 2005` | 2009 | closure measured 2009 |
| 86 | `ACCEPTED_CURRENT_HEAD_EXCLUSIONS = 5510` | 5521 | 46 added, 35 removed |

`tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`

| Line | Old | New | Reason |
| --- | --- | --- | --- |
| 5 | `measured_at_sha` 66f8bfc4... | final S | measurement head |
| 43 | `repinned.raw_candidates` 7612 | 7627 | as above |
| 44 | `repinned.remainder_raw_candidates` 7611 | 7626 | as above |
| 45 | `repinned.remainder_fingerprint_sha256` | `e9dbabf7...` | as above |
| 46 | `repinned.semantic_surfaces` 2102 | 2106 | as above |
| 47 | `repinned.legacy_projected_semantic_surfaces` 2005 | 2009 | as above |
| 48 | `repinned.exclusions` 5510 | 5521 | as above |
| 113 | `evidence_guards.compat_shim_candidates` 522 | 525 (see below) | +search_evaluator, +stage_lifecycle, +call_bound |
| 172 ff | `added_candidate_ids` (277 rows) | + 19 rows in scenario R (15 wire, 3 shim, 1 migration; 296) | rows need `id`, `kind`, `group` = `G-<9 hex>` of the last changing commit, `owning_change` equal to `groups[group]` |
| 1929 ff | `removed_candidate_ids` (21 rows) | + 4 rows (checkpoint_builder identities above; 25); none is in the added list | as above |
| 2072 ff | `added_surface_ids` (75) | + 4 (79) | as above |
| 2155 ff | `added_exclusion_ids` (337) | - 23 ids that no longer exist, + 46 (360) | appendix A.1, A.2 |
| 3505 ff | `removed_exclusion_ids` (152) | + 12 (164) | appendix A.3 |
| 115 ff | `groups` | + one entry per new group (below) | attribution |

Check of the equations: 7356 + 296 - 25 = 7627; 5325 + 360 - 164 = 5521; 2031 + 79 - 4 = 2106.

New groups (the last changing commit of the path at S, 9 hex): `G-47b704125` (#1991; selection_report x6 wire and
the search_controller wire row), `G-008513a0e` (#1999; checkpoint_builder x5 added and the 4 removed,
tool_invocation_inner_governance), `G-4e82be044` (#1966; the `sqlite_aggregate_accounting` migration and, contingent on
the Operator decision, the `call_bound` shim row), `G-accbaae90` (#1961; stage_lifecycle wire and shim),
`G-9fb93a636` (#1967; search_evaluator shim), `G-d243c329d` (#1986; rubric_assessment wire). Each group also needs a
`groups` entry (`<9 hex> <subject>`) and an entry in `_KNOWN_GROUPS`. Re-derive with
`git log -1 --format=%h <final S> -- <path>`; the list is as of S. The 19 added rows include the `call_bound` shim row;
if the Operator excludes that path the count is 18, the surfaces 2105, the raw 7626.

`tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`

| Line | Old | New | Reason |
| --- | --- | --- | --- |
| 52-120 | `_KNOWN_GROUPS` | + the groups above | `test_every_candidate_of_the_delta_is_attributed_to_a_ticketed_change` |
| 261 | `... == guards[...] == 6` | unchanged in scenario R | guard stays 6 |
| 263 | `guards["compat_shim_candidates"] == previous + 24` | `+ 27` (`498 + 27 = 525`) | 3 new shim candidates |
| fixture `shim_heuristic_hits` | 28 rows | a row per new shim path that is not already in the accepted list; `search_evaluator` and `stage_lifecycle` are already accepted | the parametrized test at line 238 reproduces each hit |

`tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`: no edit for the 53 accepted added and 3 removed
paths (the measured actual is 54 added, 3 removed; the only path beyond the accepted ones is `call_bound.py`).
`search_evaluator.py` and `stage_lifecycle.py` are already in the accepted list. The `call_bound.py` entry, its
`shim_heuristic_hits` row and the compat.shim guard (525 vs 524) depend on the open Operator decision and are not
prepared.

`docs/project/maintainers/qualification/enterprise_campaign/ECS-S2-01/COMPAT_EXACT_DELTA.json` (the separate
24 added and 2 removed record of the Enterprise Campaign): unchanged.

## 4. p7 inventory test (`test_compat_x_pdc_x_p7_repin_delta.py`)

Run at S (igx_bounded task `p27-p7`): 6 failed, 19 passed of 25. Each failure and its edit (the edits are those of
section 3.2; none is applied):

| Failing test | Cause | Edit that makes it green (scenario R) |
| --- | --- | --- |
| `test_every_added_surface_and_exclusion_is_present_and_every_removed_one_is_gone` | 23 pinned added exclusion ids moved by line (for example `catalog_dispatch.py::module_level.model_validate:75:1`, `search_controller.py::module_level.model_dump:1008:2`) | fixture `added_exclusion_ids`: drop 23, add 46 (A.1, A.2); `removed_exclusion_ids`: add 12 (A.3) |
| `test_the_legacy_projected_pin_matches_the_reconciliation_closure` | 2023 != 2005 (2009 in R) | recon line 85 and fixture line 47: 2009 |
| `test_nothing_is_unclassified_and_no_persisted_write_lacks_a_version` | 20 defects, guard 6 (section 3.1) | rename `_persist_report` (R); no guard change |
| `test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory` | inventory changed | recon line 82 and fixture line 45 |
| `test_the_current_head_inventory_gate_is_green_at_the_repinned_counters` | 6 violations (raw, exclusions, surfaces, remainder, fingerprint) | recon lines 81-86 |
| `test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation` | 7641 != 7612 | recon lines 81-86 |

The shim gate (`shim_delta_accepted_r5_gate_violations`) at S reports one violation: unexpected added path
`intergrax/runtime/execution/budget/call_bound.py` (Operator decision, section 3).

## 5. What phase B needs

1. Final S, and rows for any product path changed after `008513a0e` (the freshness gate lists them).
2. The Operator decision on `call_bound.py`, and the decision on 3.1 (rename `_persist_report`, option R).
3. Re-measure the COMPAT-X counters and the fingerprint at final S and apply section 3.2 (generate id lists with the
   same method; appendix A is as of S).
4. EE-final: rows 182+ (4 commits at S, more if later commits touch the path), certification row, both pin files, six
   evidence files run.
5. A psycopg-capable run (CI) for the PostgreSQL adapter row, or an explicit decision to leave it pending.

## Appendix A. COMPAT-X exclusion id changes at S (fixture edits for section 3.2)

### A.1 exclusion ids to ADD to added_exclusion_ids (46)

- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.candidate_selection.py::module_level.model_dump:103:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump:346:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump:346:4`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump_json:176:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_validate_json:176:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.rubric_assessment.py::module_level.model_dump:46:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1112:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1138:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1183:5`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1267:4`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:364:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_dump:108:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_dump:115:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_dump:330:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_dump:372:5`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_validate:340:4`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.selection_report.py::module_level.model_validate:403:6`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.stage_lifecycle.py::module_level.model_dump:130:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_search.py::module_level.model_dump:355:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_search.py::module_level.model_dump:358:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_dump_json:120:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_dump_json:130:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_validate_json:125:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_validate_json:135:4`
- `exclusion.wire.intergrax.runtime.human.pause.py::module_level.model_dump:586:1`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:143:3`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:144:4`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:182:5`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:184:6`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:418:10`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:427:11`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:79:2`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:81:1`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:186:7`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:188:8`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:342:9`
- `exclusion.wire.intergrax.runtime.long_running.coordinator.py::module_level.model_validate:198:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:226:4`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:362:2`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:368:5`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump_json:217:3`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_validate:76:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump:1352:2`
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump_json:2500:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.tool_invocation_inner_governance.py::module_level.model_dump:79:1`
- `exclusion.wire.intergrax.tools.execution_models.py::module_level.model_dump_json:77:1`

### A.2 exclusion ids to DROP from added_exclusion_ids (they no longer exist; moved by line) (23)

- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.candidate_selection.py::module_level.model_dump:92:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump:205:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump:205:4`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_dump_json:148:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.hooks.py::module_level.model_validate_json:148:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1008:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1034:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:1079:4`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.search_controller.py::module_level.model_dump:337:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_search.py::module_level.model_dump:336:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_search.py::module_level.model_dump:339:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_dump_json:112:1`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_dump_json:122:3`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_validate_json:117:2`
- `exclusion.wire.intergrax.runtime.adaptive.agent_design_search.w2_store.py::module_level.model_validate_json:127:4`
- `exclusion.wire.intergrax.runtime.long_running.coordinator.py::module_level.model_validate:182:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:225:4`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:359:2`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump:365:5`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_dump_json:216:3`
- `exclusion.wire.intergrax.runtime.nexus.tools.catalog_dispatch.py::module_level.model_validate:75:1`
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump:1249:2`
- `exclusion.wire.intergrax.runtime.nexus.tools.invoker.py::module_level.model_dump_json:2390:1`

### A.3 exclusion ids to ADD to removed_exclusion_ids (they existed at 66f8bfc48 in the baseline, moved by line) (12)

- `exclusion.wire.intergrax.runtime.human.pause.py::module_level.model_dump:603:1`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:130:1`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:131:2`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:169:3`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:171:4`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:392:9`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:401:10`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_dump:81:8`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:173:5`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:175:6`
- `exclusion.wire.intergrax.runtime.long_running.checkpoint_builder.py::module_level.model_validate:316:7`
- `exclusion.wire.intergrax.tools.execution_models.py::module_level.model_dump_json:72:1`

## 6. Update after the S correction (provisional state)

S moves: three Enterprise Campaign product changes land first. Everything measured above against `008513a0e` is
provisional: the Replay-X rows for later product commits, the COMPAT-X counters (7612/5510/2102/2005 and the remainder
fingerprint), the 16 stale exclusion ids (Appendix A) and the EE-final pin `02cebbaf7` are NOT moved on this branch.

Done independent of S: Replay-X rows for 90 product paths up to `008513a0e` (section 1); the thirteenth COMPAT-X member
`call_bound.py` (Operator decision 2026-12-14, independent TRANSLATION_ONLY confirmation at `85521d1e9`) in the shim
fixture, `COMPAT_EXACT_DELTA.json` `later_membership`, the repin delta fixture (29 heuristic hits) and
`ECS-S2-01/EVIDENCE.md` with its limits; the ECS-S2-01 24/2 `counts` block and all negative controls are unchanged.

Open decision (product file, outside this item): the 14 `defect.persisted_without_version` candidates of
`search_controller.py` come from the method name `_persist_report` (PR 1991). Option R renames it (one line, 6 defects
again, counters of scenario R in section 3); option G raises the guard from 6 to 20 (weakens a control, not recommended).

Repeatable final re-pin at S (run in the worktree, `PYTHONPATH=.`, interpreter `.venv/Scripts/python.exe`):

1. `git fetch origin development`, then bring origin/development into the branch.
2. Replay-X: the freshness gate at the new tip (`gate27`) lists new stale or unrowed paths; add rows to the row DSL,
   regenerate `tests/qualification/roadmap_replay_x/_afs_w3_22_p27_prod_delta.py` (`p27gen`), then `ruff format` and
   `ruff check`.
3. COMPAT-X: fresh-process closed-world dump at S (`c27dump`), diff against the 66f8bfc48 dump (`c27diff`, `c27fx2`,
   `c27grp`), then edit: `_compat_x_semantic_identity_reconciliation.py` (line 39 and lines 81-86),
   `repin_pdc_x_p7_delta.json`, `accepted_shim_delta_replay_x_05549f9.json`, `test_compat_x_pdc_x_p7_repin_delta.py`
   (`_KNOWN_GROUPS`, shim guard), `COMPAT_EXACT_DELTA.json` and `EVIDENCE.md` (member list only, never the counts block).
4. EE-final: `git log --format=%h 1b130296b..<S> -- intergrax/runtime/execution` must equal the drift review row count;
   add rows 182+ per commit (section 2), a re-check and an evidence section, the certification row, and the pin
   `REVALIDATION_COMMIT` in `tests/unit/runtime/architecture/_ee_final_enterprise_facts.py` and `_ee_b2_final_facts.py`;
   then the six evidence files.
5. Targeted tests, `igx_gov prepush`, push; open the PR only after S is final.

## 7. Update to the development tip fe179fb2e (still provisional; S not set)

### 7.1 Persisted-schema reconciliation (section 3.1 is closed)

- `tests/qualification/compat_x/_compat_x_persisted_schema_reconciliation.py` holds one row per exact (module_path, class_name) of the
  `defect.persisted_without_version` finding set. 20 live findings, 20 rows, 20 assessed `not_a_persisted_schema`, 0 open blockers.
  Each row has kind, reason, evidence (file, line, anchor text checked on that line), the carrier record, its store and its version status.
- The detector and the product names are unchanged (options R and G stay rejected). The count is `len(table)`.
- Sites now derived from the table: `test_compat_x_persisted_r2_p0_gates.py`, `test_compat_x_versioning_r1_gates.py` (two),
  `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py` (two), `test_compat_x_pdc_x_p7_repin_delta.py` (two),
  and `repin_pdc_x_p7_delta.json` `defect_persisted_without_version_candidates` 6 -> 20.
- `test_compat_x_persisted_schema_reconciliation.py`: 23 passed after the review corrections (7 positives; negatives for an extra class, another module, a swap at equal count, a stale row, a missing reason or evidence, a moved evidence line, a serialized class, a duplicate row, a duplicate live finding, a bad kind, a bad assessment and a missing carrier).
- A class that is durable and unversioned would be an `open_blocker` row and fails the table test; there is none.

### 7.2 Replay-X rows to the tip

Rows added (10 paths, 6 heads): frozen_exception.py (98c38e95a), sqlite_trusted_experience_store.py (e9145de37), selection_report.py and
w2_store.py (4acc49a34), the three P67 stores (ca7f09e9b), invoker.py (45171b134), the two LKW intake fixtures (d49e732a4).
Evidence files ran green (p27-ev2, exit 0). Freshness gate: 1 stale (the pending PostgreSQL adapter), 0 unrowed.

### 7.3 Stale wire ids to re-pin at S (line shift by PR 2015, 2012, 2009)

`repin_pdc_x_p7_delta.json` ids with line numbers that no longer match the files: sqlite_trial_journal.py `model_dump:63:1`, `model_validate:72:2`;
w2_store.py `model_dump_json:112:1`, `:122:3`, `model_validate_json:117:2`, `:127:4`; invoker.py `model_dump:1179:2`, `:1249:2`, `model_dump_json:2243:1`, `:2390:1`.
Regenerate with the section 6 procedure (c27dump/c27diff) at S; sqlite_experience_store.py, selection_report.py and sqlite_accounting_store.py also gain wire sites.

### 7.4 PR 2018 (open, read only, not merged here)

Touches invoker.py, declarative_enforcer.py, side_effect_authorization_errors.py, LKW host factory, host_runtime_composition, indexing_governance (new),
workspace_routes, workspaces/service.py plus tests. Effect on this record: the invoker.py Replay-X row needs a new head (the PR squash) and its
evidence should include the new `test_ecs_s5_39_opp_no_rule_no_port.py`; the other product paths have no row yet and need rows at S if they changed after the window base;
the COMPAT-X counters, exclusion ids and the shim guard move for all of them; the EE-final drift review is affected only for files under
`intergrax/runtime/execution` (none listed). Fixtures with an enforce pack and `inline_rules=[]` no longer mean allow all
(for example `tests/qualification/pdc_x/xd/test_xd_03_agent_governance.py`, `state_x/_r3_r2_support.py`, `dist_scale_x/p3_strict_http_stack.py`,
`tests/unit/autonomous_work/uca6c_r5_r2_strict_fixtures.py`); their evidence needs a recheck after the merge.

### 7.5 Left for S

Counters 7612 / 5510 / 2102 / 2005 and the fingerprint (`_compat_x_semantic_identity_reconciliation.py:39`, `:81-86`), shim guard 522 -> 525 in the fixture,
`_KNOWN_GROUPS`, exclusion ids (7.3 plus A.1-A.3), invoker.py and new product rows, EE-final rows 182+ and both facts files (`REVALIDATION_COMMIT`), re-run of the freshness negatives.

### 7.6 Review corrections (independent review of the 20 dispositions)

- AdasAdmissionContext now cites contracts.py:1950 (bundle `schema_version`), not :453 (AdasOperationalEnvelope); AdasSelectionSettings also cites :1950.
  A test pins both.
- AdasAccountingSettings and AdasBudgetAccountingPort: the carrier claim is limited to the owner accounting; the injectable store
  `agent_design_search/sqlite_aggregate_accounting.py` has no schema version and is the product item AFS-W3-22-P69 (no product change here).
- Step to fill at S: the subset check in `test_compat_x_pdc_x_p7_repin_delta.py` (added `defect.persisted_without_version` ids within the reconciled ids)
  passes vacuously, because the fixture lists no such ids. Making it fail on an empty list would turn the test red before S, so it is recorded only;
  at S, re-measure the added candidate ids, fill the fixture list and add `assert added_defects` when live findings are not in the baseline.

### 7.7 PT-B01 reds at 562056a8d (tests only, no gate loosened)

- TRACE-X q02, q08, q11: `intergrax/applications/_shared/queue_worker_wiring.py` is found by the marker `TaskCheckpoint` (P33 added the
  `TaskCheckpointPersistence` import and `worker_checkpoint_store_opener`). On the code it only opens the worker's own client of the host checkpoint
  configuration and passes it to the Celery worker app; it holds no resume or restart logic, so it is class A (canonical resume), not a tracing gap.
  Added to the inventory with a "re-read at S" note (AFS-W3-23-P9 may change the file).
- TENANT-X replay carriers 890 vs pin 888: the two new carriers are `search_evaluator.py::SearchEvaluation.tenant_id` (AHS-W3-01 #1967; required owning tenant,
  stamped on the eval runs of both arms; scoring refuses a run of another tenant; the tenant the arms were executed under is not compared with it) and `selection_report.py::SelectionReport.tenant_id` (stores key it as (tenant_id, search_run_id); digest covers it).
  Both TENANT_SCOPED. Interim pin 890 and the digest; the final value belongs to the S procedure (default tenant removal, AFS-W3-23-P9, P10, P41, P69, P70 may move it).
- Left for S additionally: PDC-X inventory freshness (`tests/unit/governance/test_pdc_x_inventory.py`), re-read queue_worker_wiring.py classification (without an opener it opens the default SQLite checkpoint store, so a host with another store must pass the opener), TENANT-X pin and digest, and the products named above.

## 8. Update AFS-W3-22-P72 (development tip 58273c334; S not set)

### 8.1 Product changes since phase A that are covered here

PR 2027 (P41), 2028 (P69), 2029 (A4B, default tenant removed), 2030 (P10), 2032 (P12), 2033 (P70), 2034 (P9), 2035 (P13), 2036 (P15), 2038 (EBH-5 annex row).
Not yet on development: AFS-W3-23-P14 (host checkpoint store, host factories) and Enterprise PR 2018 (LKW split).

### 8.2 Replay-X rows

176 paths in 9 new heads (7a44d20ad, 0d9ed5b7a, 3e1c1db4c, 91619fce9, a6582417c, 267bfa0b2, 949859ca2, d9b3a5464, 374b0003e) were written to
`_afs_w3_22_p27_prod_delta.py`. Each row text comes from the diff of its PR. Documentation and test files carry the nature in the text
("documentation only", "test file"). The PostgreSQL adapter row stays pending (same reason as section 1).

### 8.3 Registry entries

- TRACE-X restart/resume inventory: `paused_row_isolation.py` added (class A: converts `list_paused` rows one by one, logs an unreadable row by
  identity only and skips it; the row stays in the store). `queue_worker_wiring.py` re-read after PR 2034: it also starts
  `schedule_pending_wake_republish`; the republish logic lives in `intergrax/queueing`; still class A. "Re-read at S" stays (P14 may change the file).
- TENANT-X R1 resolutions: new mechanism `PLATFORM_CORE|TENANT_SCOPE_REWRITE|domain:tool_invocation|intergrax/tools/providers/records/service.py::literal_rewrite::_store_partition`
  (PR 2035). It reads `ctx.tenant_id` only and narrows the store partition to that tenant (percent-encoded), so it is classed as a subordinate derivation
  (SANCTIONED_SEMANTIC_AUTHORITY with the `NON_ROOT_DERIVATION` marker, not a critical participant). Counts in the tests: mechanisms 20 -> 21, positive mint/rewrite surfaces 33 -> 34
  (`test_tenant_x_r1_fast.py:62`, `test_tenant_x_p0_current_head.py:122-127`). Frozen id list is ordered by the inventory.
- The tool tenant binding (`tenant_binding.py`, PR 2036) and the Redis key escape add no mechanism: the tenant of the context is the authority and a
  differing input is refused (no rewrite).

### 8.4 Checks run on this tree

TENANT-X p0/r1/r2/r3/r4 current head, final, replay carrier: 156 passed. TRACE-X closed world gates, STATE-X closed world R1, `test_pdc_x_inventory.py`: green
(the one TRACE-X red was the missing `paused_row_isolation.py` entry, fixed). Replay-X ledger file, persisted-schema reconciliation, TRACE-X gates, replay carrier test: 154 passed. Evidence files of the new rows: 1327 passed, 2 skipped, 2 failed.
The 2 failures are `applications/intergrax_assistant_application/tests/host/test_intergrax_assistant_host_smoke.py` (two tests; `UnknownIntegrationError: slug 'log' is not registered`
from `notification_wiring.resolve_host_notification_adapter`). They fail in isolation at aa61e1463 (the parent of #2029) as well, so they are not caused by A4B; they are a pre-existing defect
in that test file or its catalog bootstrap, not repaired here. The assistant rows cite `tests/unit/applications/test_ecs_s5_42_a4b_tenant_required.py` instead.
No real product defect was found in the diffs read; the behavior changes are the intended ones of their items.

### 8.5 Remaining at S (ordered; measurement only)

1. Merge AFS-W3-23-P14 and Enterprise PR 2018 into development; merge development into this branch; set S.
2. `PYTHONPATH=. PYTHONUTF8=1 python gate27.py` (scratch script that lists stale and unrowed ledger paths), then add rows for P14, PR 2018 paths and the
   invoker.py row (new head, add `test_ecs_s5_39_opp_no_rule_no_port.py` as evidence); regenerate the module; `ruff format` and `ruff check` on that module only.
3. COMPAT-X: `c27dump.py` plus `c27diff.py` at S; fixture edits for exclusion ids (appendix A.1-A.3 regenerated); stale wire ids of 7.3 plus new wire sites
   (promotion_*.py, sqlite_archive.py, sqlite_aggregate_accounting.py, paused-row and records changes) re-measured.
4. Counters 7612 / 5510 / 2102 / 2005 and the fingerprint at `_compat_x_semantic_identity_reconciliation.py:39` and `:81-86`; shim guard 522 -> 525 and `_KNOWN_GROUPS`.
5. p7 subset check (7.6): fill the fixture list of `defect.persisted_without_version` ids and add `assert added_defects`.
6. Stale STRICT fixtures with `inline_rules=[]` (list in 7.4) rechecked after PR 2018.
7. EE-final: recheck drift with `git log --format=%h 1b130296b..<S> -- intergrax/runtime/execution` (new since phase A: P70 `call_bound.py`,
   `call_charge_context.py`, `consumption.py`), add rows 182+ and move `REVALIDATION_COMMIT` in `_ee_final_enterprise_facts.py:56` and `_ee_b2_final_facts.py:15`.
8. TENANT-X: final carrier pin `TENANT_X_REPLAY_HEAD_CARRIER_TOTAL` (interim 890) and `TENANT_X_REPLAY_CLASS_FIELD_IDS_SHA256`; re-count mechanisms and surfaces (21 / 34 now).
9. TRACE-X: re-read `queue_worker_wiring.py` and any P14 file with the markers; PDC-X inventory freshness (`test_pdc_x_inventory.py`).
10. Re-run the freshness negatives (`test_ec03_prod_delta_disposition.py`, the long freshness file once) and the reconciliation test; then prepush.

## 9. Final pins at S df28b1895 (AFS-W3-22-P27)

Branch combined with `df28b1895593e63ef7c58b4da2d50d5c3ec871ec`; no product file edited.

- Replay-X: 53 rows added for the product paths changed since 58273c334 (P14, P16, P17, P18, P21, P22, P23, OPP and two
  tests-only heads). The Postgres adapter row stays pending (needs a psycopg run in CI).
- C4 (EBH-7 F10): all 53 paths of `git diff --name-only 58273c334..df28b1895 -- intergrax agents applications` match an
  existing rule; no rule added.
- COMPAT-X, measured in a fresh process at S: raw 7640 (was 7612), remainder 7639 (7611), surfaces 2130 (2102),
  legacy projected 2033 (2005), exclusions 5510 (5510), compat.shim 525 (522), fingerprint
  `e99e429b9b31d1c7c17779c6d834f48d33f48146148349a4c692241f6c62634a`. `defect.persisted_without_version` is 20 at S
  and matches the reconciliation table, so the guard did not move. Fixture ids, groups, surfaces and exclusions
  regenerated from the dump diff; `COMPAT_EXACT_DELTA.json` needed no edit (its negative controls pass).
- EE-final: rows 182-188 added, pin moved to S in both facts files, six evidence files pass.
- TRACE-X: `applications/dispute_sim_application/host/factory.py` is now a discovered restart path (P17 injects the
  durable continuation store); listed and classified A_CANONICAL_RESUME.
- TENANT-X (replay carriers 890, R1 21 mechanisms, 34 surfaces) and STATE-X closed world: no change at S.
- Environment: two LKW tests (`test_source_scope_binding_authority.py::test_host_resolved_ask_scope_reaches_retrieval`,
  `test_managed_workspace_api.py::test_sync_search_idempotency_and_workspace_isolation`) fail with `langchain_ollama`
  not installed (embedding provider); they do not touch the changed paths.

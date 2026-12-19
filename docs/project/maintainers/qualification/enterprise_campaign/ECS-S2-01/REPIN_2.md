# ECS-S2-01-RP2 COMPAT-X re-pin 2 and REPLAY-X production-delta disposition - record (2026-12-12)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md
  (ECS-S2-01 R10, ECS-S2-03 R11, S2 entry/exit, rule Q6: a product change after the accepted revision re-runs this
  acceptance).
- Base revision (`development`, red measurement): `9c16dd418843fd67dbedfb4460994870a55d3e5a`.
- Last accepted pin revision: `1de775f89746342837a5e20b740487653c9c6cb2` (ECS-S2-01 re-pin, record `COMPAT_EXACT_DELTA.json`).
- Older records (`EVIDENCE.md`, the ECS-S2-03 records) are unedited.

- Merged base: `development` moved to `51f853905335150505c55667368525cb0ba25daa` (after #1658, #1678, #1680 and
  others); it was merged into the branch. `git diff 9c16dd418 51f853905 -- intergrax agents applications` is empty:
  no product path changed, so the candidate inventory (7585 raw, 2086 surfaces, 5499 exclusions, fingerprint
  `7d517b61...`) and the list of changed product paths are unchanged. The only merge conflict was in
  `_prod_delta_disposition.py`, where development added an AFS-W3-22 row group; both sides were kept.
  The green runs below are at the merged tree.

## Product changes between the pin revision and the base

`git log 1de775f89..9c16dd418 -- intergrax` lists four merged product changes:

| Commit | Change | Effect on the COMPAT-X inventory |
|---|---|---|
| `f94756388` (#1621) AFS-W3-18 | tenant scope, delegated correlation | 3 wire exclusion ids move by line, no candidate change |
| `6003cb0db` (#1627) AFS-W3-19 | tenant propagation on boundary events | none |
| `b7cc95a8b` (#1649) AFS-W2-09 | provider-invocation tenant schema migration 1 to 2 | 2 added candidates and surfaces, 4 exclusion ids move by line |
| `f26e37470` (#1663) TOOL-LIFE-X | bounded PostgreSQL fetch cancel | none |

## Measured inventory delta (pin revision to base)

Both inventories were built with the same unchanged classifier (`build_closed_world_report`, scratch script
`.tmp/session/ecs-s2-01-rp2/dump.py`) in two worktrees. The inventory at `1de775f89` reproduces the old pin exactly
(raw 7583, surfaces 2084, exclusions 5499, legacy-projected 1987, fingerprint `0254fbb9...`), so the scan is a valid
reference. At the base: raw 7585, surfaces 2086, exclusions 5499, legacy-projected 1989, fingerprint `7d517b61...`.

Added candidates (2), both in `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py`, cause
`b7cc95a8b` (#1649):

| Candidate | Kind | Classification |
|---|---|---|
| `const...sqlite_provider_invocation_store.py::_LEGACY_SCHEMA_VERSION` (`"1"`) | version.constant | declared schema-version constant of the store, names the source version of the forward migration |
| `migration...sqlite_provider_invocation_store.py` | migration.mechanism | `_migrate_v1_to_v2`: adds `tenant_id` columns inside `BEGIN IMMEDIATE`, bumps `schema_version` to 2, rolls back and raises `ProviderInvocationPersistenceError` on failure |

Classification on the merits: a versioned, owned, transactional schema migration with an explicit version constant. The
store is the single owner; there is no parallel reader of the old shape, no deprecation alias and no compatibility
shim. Legacy rows get an empty tenant marker and stay invisible to every tenant (fail closed), which is intended by
#1649 and not a compatibility promise. No `compat.shim` member is added or removed (512 shim candidates unchanged), no
`defect.persisted_without_version` candidate appears (guard stays 6, `unclassified_candidate_ids` 0). Result: explained,
re-pinned.

Added surfaces (2): `semantic.const:...:_LEGACY_SCHEMA_VERSION`, `semantic.migration:...sqlite_provider_invocation_store.py`
(same cause). Removed candidates and surfaces: none.

Exclusions: count unchanged (5499); 7 wire ids moved by line only, no id added or removed in substance:

- `sqlite_provider_invocation_store.py` (4 ids, `b7cc95a8b`): 48:1, 73:3, 65:2, 92:4 to 60:1, 85:3, 77:2, 104:4.
- `correlation_persistence.py` (2 ids, `f94756388`): `model_dump_json` 73:2 to 76:2, `model_validate` 84:1 to 87:1.
- `correlation_query_cursor.py` (1 id, `f94756388`): `model_validate_json` 129:1 to 127:1.

No real compatibility defect and no unapproved shim was found in the delta.

## Changed pins

- `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`: raw 7583 to 7585, remainder 7582 to
  7584, surfaces 2084 to 2086, legacy-projected 1987 to 1989, fingerprint `0254fbb9...` to `7d517b61...`,
  measurement revision to the base; exclusions 5499 unchanged.
- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`: id-exact delta (rows above, group `G-b7cc95a8b`).
- `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`: attribution group `G-b7cc95a8b` added to the
  known groups.
- `COMPAT_EXACT_DELTA.json` (this directory): `inventory_repin` carries this re-pin; the previous one is nested as
  `previous_repin`.

No gate, assertion, tolerance or negative control is removed or relaxed. Classifier sources are not touched.

## REPLAY-X production-delta disposition

Product paths merged since the replay re-pin base `4cc2afcb9` (`git diff --name-only 4cc2afcb9..9c16dd418 -- intergrax agents applications`):

| Path | Cause | Disposition row |
|---|---|---|
| `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` | #1649 | already present (`_afs_w2_09_prod_delta.py`, head `68e4100e...`, read against the diff: tenant columns, schema 1 to 2 migration, legacy rows invisible); unchanged here |
| `intergrax/integrations/providers/relational_store/postgresql/adapter.py` | #1663 | **added** in `_prod_delta_disposition.py`: `cancel_backend()` flags an active bounded fetch so it ends with `QueryCanceled` between FETCH statements; otherwise import and format changes. Evidence `tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py`, 26 passed, exit 0, run at `9c16dd418` with `uv run --extra integrations-postgresql` (path-exact, not an independent replay) |

PR 1657 (unmerged) was not taken over: the #1649 row exists on `development` already, and the head `aa63f458...`
is not needed.

## Second merged base: `d0f2a205e`

`development` moved to `d0f2a205eba21aa52e36baac7816b1afe5bf15bc` and was merged into the branch. Unlike the first
merge, this one brings product changes (`git diff 51f853905 d0f2a205e -- intergrax agents applications`: 15 files), so
both inventories were measured again. This section supersedes the statements above that the base inventory and the
changed product paths are unchanged.

COMPAT-X, same classifier, compared id by id with the inventory at `9c16dd418`: raw 7585, surfaces 2086, exclusions
5499, legacy-projected 1989 and fingerprint `7d517b61...` are unchanged; no candidate and no surface is added or
removed. Three wire exclusion ids in `intergrax/applications/_shared/package_wiring.py` moved by line only
(`37b75c6f4`, #1698): `model_dump` 401:2 to 416:2, `model_dump` 448:3 to 463:3, `model_validate` 440:1 to 455:1.
Re-pinned: these three ids in the fixture, the line-move entry in `COMPAT_EXACT_DELTA.json`, and the measurement
revision (fixture, reconciliation module, record) to `d0f2a205e`.

No compatibility break was found in the merged product diff (read for the paths above and the other merged changes): no
shim, no persisted-shape or schema-version change.

REPLAY-X: `git diff --name-only 4cc2afcb9..d0f2a205e -- intergrax agents applications` lists 17 paths (2 at the first
base). All 17 have a disposition row; this merge adds no row of its own. The only conflict was the allowed
qualification-head set in `_prod_delta_disposition.py`; both sides were kept. Two notes:

- `adapter.py` now has two rows for #1663: the TOOL-LIFE-X row of this re-pin and the AFS-W3-22 row from
  `development`. Both are kept.
- `package_wiring.py`, `roster_agent_contract_authority.py` and `model_call_runtime_evidence_adapter.py` were changed
  again by #1698 / #1699 and are covered path-wise only by older W06 rows, whose text and qualification head predate
  those changes. The gate is path-based and passes; this record does not claim a new disposition or evidence run for
  those three changes.

## Commands and results

All files named explicitly, no `-n`, no directory run.

RED at the base (clean tree):

- compat-x, five files (`test_compat_x_inventory_gates.py`, `test_compat_x_pdc_x_p7_repin_delta.py`,
  `test_ec04_compat_exact_delta_negative_controls.py`, `test_compat_x_deprecation_r5_p0_gates.py`,
  `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py`): exit 1, 5 failed, 117 passed (122 tests, 23 min). Failures: `test_the_legacy_projected_pin_matches_the_reconciliation_closure` (1989 == 1987), `test_the_remainder_fingerprint_is_recomputed_from_the_current_inventory` (`7d517b61...` vs `0254fbb9...`), `test_the_current_head_inventory_gate_is_green_at_the_repinned_counters`, `test_a_balanced_substitution_of_an_added_candidate_fails_with_a_fingerprint_violation` (7585 == 7583), and `test_cx_r1_r5_closure_mechanical_inventory_and_delta` (7585 == 7583). No result differed between runs; the earlier "flaky five-test group" was not observed (one red run, one green run per file)
- replay-x, six files (`test_ec03_prod_delta_disposition.py`, `test_roadmap_replay_x_b6_r2_reconciliation.py`,
  `test_roadmap_replay_x_closure_counter_integrity.py`, `test_roadmap_replay_x_mechanical_exit_gates.py`,
  `test_roadmap_replay_x_repin_window.py`, `test_roadmap_replay_x_scoped_path_net_zero.py`): exit 1, 5 failed, 77
  passed (unscoped delta `adapter.py`).

GREEN at the final tree: 

- replay-x, same six files, tree with the new `adapter.py` row: exit 0, 82 passed.
- compat-x, the same five files, tree with the changed pins, fixture and record: exit 0, 122 passed (72 in the first
  three files, 50 in the other two).
- Evidence file of the new row: 26 passed, exit 0.

Final run at the merged tree (`2e0a467e4208c45f98ca66ca182c510f718fa586`, real worktree, files named explicitly):

- compat-x, the five files: exit 0, 122 passed (about 26 min).
- replay-x, the six files: exit 0, 82 passed.
- Not run: the other 15 compat-x files (they do not read the changed pins, fixture or record; no classifier source
  changed), the rest of roadmap_replay_x, and any full or tier-wide suite.

Run after the second merge (`16de5c324`, clean tree):

- the same eleven files (five compat-x, six replay-x) in one `uv run pytest` invocation: exit 0, 204 passed (about
  16 min). The PostgreSQL evidence file of the `adapter.py` row was not re-run.

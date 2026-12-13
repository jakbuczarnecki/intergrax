# ECS-S2-01-RP5 re-pin 5: REPLAY-X rows, COMPAT-X pins, TRACE-X registry anchors - record (2026-12-13)

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S2-01, contract C-GATE).
- Fixed base: `564af5d48b920a5e3c33070bc5112042571a483f` (`development` after P53-era merges). The branch is
  `origin/ecs-s2-01-rp4` (PR 1782). History of this record: measured first at `65338a36b`, `development` merged once at
  `01ba0eda4` (merge `5121b7897`, P46 deduplication), then merged once more at `564af5d48` (merge commit). Everything below is
  stated at `564af5d48`; later `development` is not chased. PR 1828 (STATE-X closed-world red) is on `development` after the
  first base: outside this record and not part of this task.
- Previous re-pin: `REPIN_4.md` (`d977435`). `REPIN_4.md` and earlier records are not edited. Produced by the implementer; not
  an independent verification.

## 1. Result

| Gate | Before (merged base, no RP5 rows) | After |
| --- | --- | --- |
| REPLAY-X stale row heads (RP5 rows removed from the ledger) | 9 pending (other owners) plus 4 of RP5 | the 9 pending stale heads of other owners only |
| REPLAY-X unrowed production paths | 22 pending (other owners) plus 1 of RP5 | the 22 pending unrowed paths of other owners only |
| `KNOWN_PENDING_RP4_VIOLATIONS` / `KNOWN_PENDING_RP4_UNROWED_PATHS` | development at `564af5d48`: 13 / 23 entries (5 of them RP5's) | 9 / 22 entries: not empty. RP5 removed exactly the 5 entries its rows cover; the rest stays with its owner and reason |
| COMPAT-X raw candidates | 7597 measured against 7585 pinned | 7597 pinned (remainder 7596) |
| COMPAT-X semantic surfaces / legacy projected / exclusions | 2093 / 1996 / 5504 against 2086 / 1989 / 5499 | pinned at the measured values |
| COMPAT-X unclassified candidates | 0 | 0 |
| COMPAT-X `defect.persisted_without_version` | 6 | 6 (see section 5) |
| TRACE-X registry parity (r5 q04, q05; r6 q02) | red: 2 unknown lab sites | green: both sites anchored on symbol and call |

## 2. REPLAY-X: 5 path-exact rows, the rest belongs to P46 or to P53

Module `tests/qualification/roadmap_replay_x/_ecs_s2_01_rp5_prod_delta.py`, head `01ba0eda4`, wired into
`_prod_delta_disposition.py`. Measured with the gate's own functions (`latest_change_commits`, `row_head_freshness_violations`,
`rows_missing_for_changed_paths`). The first version had 53 rows. After the merge of `01ba0eda4`, PR 1814 (AFS-W2-08-P46,
`_afs_w2_08_p46_prod_delta.py`, not edited) already covered 51 of them with a row whose head covers the path's latest change;
those 51 RP5 rows were dropped (including the four nexus posture paths of #1811). Rows that came from P46: 59. The text of
the dropped paths was not re-read against P46's text; the gate checks only that the head covers the change.
At `564af5d48` development assigns the #1810 paths (`profile_resolution/*`, `document_store_process_durability.py`, the
cassandra and mongodb adapters, `test_lkw_publication_authority_wiring.py`) to AFS-W2-08-P53 (ARCH-FREEZE); the 7 rows RP5
had written for them were removed so that nothing is rowed twice. Those paths are in the pending set of development again.

Kept (5 rows):

| Path | Why RP5 |
| --- | --- |
| `contracts/environment_profile/presets.py` (#1788), `runtime/execution/lab_reference_agent_runtime.py` (#1808) | EC03 accounting paths; P46 left them pending (section 6) |
| `runtime/adaptive/agent_design_search/experiment_budget.py` (unrowed), `search_controller.py`, `runtime/task/root_execution_port.py` (stale), all #1818 `9a31a80bf` | changed by P47 after the P46 rows; development listed them as pending |

None of the five paths changed in `01ba0eda4..564af5d48`, so no row head had to follow.

Pending sets on `development` at `564af5d48` were taken as they are; only the 5 entries of the paths above were removed
(measured at the merged tree: the gate reports exactly the remaining entries, no more and no less). Every other entry keeps its
reason: AFS-W2-08-P49 (`harness_host_runtime.py`, LKW test composition and tests), P50 (debug app, workflow, organization worker,
`agent_runtime_context.py`, `runtime.py` and others), P53 (`nexus_loop.py`, `uaep_executor.py`, #1810 paths), P57
(reconstruction paths), `redis_idempotency_store.py`.

Seeded negative on the real repository (`test_real_ledger_without_the_rp5_rows_is_red_for_exactly_their_paths`): dropping the
RP5 rows brings back exactly the 5 paths on top of the pending ones: 4 stale heads (the 2 EC03 paths, `search_controller.py`, `root_execution_port.py`) and 1 unrowed (`experiment_budget.py`). The RP4 negative stays (four RP4 paths).

## 3. COMPAT-X: 12 new candidates, one by one

Method of `REPIN_4.md` (clean registry state, `_compat_x_clean_registry_state`, fresh process). The inventory at `65338a36b`
was compared with the inventory at `d977435` (7585 / 2086 / 5499) id by id; no candidate was removed, no kind changed. The five classifier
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

Re-measure at the merged base `01ba0eda4` (13 product files changed since `65338a36b`: `document_store_process_durability.py`,
the cassandra and mongodb adapters, `profile_resolution/*`, `root_execution_port.py`, `experiment_budget.py`, `search_controller.py`
and others): the inventory was dumped again and compared id by id with the one above: 0 raw candidates added or removed, no kind
changed, 0 surfaces added or removed, raw 7597, surfaces 2093, legacy projected 1996, exclusions 5504, fingerprint unchanged
(`f7985729...`). Only 4 exclusion ids of `profile_resolution/persistence.py` moved by line (62, 70, 96, 123 to 65, 73, 99, 126:
`model_dump_json` x2, `model_validate` x2, #1810); they are not in the pin fixture, so no re-key. There is no new candidate to
classify. The five classifier blobs are unchanged.

Other changes of the pin fixture and constants:

- `measured_at_sha` of the fixture and `PDC_X_P7_REPIN_MEASURED_AT_SHA` name `01ba0eda4` (counts valid there); at `564af5d48` the six uaep_executor wire exclusion ids moved by line (+11, #P16/P17 posture log lines), the five pinned ones were re-keyed in the fixture, counts and fingerprint unchanged.
- 8 pinned exclusion ids moved by line only and were re-keyed (search_controller 4, w2_search 1, context_manager 3): the old
  ids no longer exist, the new ones name the same calls (#1808 import hygiene and #1792 moved the lines).
- `uaep_executor.py` `model_dump:530:5`: the id is the same string as an old removed id (the call that sat at line 507, then
  514, now at 530 is ordinal 5 again). The id exists in the lineage and now, so it is neither added nor removed: it is dropped
  from both lists (one row from each; the arithmetic is unchanged).
- The `compat.shim` evidence guard moves from previous+14 to previous+21 (519): the seven heuristic hits above.
- Seeded negatives added: for each of three new exclusion ids, an inventory without that id does not satisfy the pin.

## 4. TRACE-X

The failures named in the order (q04, q05, r6 q02) were not at `orchestration.py` at this base: the `StrategyExecutionRouter`
site there is anchored (RP4) and resolves. The unknown sites were two `RuntimeConfig(llm_adapter=...)` calls in
`intergrax/runtime/execution/lab_reference_agent_runtime.py` (lines 92 and 137 moved to 97 and 142 with the import hygiene of
#1808, five added import lines). Both are already registered lab / non-strict sites (`DEVELOPMENT_LAB_OR_NON_STRICT_RUNTIME`,
`build_lab_agent_runtime_config` and `build_stub_agent_runtime_context`); only the line moved, the call and its classification
did not. The two rows are now anchored with `anchored_call_line(path, scope, "RuntimeConfig")` on symbol and call, not on a line.
No site was added to the registry. Seeded negatives: `test_trace_x_p4_anchored_registry_site.py` gets a parity test of both
rows with the discovered keys and a renamed-function case that resolves to the unresolved line (which turns parity red).

## 5. The 6 `defect.persisted_without_version` candidates

They are the heuristic findings `missing_schema_version:<class>` of the closed-world discovery, unchanged by this re-pin:
`SQLiteProviderInvocationStore` (`runtime/enterprise_reliability/sqlite_provider_invocation_store.py`),
`DocumentStoreSuspendedExecutionOperationStore` (`runtime/execution/suspended_operation/document_store_suspended_operation_store.py`),
`RuntimeEventPublisher` (`runtime/nexus/orchestration/long_running_bridge.py`), `PackageAgentContractAuthorityError` and
`AgentPackageContractAuthorityService` (`agent_distribution/agent_contract_authority.py`) and `RuntimeRevisionService`
(`agent_distribution/runtime_revision_service.py`). Since when: five findings were pinned by the P0 inventory (certification
document, "Unresolved findings"); the count 6 is asserted in `test_compat_x_versioning_r1_gates.py`,
`test_compat_x_persisted_r2_p0_gates.py` and `..._r5_semantic_identity_reconciliation_gates.py` since the ROADMAP-REPLAY-X L2
corrective wave (`91649e5d8`, 2026-10-30) and as a fixture guard in `repin_pdc_x_p7_delta.json` since `c88f5bcf3` (2026-11-15). Owner:
COMPAT-X-R2 (the certification document lists them as inventory blockers, "not remediated", owned by COMPAT-X-R2); several are
class-name heuristic hits (an error class, a service class) rather than proven unversioned writes, which that owner has to
decide. This re-pin adds none and fixes none; the classifier is Operator-reserved.

`test_nothing_is_unclassified_and_no_persisted_write_lacks_a_version` failed at the RP4 base on the `compat.shim` assertion
(the measured shim candidates, 519, against the stale guard of the RP4 pin), not on the persisted count: unclassified was 0 and
the persisted count was already 6. With the fixture guard re-pinned to the measured value (previous + 21) it passes; the six stayed six. No `defect.persisted_without_version` row was added
(`sqlite_trusted_experience_store.py`, #1793, owner AHS-XP-03, is not an unversioned persisted write).

## 5b. Findings (not repaired here; no product code is in scope)

Read at `65338a36b` while the first RP5 rows were written. Their rows are now P46 rows (or none), so the wording of those rows is
not mine; these notes stay as the findings of this record.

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

## 6. EC03: what the additive rows claim and what they do not

`presets.py` (#1788, PR 1788) and `lab_reference_agent_runtime.py` (#1808 import hygiene) are EC03 accounting paths. P46 left
them pending because every row of an EC03 accepted path must carry `EC04-DELTA-02` and the EC03 `witness=PASS` marker, and
that needs an EC03 replay. RP5 does not fake one: it adds a row outside the EC03 era (head `01ba0eda4`) next to the unchanged
EC03-era row.

- The row claims: the semantic change of the later commit, read from its diff (the NT-13 defaults of `presets.py`; moved
  imports of the lab runtime), that the freshness gate's head covers the latest change of the path, and the named witness
  test files. The row text says so: "additive row of an EC03 path ... no EC03 witness=PASS".
- The row does not claim: any EC03 `witness=PASS`, `EC04-DELTA-02`, or an EC03 replay of PR 1788 / #1808. There is no EC03
  witness for these later changes.
- Checks that still cover it: the witness tests named in the rows (`test_nt13_unconsumed_profile_values_refused.py`,
  `test_audit_ideal_depth_gate.py`, `test_routing_hooks_through_evidence_wrapper.py`); the freshness gate (the row head must
  cover the latest change); the EC03 tests on the EC03-era rows exactly as before (all 26 accepted paths, marker and
  `witness=PASS`, the five settled residuals keep the settlement head); and the exact pin of exactly two EC03 paths with a
  later row, each with exactly one EC03-era row.
- Code: `scoped_prod_delta_disposition_violations` accepts, for a settled residual path, the settlement head or the RP5 head
  and no other.
- Seeded negatives (`test_ec03_prod_delta_disposition.py`): a third EC03 path with a later row makes the pin differ (red);
  an EC03-era row that lost `witness=PASS` or `EC04-DELTA-02` makes the wired-subset check report a violation (red); the
  additive rows themselves must not carry the PASS marker.

## 7. Runs (real exit codes, revision of each)

- At `01ba0eda4` (before the last merge): TRACE-X r5, r6 and anchored-site files: exit 0 (`rp5-tx3`, 223 s). Valid for inputs that
  did not change in `01ba0eda4..564af5d48`; the changed inputs were re-run at `564af5d48` (next item).
- At `564af5d48` + RP5 commits (`213e1e0b0`), one package of 13 files (`rp5-final3`, 637 s): **RED, exit 1: 202 passed, 5 failed**.
  The five red tests, all in the replay-x files:
  `test_roadmap_replay_x_mechanical_exit_gates.py::test_replay_x_prod_delta_empty_since_dup_x`,
  `...::test_replay_x_closure_counters_computed`, `...::test_replay_x_b6_r2_reconciliation_zero`,
  `test_roadmap_replay_x_b6_r2_reconciliation.py::test_r2_reconciliation_clean_at_head`,
  `...::test_r2_ecap_counter_matches_mechanical_counters`.
  Cause: the first test fails because paths changed since the replay base have no ledger row (22 unscoped paths over
  `intergrax`, `agents`, `applications`); the other four are counters derived from the same delta. Attribution, checked in a
  script against the pending sets: all 22 unscoped paths are in `KNOWN_PENDING_RP4_UNROWED_PATHS` or
  `KNOWN_PENDING_RP4_VIOLATIONS` of `test_roadmap_replay_x_row_head_freshness.py` (taken from `development`); none is a path of
  an RP5 row. Owner of the pending paths: AFS-W2-08-P53 (ARCH-FREEZE), with P49, P50, P57 as stated per entry (the #1810 paths
  `profile_resolution/*`, `document_store_process_durability.py`, cassandra and mongodb adapters, the P57 reconstruction
  paths, `redis_idempotency_store.py`, the uca6c marketplace composition, the scoped adaptive intake, certified internal
  identity, `compensation_side_effect.py`, the qualified capability composition). These tests are red at this base and are not
  fixed here: no rows were added for those paths and no test was changed to hide them. **The replay gate does not pass** at
  this revision. Every other file of the package passed (freshness file, EC03 disposition file, repin window, COMPAT-X five,
  TRACE-X three).
- At `1fd30668f` (second integration, commit `1eb7290e1`; nothing re-run, by order): newly integrated PRs made further paths
  pending: stale row heads `memory/contracts/trusted_experience.py`, `memory/stores/sqlite_trusted_experience_store.py`,
  `memory/trusted_experience_service.py`, `agent_design_search/experience_port_adapter.py` (#1837 AHS-XP-03),
  `runtime/adaptive/adaptation_executor.py` (#1834 AHS-XP-04), `relational_store/postgresql/adapter.py` (ECS-S5-34-T1); unrowed
  `agent_design_search/lab_experience_composition.py` (#1837), `runtime/governance/contracts/stage_approval.py` and
  `sqlite_stage_approval_store.py` (#1796 AHS-XP-07). None of them is a path of an RP5 row (the first four and
  `adaptation_executor.py` were RP5 rows in the first version and are covered by P46 rows, which the later PRs outdated). So
  `test_real_ledger_matches_the_exact_known_set` is **RED at `1fd30668f`** for those 9 paths (not run; derived from the gate's own
  functions). None of the five RP5 paths changed in `564af5d48..1fd30668f`; no row head had to follow.
- `igx_goal test-record` refused the runs (stale lease); they are not recorded in the goal.

## 8. Validity

The result holds at the base `564af5d48` only, and the replay gate is RED there (section 7); `development` was not chased afterwards.

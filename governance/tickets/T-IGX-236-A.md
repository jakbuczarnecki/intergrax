# T-IGX-236-A | EC-08: COMPAT-X repin of classified inventory and shim drift

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Classify the closed-world inventory drift since `63005e290`, measured at `development` `5617c23b5`, and repin only
the classified items. Each added or removed candidate carries a `reason` and its last changing commit in
`tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`. None of the edited files is an M-003 excluded path.

Pinned: 103 added and 15 removed candidates (60 and 13 serialization calls, 33 ADAS exports, 3 ADAS version
markers, 2 migration heuristics, 5 and 2 shim heuristic hits).

## Held red (real compatibility break, not pinned)

`migration.intergrax.contracts.evaluation_contracts.py`: `UAEPAgent.get_steps()` gained a required `context`
argument and `resolve_eval_scenario_steps` (used by `uaep_executor.py`) refuses the old signature without a
deprecation path. The current-head count gates stay red by exactly this one candidate until the COMPAT-X owner
either ratifies the break or restores the old signature. Related, not an inventory item: the same module widened
`cost`, `latency_ms`, `tokens` and `total_cost` to optional, so older strict readers would reject a null.

## Recheck after merging `development` `a67571047`

Drift since `5617c23b5`, classified and repinned (measured at `a67571047`):

- #1113: one new reader-only wire call (the operator's package trust file in `strict_serving_package_trust.py`) and
  its exclusion. Raw 7505, remainder 7504, exclusions 5437; surfaces and legacy-projected unchanged.
- #1089, #1106, #1113: shifted line pointers of excluded wire calls (`scheduler.py`, `uaep_executor.py`,
  `long_running_bridge.py`) and of the `admin_service.py` shim evidence line.

`development` also carried an AHE ticket under this id until #1101 moved it to T-IGX-275-A.

Deprecation R5 P0: 37 of 37 passed at `84deb1f2d` (current-head gate again at `a67571047`).

Red with the one held candidate only (current head 7506 raw and 2069 surfaces against pins 7505 and 2068):

- `test_compat_x_pdc_x_p7_repin_delta.py` (5 failed, 20 passed): legacy-projected pin, remainder fingerprint,
  current-head gate, hidden removal, balanced substitution.
- `test_compat_x_versioning_r1_r3_identity_gates.py::test_cx_r1_r3_p0_inventory_reconciliation`
- `test_compat_x_versioning_r1_r5_semantic_identity_reconciliation_gates.py::test_cx_r1_r5_closure_mechanical_inventory_and_delta`
- `test_compat_x_event_evolution_r3_r1_gates.py` (7 failed): combined gate, probes m, q, r, s, current-head inventory
  reconciliation, R3 candidate identity.

## Test contract

- `uv run pytest tests/qualification/compat_x -q` (or the affected node ids)

## Write set

- `governance/tickets/T-IGX-236-A.md`
- `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`
- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`
- `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`
- `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`

## Lifecycle state

quality_gate

## Review

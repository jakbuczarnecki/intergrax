# T-IGX-236-A | EC-08: COMPAT-X repin of classified inventory and shim drift

Mandate: governance/mandates/M-003.yaml
Implementer session: local_1ac2a085-5ad7-4c62-b11b-024c2818fd0c

## Scope

Classify the closed-world inventory drift since `63005e290`, measured at `development` `5617c23b5`, and repin only
the classified items. Each added or removed candidate carries a `reason` and its last changing commit in
`tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`. None of the edited files is an M-003 excluded path.

Pinned: 102 added and 15 removed candidates (59 and 13 serialization calls, 33 ADAS exports, 3 ADAS version
markers, 2 migration heuristics, 5 and 2 shim heuristic hits).

## Held red (real compatibility break, not pinned)

`migration.intergrax.contracts.evaluation_contracts.py`: `UAEPAgent.get_steps()` gained a required `context`
argument and `resolve_eval_scenario_steps` (used by `uaep_executor.py`) refuses the old signature without a
deprecation path. The current-head count gates stay red by exactly this one candidate until the COMPAT-X owner
either ratifies the break or restores the old signature. Related, not an inventory item: the same module widened
`cost`, `latency_ms`, `tokens` and `total_cost` to optional, so older strict readers would reject a null.

## Test contract

- `uv run pytest tests/qualification/compat_x -q` (or the affected node ids)

## Write set

- `governance/tickets/T-IGX-236-A.md`
- `tests/fixtures/compat_x/accepted_shim_delta_replay_x_05549f9.json`
- `tests/fixtures/compat_x/repin_pdc_x_p7_delta.json`
- `tests/qualification/compat_x/_compat_x_semantic_identity_reconciliation.py`
- `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py`

## Lifecycle state

in_progress

## Review

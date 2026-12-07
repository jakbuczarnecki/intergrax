# T-IGX-184-A | governed strict GCA: durable replay stores and post-run governance (EC-05..07)

Mandate: governance/mandates/M-003.yaml
Implementer session: 4497df20-c685-4dfd-a217-f833b8de25e6

## Scope

EC-06 / EC-07 (ENTERPRISE_CAMPAIGN_ROADMAP section 6). Delivered so far: on-disk, tenant-bound, fail-closed
SQLite `RunRecordStore` and `ReplayArtifactStore` with STATE-X classification.

## Test contract

- `uv run pytest tests/unit/runtime/replay/test_sqlite_replay_store.py tests/qualification/state_x/test_state_x_final_r1_closed_world.py`

## Write set

- `intergrax/runtime/replay/sqlite_replay_store.py`
- `tests/unit/runtime/replay/test_sqlite_replay_store.py`
- `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py`
- `governance/tickets/T-IGX-184-A.md`

## Lifecycle state

in_progress

## Checkpoint

Open: post-run governance binding in the Nexus loop (save the run record before evaluation; a failed save,
evaluation or BLOCK fails the run; reject two authorities) and on the UAEP path (no terminal success event before
the verdict); rejection of rules needing steps or artifacts; blank ids in `invoke_post_run_governance` fail closed
when bound; strict GCA host composition (EC-05/07), smoke 3/3, ALLOW/BLOCK and negative tests.

## Review

# AFS-W3-09 - FC-4 red-first replay evidence (T-IGX-043-D, EQOA-A4-002)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-09, Q3 / C-PROD).

## Method

The four FC-4 test files were added by `fe1405db4` (T-IGX-043-D part 1, red-first tests) before the product fix (`41c8174cf` KV durability capability, `69ca445ee` pin-store derivation and guard). A detached throwaway worktree at `fe1405db4` (tests present, product code still pre-fix, literal `is_durable = True`) was used; the main checkout was not touched. Interpreter: project venv Python 3.12.11, `PYTHONPATH` set to the replay worktree so the pre-fix `intergrax` package was imported (verified by the import error path). Replay date 2026-12-10.

## RED at `fe1405db4` (pre-FC4 product)

| File | Result |
|---|---|
| `tests/unit/skills/test_skill_execution_pinning_durability_guard.py` | 10 failed, 2 passed |
| `tests/unit/distributed/test_sqlite_kv_store_durability.py` | 2 failed |
| `tests/unit/distributed/test_redis_kv_store_durability.py` | collection ImportError: `KVDurabilityAttestation` missing |
| `tests/unit/distributed/contracts/test_kv_durability_attestation.py` | collection ImportError (same symbol missing) |

Total: 12 test failures plus 2 collection errors (the typed attestation does not exist pre-fix). Command per file: `python -m pytest <file> -q --tb=line -rf`.

### Failing nodes and reasons (captured at `fe1405db4`)

`tests/unit/skills/test_skill_execution_pinning_durability_guard.py` (10 failed, 2 passed). Guard did not refuse a non-durable store (pre-fix pin stores report literal `is_durable = True`):

- `test_strict_in_memory_kv_store_is_refused`, `test_strict_kv_without_capability_member_is_refused`, `test_strict_in_memory_document_store_is_refused`, `test_strict_document_store_declaring_false_is_refused`, `test_strict_redis_without_attestation_is_refused`, `test_strict_non_durable_kv_with_durable_document_store_is_refused`, `test_strict_explicit_non_durable_pinning_store_is_refused`: `Failed: DID NOT RAISE <class 'intergrax.skills.resolver.SkillResolutionError'>` (test lines 108-152).
- `test_strict_explicit_pinning_store_without_or_nonbool_is_durable_is_refused[pinning_store0]` and `[pinning_store1]`: one raises `AttributeError: '_NoIsDurable' object has no attribute 'is_durable'` (`intergrax/skills/execution_pinning_durability.py:29`, the pre-fix guard reads the attribute unguarded), the other `DID NOT RAISE SkillResolutionError` (test line 173).
- `test_lab_mode_still_allows_in_memory_stores`: `assert True is False` (test line 197; the in-memory pin store reports durable `True` pre-fix).

`tests/unit/distributed/test_sqlite_kv_store_durability.py` (2 failed). Both fail only because the capability does not exist yet, not because of a restart failure:

- `test_sqlite_kv_declares_process_restart_durability`: `AttributeError: 'SqliteDistributedKVStore' object has no attribute 'survives_process_restart'` (test line 19).
- `test_strict_sqlite_kv_is_accepted_and_pin_survives_new_instance`: the same `AttributeError` (test line 34), raised before the new-instance recovery step; the pin-recovery behaviour itself is only exercised GREEN.

`test_redis_kv_store_durability.py` and `contracts/test_kv_durability_attestation.py`: collection `ImportError: cannot import name 'KVDurabilityAttestation' from 'intergrax.distributed.contracts.kv_store'`; no node ran, so these are RED by absence of the typed attestation.

## GREEN at `4c9470ddc` (development)

`python -m pytest <the four files> -q` in one process: 36 passed, 0 failed.

## Acceptance

- Red-first for the guard and for the durable-store behaviour: demonstrated by replay (RED to GREEN across the fix commits).
- EQOA-A4-002 product behaviour (non-durable backing store refused in production mode; Redis durable only through a typed attestation): verified green at current development.
- Historical replay at the Campaign A baseline `258bbf6a` itself was not performed; the replay prefix is the FC-4 test commit, which is the authoritative red-first boundary for this fix.
- Remaining and not closed here: OPEN-ATT-1 concerns the unnamed operator authority for the Redis AOF attestation (a declared, not probed, claim). That is a reserved Operator decision and stays open. Closure of A4-002 in the matrix and FRZ-PRD-07 promotion remain with the independent audit and PT-Q02 / RB-2.

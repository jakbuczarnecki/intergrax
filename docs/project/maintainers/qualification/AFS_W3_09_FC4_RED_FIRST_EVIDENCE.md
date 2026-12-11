# AFS-W3-09 - FC-4 red-first replay evidence (T-IGX-043-D, EQOA-A4-002)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W3-09, Q3 / C-PROD).

## Verdict (read first)

- Red-first is demonstrated for the **strict non-durable-store refusal guard** (pin-store guard tests failing for the real reason: the pre-fix guard accepts non-durable stores).
- The **restart criterion ("restart tests RED before, GREEN after") is demonstrated at the pin store composition** (see "Restart red-first at the composition"): pre-fix, the production composition accepted an in-memory KV or document store, acknowledged a skill pin and lost it in the next process.
- Limit of the GREEN: for those non-durable backends the fixed composition refuses before any pin is written; it does not make them recover. Recovery across processes is shown with SQLite KV only, which already recovered pre-fix (no restart-reason RED exists for the SQLite store itself).
- The SQLite, Redis and attestation files give no restart-reason RED: they fail on the missing `survives_process_restart` attribute or at import (symbol absent).

## Method (HEAD test files against pre-fix product)

Throwaway detached worktree at `fe1405db4` (T-IGX-043-D part 1: tests added, product still pre-fix, literal `is_durable = True`). The four FC-4 test files were then overwritten with the versions from branch head `1e426cec8` (identical to the tests at development `4c9470ddc`), so RED and GREEN use the same test code. `PYTHONPATH` was set to the replay worktree and the failure paths confirm the pre-fix `intergrax` was imported. Interpreter: project venv Python 3.12.11. The main checkout was not touched.

Command (one process, `PYTHONPATH=<replay worktree>`):
`python -m pytest tests/unit/skills/test_skill_execution_pinning_durability_guard.py tests/unit/distributed/test_sqlite_kv_store_durability.py tests/unit/distributed/test_redis_kv_store_durability.py tests/unit/distributed/contracts/test_kv_durability_attestation.py -q --tb=line -rf`
Collection of the two Redis/attestation files aborts the run, so the first two files were then run alone with the same flags.

## RED at `fe1405db4` product + HEAD tests

`test_skill_execution_pinning_durability_guard.py`: 10 failed, 2 passed. Eight failures (the seven `DID NOT RAISE` nodes and the `DID NOT RAISE` parametrization) are the real reason: the pre-fix guard does not refuse a non-durable store. Two failures differ: `test_lab_mode_still_allows_in_memory_stores` (the in-memory pin store reports itself durable, `assert True is False`) and one parametrization of `..._without_or_nonbool_is_durable_is_refused` (`AttributeError` inside the pre-fix guard, not a refusal).

| Node | Failure line |
|---|---|
| `test_strict_in_memory_kv_store_is_refused` | `:109 DID NOT RAISE SkillResolutionError` |
| `test_strict_kv_without_capability_member_is_refused` | `:114 DID NOT RAISE SkillResolutionError` |
| `test_strict_in_memory_document_store_is_refused` | `:124 DID NOT RAISE SkillResolutionError` |
| `test_strict_document_store_declaring_false_is_refused` | `:129 DID NOT RAISE SkillResolutionError` |
| `test_strict_redis_without_attestation_is_refused` | `:138 DID NOT RAISE SkillResolutionError` |
| `test_strict_non_durable_kv_with_durable_document_store_is_refused` | `:144 DID NOT RAISE SkillResolutionError` |
| `test_strict_explicit_non_durable_pinning_store_is_refused` | `:153 DID NOT RAISE SkillResolutionError` |
| `test_strict_explicit_pinning_store_without_or_nonbool_is_durable_is_refused[pinning_store0]` / `[pinning_store1]` | one: `intergrax/skills/execution_pinning_durability.py:29 AttributeError: '_NoIsDurable' object has no attribute 'is_durable'`; other: `:174 DID NOT RAISE SkillResolutionError` |
| `test_lab_mode_still_allows_in_memory_stores` | `:202 assert True is False` (in-memory pin store reports durable pre-fix) |

`test_sqlite_kv_store_durability.py`: 2 failed. Not restart failures:

| Node | Failure line |
|---|---|
| `test_sqlite_kv_declares_process_restart_durability` | `:28 AttributeError: 'SqliteDistributedKVStore' object has no attribute 'survives_process_restart'` |
| `test_strict_sqlite_kv_is_accepted_and_pin_survives_new_instance` | `:59 AttributeError` (same attribute), the final assertion after the second instance already recovered the binding (the `:58` snapshot digest equality passed); pin recovery works pre-fix |

`test_redis_kv_store_durability.py` and `contracts/test_kv_durability_attestation.py`: collection `ImportError: cannot import name 'KVDurabilityAttestation' from 'intergrax.distributed.contracts.kv_store'` (lines `:15` and `:10`). No node ran.

## Cross-process restart test of the SQLite store (added in PR #1415)

`tests/unit/distributed/test_sqlite_kv_pin_cross_process_restart.py`: subprocess A (`sys.executable -c`) pins a skill execution binding through `KvSkillExecutionPinningStore(SqliteDistributedKVStore(<tmp file>))` and exits; subprocess B opens a new store on the same file and recovers the binding; snapshot digests must match. It does not use `survives_process_restart`, so it can only fail for a restart reason.

- GREEN at branch head: 1 passed (`uv run pytest tests/unit/distributed/test_sqlite_kv_pin_cross_process_restart.py -q`).
- Replay at pre-fix product `fe1405db4` (scratch worktree, test file copied in, `PYTHONPATH` set to it; the subprocesses derive the repo root from the imported `intergrax` and so also ran pre-fix code): **1 passed.**
- Conclusion: SQLite pin restart behaviour was never broken before FC-4. A RED for a restart reason cannot be produced for this store; the restart-reason RED is at the composition, below.

## Restart red-first at the composition

`tests/unit/skills/test_skill_execution_pin_restart_composition.py`: process A composes the pin store through `resolve_skill_execution_pinning_wiring(production_mode=True)` (the function the strict host calls) and, if the composition accepts the backend, pins a skill binding; process B composes the same configuration anew and recovers it. The invariant is that an acknowledged pin survives the restart. A refusal counts only when it carries `DURABLE_SKILL_EXECUTION_PINNING_REQUIRED_MSG`; any other error fails the test.

Replay at pre-fix product `fe1405db4` (temporary detached worktree, test file copied in, `uv run --directory <replay worktree> pytest <file> -q`; the tracebacks show the replay worktree paths): **2 failed, 2 passed.**

| Backend | Pre-fix `fe1405db4` | After |
|---|---|---|
| `in_memory_kv` | RED: pinned in process A; process B raises `SkillResolutionError: no bound skill pack for execution ...` | GREEN: refused at composition |
| `in_memory_document_store` | RED: same failure in process B | GREEN: refused at composition |
| `no_store_configured` | passes: already refused | GREEN: refused |
| `sqlite_kv` (control) | passes: pinned and recovered | GREEN: pinned and recovered |

The in-memory KV is a test double of the `DistributedKVStore` contract; the in-memory document store is the product class `InMemoryDocumentStore`. The full harness host builder was not replayed.

## GREEN after

- At development `4c9470ddc`, the four FC-4 files with the replay command above: 36 passed, 0 failed.
- On a branch from development `0267b582f`, the composition restart file, the SQLite cross-process file and the four FC-4 files in one run: 41 passed, 0 failed.

## Acceptance state

- Strict non-durable-store refusal guard: red-first demonstrated, GREEN at development.
- Restart durability criterion: red-first demonstrated at the pin store composition, within the limit stated in the verdict (fail-closed refusal for non-durable backends; recovery shown with SQLite KV).
- Replay at the Campaign A baseline `258bbf6a` was not performed.
- OPEN-ATT-1 (unnamed Operator authority for the Redis AOF attestation) is a reserved Operator decision and stays open. Matrix closure of A4-002 and FRZ-PRD-07 promotion remain with the independent audit and PT-Q02 / RB-2.

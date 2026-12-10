# ECS-S5-05 evidence (EQO-W2-04, T-IGX-043-D)

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md. Evidence: V-RUN, V-DSP. Routed findings: none. Reuse: nothing REUSED (ECS-S5-01 classification), re-executed.

## Change location

Product change: skill pin durability derived from the backing KV store, KV durability capability, typed Redis attestation (T-IGX-043-D, PT-FC4). Merged via PR #668 (merge 33a91bfdd).

| Commit | Content |
| --- | --- |
| fe1405db4 | red-first tests (part 1) |
| 41c8174cf | KV durability capability, typed Redis attestation (part 2) |
| 69ca445ee | pin store durability from backing store, guard accepts only True (part 3) |
| 7a926a49a | six existing pin nodes migrated to durable doubles (part 4) |
| 6a0eb48e7 | durability and attestation docs (part 5) |
| ac05d493a, 9a553202b | review fixes M-1, L-3 |

Ancestry: `git merge-base --is-ancestor <sha> origin/development` exit 0 for fe1405db4 and 69ca445ee (and the merge 33a91bfdd on the first-parent line). origin/development = 1054041b5a90488042e80fbc4239f78363ae28ab.

## Test run

| Revision | Command | Exit | Counts |
| --- | --- | --- | --- |
| 1054041b5 | `uv run pytest tests/unit/distributed/contracts/test_kv_durability_attestation.py tests/unit/distributed/test_redis_kv_store_durability.py tests/unit/distributed/test_sqlite_kv_store_durability.py tests/unit/skills/test_skill_execution_pinning_durability_guard.py -q` | 0 | 36 passed, 0 failed |

Disposition: routed findings none. Acceptance met (change located, test passes).

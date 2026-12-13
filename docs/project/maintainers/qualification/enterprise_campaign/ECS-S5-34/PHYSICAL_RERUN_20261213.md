# ECS-S5-34: physical rerun on native PostgreSQL 17 at the cancel-fix revision (2026-12-13)

This record sets no qualification status, no finding disposition and no `PASS` for the locked profile. Earlier records are unchanged.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-T1. Method as in `DIST_SCALE_X_NATIVE_POSTGRESQL_PHYSICAL_RUN_RECORD.md`.

## Revision

- Code under test: `5c10fa9d45e03059692e3b016c6049413fae085f` (parent `564af5d48b920a5e3c33070bc5112042571a483f` plus the cancel fix of part A). Clean committed tree for every run below; the manifests carry this `code_sha`.
- The evidence commit that follows adds only files under `evidence_dist_physical_20261213/`.

## Environment

**Native PostgreSQL 17 is outside the locked profile (Docker `postgresql:16.6` + `rabbitmq:3.13-management`). Nothing here is evidence for the locked profile and must not be cited as such.**

| Item | Value |
| --- | --- |
| Server | native PostgreSQL 17.6 on Windows (`x86_64-windows`, MSVC), throwaway cluster, `initdb` with local trust auth, `127.0.0.1:5441` only |
| Client | psycopg from the extra `integrations-postgresql` (`uv run --extra integrations-postgresql`) |
| Configuration | `INTERGRAX_POSTGRESQL_DSN` (no password, environment only) and `DIST_SCALE_X_ACTUAL_ENV_LABEL`; neither appears in argv, logs or manifests (the manifests record the label, not the DSN) |
| Not used | Docker (stopped, not started), RabbitMQ, Celery. Service `postgresql-x64-17` (port 5432) not contacted or changed |
| Cleanup | cluster stopped (`pg_ctl stop`, "server stopped"), data directory deleted |

## Part A, product fix (cancel state per fetch)

`TOOL_LIFE_X_CANCEL_INDEPENDENT_VERDICT.md` F1: one boolean for all bounded fetches on a store let the end or start of one fetch clear the pending cancel of another. Each fetch now owns a token; `cancel_backend` marks the tokens active at that moment. `conn.cancel()` is still always sent; no lock is held while the fetch calls the connection; a cancel with no active fetch affects no later fetch. Also, the `uuid` is created before the token is registered (verdict F3).

Tests (3 new, two threads on one store, in `tests/unit/integrations/providers/relational_store/test_postgresql_bounded_fetch.py`): A ends while B streams, then cancel; cancel with both active, then A ends; B starts after a cancel of A. On the old adapter: 3 failed, 26 passed (each new test red). On the new adapter: 29 passed.

## Runs (each once, no repeat)

| Run | Files | Exit | Result |
| --- | --- | --- | --- |
| tlx2 | `tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py` (whole file) | 0 | 19 passed, 22.16 s. Includes `test_pg_bounded_query_cancel_during_streamed_fetch`, which failed in 2 of 4 runs on 2026-12-12 (`tlx.log`) |
| dsx2 | `p4_physical_crash.py`, `p4_physical_restart.py`, `wl_05_persistence_heavy.py`, `wl_02_hot_tenant_p3.py`, `wl_03_hot_key_contention.py`, `p5_j_evidence_contract.py` (in `tests/qualification/dist_scale_x/`) | 0 | 16 passed, no skip, 723.34 s |
| final | `test_dist_scale_x_review_defects.py`, `test_dist_scale_x_l2_evidence_contract_gates.py` (no database) | 0 | 50 passed, 3 warnings, 42.78 s |

Logs: `evidence_dist_physical_20261213/logs/tlx2.log`, `dsx2.log`. The `final` log is not an evidence file. A single physical pass of the cancel test is not proof that the race is gone: the test failed intermittently before and one pass at the fixed revision does not show a failure rate. The part A unit tests are the deterministic evidence for the fix.

## Manifests

`load_and_validate_manifest_file` returned no violations for 10 of 10 manifests in `evidence_dist_physical_20261213/manifests/`, all `code_sha` `5c10fa9d45e0...`: `p4-g-g-01` to `p4-g-g-06`, `p4-h-restart-30b7a1d30f8e`, `wl05-p4-eb8e83dbffdc` (291 writes and 40 reads measured, 0 errors, 4800 offered), `wl02-p3-7fd2918d8bed` (114 hot + 20 cold submitted, measured hot share 0.8507, p95 2078 ms, hot 2094 ms, cold 1906 ms), `wl03-hot-0dde1c8da034` (464 submitted, 1 logical effect, 1 unique task id). WL-2 and WL-3 manifests carry the actual-environment label "native PostgreSQL 17.6 ... no Docker, no RabbitMQ". Digests: `SHA256SUMS.txt`. Checked before commit for passwords, DSN text, user names, home and worktree paths: none found.

## Findings

- No red result. No product defect found outside the adapter. No harness defect in `tests/qualification/dist_scale_x/` seen in these runs.
- WL-2 hot share 0.8507 lies in the window [0.81, 0.89]; this is one sample.
- `p5_resource_exhaustion.py` was not in the requested set and was not run (needs RabbitMQ).
- All DIST-SCALE-X manifests are out of profile (the WL-5 and P4 ones are `ENVELOPE_ONLY`, `NOT_LOCKED`); they do not change the NOT ACCEPTED review of `INDEPENDENT_REVIEW_DIST_SCALE_X.md` and propose no status.

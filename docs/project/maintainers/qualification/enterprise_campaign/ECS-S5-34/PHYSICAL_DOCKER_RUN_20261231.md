# ECS-S5-34: physical run on local Docker, part 1 (2026-12-31)

This record sets no qualification status, no finding disposition and no `PASS`. Earlier records are unchanged. **Several runs are RED.** An independent review decides what the runs show.

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-34. Item ECS-S5-34-DK. Consent: OPD-140.

Part 1 is everything except the one-hour WL-7 soak. WL-7 was not started.

## Revision

- Code under test: `b2ffb31304dc52e1a0987ad9299b162627e094f4`. Clean committed tree for every run; every manifest carries this `code_sha`.
- The evidence commit that follows adds only this record and `evidence_dist_docker_20261231/`.
- No product code, test or harness file was changed. No harness repair.

## Environment

| Item | Value |
| --- | --- |
| Host | local Windows 11, Docker server 29.10.1 |
| PostgreSQL | image `postgres:16.6`, `sha256:557fea37a744d5f4c8faab304b0a90858b53ab119735a88c131fd19dab802f36`, server 16.6 (Debian 16.6-1.pgdg120+1), published on 5434 |
| RabbitMQ | image `rabbitmq:3.13-management`, `sha256:e582c0bc7766f3342496d8485efb5a1df782b5ce3886ad017e2eaae442311f69`, server 3.13.7, ports 5672 and 15672 |
| Images | both already on disk; `--pull never --no-build`; no other image, service or host |
| Containers and data | compose project `ecs-s5-34-dk`; the two leftover containers and two volumes of 2026-12-14 removed and recreated empty before the first run. Both containers are left running for part 2 |
| Client | Python 3.12.11, psycopg 3.3.4, pika 1.4.1, celery 5.6.3 |
| Configuration | `INTERGRAX_POSTGRESQL_DSN` and `DIST_SCALE_X_ACTUAL_ENV_LABEL` through the environment only |
| Guard | before each run no `run_qual_wave` process was found |

The servers are the images of the locked profile. The harness prints every value of `DIST_SCALE_X_ACTUAL_ENV_LABEL` after the words "out of locked profile", so the P2, P3, P5 and P6 manifests carry that wording although the label names the locked images. Whether these runs count for the locked profile is for the review.

## Runs (each once, one after another, no rerun)

Each run: `python scripts/hooks/igx_bounded.py run ... -- <venv python> -m pytest <files> -v`. A small reporting plugin (loaded through `PYTEST_ADDOPTS`, kept outside the tree) appended each test outcome, nested processes included, to `logs/outcomes.log`; passed setup and teardown phases are not listed. Paths and user name are redacted in the logs.

| Run | Files (`T/` = `tests/qualification/dist_scale_x/`) | Exit | Result (tests inside batches) |
| --- | --- | --- | --- |
| dk-p2 | `T/test_dist_scale_x_p2_qualification_batch.py` (drives L1, L2, E01 and `test_dist_scale_x_p2_l3_l4_qualification.py`) | 0 | 38 passed, 0 skipped, 1105.7 s |
| dk-p3 | `T/test_dist_scale_x_p3_qualification_batch.py` (drives `wl_02`, `wl_03`, `wl_04`, `wl_06_retry_storm`, `wl_06_rabbit_broker_storm`) | 1 | **RED**: 9 passed, 1 failed (`wl_03`), 1366.1 s |
| dk-p4 | `T/test_dist_scale_x_p4_qualification_batch.py` (drives faults, crash, restart, `wl_05`) | 0 | 10 passed, 409.3 s |
| dk-p5 | `T/test_dist_scale_x_p5_qualification_batch.py` | 1 | **RED**: `p5_network_unavailable.py` 1 passed (PostgreSQL pause), 1 failed (RabbitMQ outage); the batch stops at the first failed target, 134.8 s |
| dk-p5b | `T/p5_j_evidence_contract.py`, `T/p5_resource_exhaustion.py` (the targets dk-p5 did not reach) | 0 | 2 passed, **5 skipped (NOT RUN, not a pass)**, 16.9 s |
| dk-p6-chaos | `T/p6_chaos_matrix.py` | 1 | **RED**: 3 passed (N-01, N-02, N-05), 1 failed (N-03 `rabbit_stop`), 141.7 s |
| dk-pg-tools | `tests/unit/tools/providers/test_tool_life_x_l3_physical_postgresql_qualification.py` | 0 | 19 passed, 17.3 s |
| dk-pg-runtime | `tests/unit/runtime/long_running/`: `test_postgresql_task_checkpoint_store.py`, `test_postgresql_task_checkpoint_store_contract.py`, `test_ec_e2_scheduler_residuals.py`, `test_rw_recovery_started_marker.py`; `tests/unit/runtime/execution/suspended_operation/test_uca6c_r6_r5_9_r4_final_distributed_recovery_e2e.py` | 1 | **RED**: 36 passed, 1 failed (`test_postgresql_started_marker_contract`) |
| dk-pg-integrations | `tests/unit/integrations/providers/document_store/test_postgresql_partition_atomic_concurrency.py` | 0 | 5 passed |

The store files are grouped by test area so that no run needed Operator mode. No run was refused and none timed out. The R-J-REUSE-STALE files (`wl_03`, `wl_06_rabbit_broker_storm`, `wl_04`, `wl_06_retry_storm`) ran inside dk-p3 and were not run a second time.

## Manifests

`load_and_validate_manifest_file` returned no violations for 27 of 27 manifests in `evidence_dist_docker_20261231/manifests/`, all `code_sha` `b2ffb31304...`. They were written only by tests that passed; there is none for `wl_03` or for the RabbitMQ outage. The P4 ones are `ENVELOPE_ONLY`, `NOT_LOCKED` and name no environment label. Digests (of the committed bytes): `SHA256SUMS.txt`. Checked before commit for DSN text, credentials in URLs, the user name, home and worktree paths: none found (the one line with `password=` is harness source that names a constant).

## Findings

1. **P3 `wl_03` RED, product defect (confirmed by the orchestrator; repair is handled elsewhere).** `psycopg.OperationalError ... port 5434 failed: Address already in use (0x00002740/10048)` at about 20:16 local, raised from `_open_raw_connection` under `DocumentStoreTaskQueue.list_tasks`; a worker process also ended with a traceback in `claim_pending`. The PostgreSQL document store opens one connection per operation. Measured by the orchestrator at about 20:40 local, during dk-p4: `pg_stat_database.sessions = 131164` for database `intergrax` about 49 minutes after container start, and 9282 sockets for port 5434 in `TIME_WAIT` (dynamic range from 49152, 16384 ports). **These counts were not taken at the instant of the WL-3 failure.**
2. **RabbitMQ outage RED (dk-p5, and again dk-p6-chaos N-03, which delegates to the same test), product.** "publish must recover after the outage": 93 attempts, 92 errors, `recovered=False`, although the broker accepted a new connection again. By code reading, `intergrax/queueing/providers/rabbitmq/rabbitmq_message_producer.py` opens one `BlockingConnection` in `__init__` and never reconnects, so a broker restart leaves the producer unusable.
3. **`test_postgresql_started_marker_contract` RED, test isolation, with a product behaviour behind it.** The test sets `tenant_schema` to a new name, but the schema is never created and `PostgreSQLTaskCheckpointStore` does not create it, so its tables are in `public` and shared by the tests of the run. `claim_due` returned an earlier test's due row (same `run_at_utc`, lower `schedule_id`); the marker was written to that row and the test then read its own. The table is in `logs/pg-runtime-shared-table.txt`. Not repaired and not rerun (outside `dist_scale_x`). That a configured but missing `tenant_schema` falls back to `public` without an error is left for the review.
4. **J reuse contract: 5 skips, stale citations (R-J-REUSE-STALE).** `p5_j_evidence_contract.py` reports that `wl_03`, `wl_04`, `wl_06_retry_storm` and `wl_06_rabbit_broker_storm` changed since the cited revisions (`8656fb7d8`, `e6020efc3`). Not a pass.

## Physical coverage that does not exist

- PostgreSQL document store list, query and paging: no dedicated physical contract test; only indirect use by the queue workloads and the partition atomic tests. No SQL change to that adapter or client was found in the campaign history since 2026-12-01.
- Scheduled resumes: tenant-bound due listing and claim, and `cancel`, are checked only with SQL-recording fakes; no physical test of them or of the paged listing was found. The physical tests cover unbound `claim_due` and `list_due`.
- Delayed index of the document-store task queue: only the in-memory unit test (`tests/unit/queueing/test_document_store_queue_delayed_index.py`).
- Idempotency store: the product has no PostgreSQL `IdempotencyStore` class (found: in-memory, SQLite, Redis). Queue idempotency over the document store is exercised by the dk-p2 negative test (passed) and `wl_03` (red).

## Not run

- WL-7 (`wl_07_soak_mixed_load.py`) and `test_dist_scale_x_p6_qualification_batch.py`, which drives it. Part 2.
- The 4 h soak (not allowed; stays not proven).
- No rerun of any red or skipped test.

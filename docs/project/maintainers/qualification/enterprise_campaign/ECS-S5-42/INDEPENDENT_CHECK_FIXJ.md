# ECS-S5-42: independent check of the FIXJ repair

This check was made by an AI agent that did not write the repair. It repairs nothing.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.
Checked: `ac7c0bd23b..a175ad647b`, product commit `fa1087beec4d9fc53c3cf33bf36ee1c9720795cf`.

## Verdict per point

| Point | Verdict |
|---|---|
| 1. G1, ingest job of a covered foreign tenant | CONFIRMED: no ingest work runs; host bookkeeping is written (J4) |
| 2. G1, startup refusal for the watcher tenant | CONFIRMED for the HTTP host; other processes do not run it (J5) |
| 3. G1, Kafka text in `.env.example` and README | CONFIRMED |
| 4. I1, enqueue comment and sweep stripping | CONFIRMED; duplicates after stripping are not removed (J7) |
| 5. H4, I2, the new tests | CONFIRMED: m12, m14 and f6 are each caught |
| 6. Register rows FIXGH-* | NOT CONFIRMED for FIXGH-G1 (J1); the other rows agree with the check record |
| 7. Background task proof routes | The recorded observation is wrong (J2) |

## Findings

### J1 (MEDIUM): FIXGH-G1 is FIXED although part of the finding is unchanged

`CURATED_ROWS.json` row `FIXGH-G1` is `FIXED`. Finding G1 of `INDEPENDENT_CHECK_FIXG_FIXH.md` also said that a host can
consume and fail a job that belongs to another host. The repair changes no code for this: the row note and the record
section say "documented, not repaired in code". The gate answers the question G1 left open (point 1), and the watcher
refusal is real, but two hosts on the default topic and group still lose each other's jobs. No Operator decision that
accepts this is cited. That part should stay open (`OPEN_EC`, or a row of its own) until the Operator accepts it or a
repair is made. By reading; no Kafka was run.

### J2 (LOW): the observation about the proof routes is wrong

The FIXJ section of `CROSS_CUTTING_REGISTER_RECORD.md` says the background task proof routes enqueue under
`lkw-background-proof`, so the proof job fails on a tenant-bound host of another tenant.
`serving/background_task_proof_routes.py` passes that name only as `laboratory_default`, and
`serving/tenant_authority.py:38` uses it only when there is neither a verified principal tenant nor a host tenant.

Reproduced on the booted strict host, host tenant `lkw-boot-tenant`, principal from
`LOCAL_WORKSPACE_LOCAL_PRINCIPAL_ID`, with and without an API key: the route enqueued for `lkw-boot-tenant` both
times (the enqueue function was replaced to capture the tenant). The default LKW environment is built from
`product_defaults` (`host/environment_profile.py:148`), so its tenant authority is bound.

Severity of the route behaviour itself: none found for a default LKW composition. The routes are diagnostic, but they
are part of the product application: mounted when the API environment is DEV or STAGE (DEV when unset), not in PROD,
and they require a principal. The defect is in the record only.

### J3 (LOW, older than the delta, by reading): the watcher proof stack and the host tenant

`docker/file-watcher-e2e.compose.yml` gives the watcher tenant `lkw-file-watcher-e2e`; the watcher enqueues directly on
the bus. No host tenant is set by that overlay, the other compose files or the proof scripts, and `.env.example` sets
`LOCAL_WORKSPACE_HOST_TENANT_ID=default`. With that value the worker would refuse the watcher's jobs. The host service
of the overlay does not enable the watcher, so the new refusal does not report it. Not run. Not caused by this repair.

### J4 (INFO, reproduced): what is written before the gate

The wiring of the new test with spies on the KV and idempotency stores showed, under the foreign tenant: execution
identity, attempt lifecycle, task status, task index, result, an idempotency claim and its completion, and one accepted
causal evidence record. The agent delegate is not called, and by reading the ingest report is written only on success.
The enricher adds task metadata before the gate. So "runs nothing" is true for ingest work, not for record keeping. By
reading: two hosts that share a topic but not a group, and share Redis, would let the foreign host overwrite the
owner's task status with `FAILED`.

The retention sweep is a second handler on the same topic and does not pass the host execution gate (by reading). The
covered tenants are swept on purpose; on a shared topic another host could also consume a tick.

### J5 (INFO): where the watcher refusal does not apply

- `_require_recovery_tenants_of_host` runs only when the HTTP application mounts the managed workspace routes. The
  background worker process and the watcher sidecar do not call it; their jobs of a foreign tenant are refused by the
  gate (by reading for the sidecar).
- The error code still reads `local_workspace_host_recovery_tenant_mismatch` for the watcher setting.
- No valid configuration was found that is now refused. Probe of the function with host `t1`: accepted for watcher
  off with a foreign value, blank, spaces only, `" t1 "` and `t1`; refused for `t2` and `T1`. A host without a bound
  tenant skips the check (`workspace_routes.py:557`).

### J6 (INFO, by reading): I1 residue

The row does not mention that `compensation_enqueue.py` still passes the tenant id as given; I1 named it. A padded id
would be refused at enqueue. No caller was found that produces one.

### J7 (INFO, by reading): duplicates after stripping

`schedule_artifact_retention_sweep` turns `" a"` and `"a"` into two entries, so each tick enqueues two sweeps for `a`
with different keys. A second sweep of expired artifacts is redundant work, not a wrong result. The LKW worker does not
use this function, and its own tenant list is stripped and then deduplicated (`artifact_retention.py`).

## Point 3, evidence

`KafkaIntegrationConfig.from_env` reads the variable names used in the text. Only the task topic is subscribed
(`confluent_kafka_message_consumer.py:87`), with the configured group; `lifecycle.py` only publishes to the events,
status and results topics. The default topic and group are fixed, so hosts share them unless configured apart.

## Runs

All through `scripts/hooks/igx_bounded.py`, `.venv` Python, Windows.

| Run | Files | Result |
|---|---|---|
| targeted, `-m "not network"` | `test_lkw_background_foreign_tenant.py`, `test_lkw_sync_worker_host_binding.py`, `test_lkw_host_tenant_gate.py`, `test_lkw_ingest_report_retention.py`, `test_document_store_queue_on_dynamodb.py`, `test_retention_sweep_trigger_and_evidence.py`, `test_ecs_s5_42_register.py` | 69 passed |
| probe, proof route tenant (not committed) | strict host boot, with and without API key | enqueue tenant `lkw-boot-tenant` in both |
| probe, effects (not committed) | copy of the new test with spies | 1 passed; writes as in J4 |

The new ingest test goes through the real worker factory, `create_kafka_worker`, the handler and the host execution
gate; it replaces the broker consumer and producer, the queue dependencies and observes the agent delegate.

## Mutations

Each was applied alone and the file restored.

| Mutation | Test file | Result |
|---|---|---|
| g1: host tenant gate off (`host_tenant_gate.py`) | `test_lkw_background_foreign_tenant.py` | caught, 1 failed |
| w1: refusal ignores the watcher tenant | `test_lkw_sync_worker_host_binding.py` | caught, 1 failed, 7 passed |
| w2: refusal ignores the watcher switch | `test_lkw_sync_worker_host_binding.py` | caught, 1 failed, 7 passed |
| s1: sweep schedule does not strip | `test_retention_sweep_trigger_and_evidence.py` | caught, 2 failed, 5 passed |
| m12: full-range read stops after one batch | `test_document_store_queue_on_dynamodb.py` | caught, 1 failed, 27 passed |
| m14: cursor codec not derived from region and table | `test_document_store_queue_on_dynamodb.py` | caught, 1 failed, 27 passed |
| f6: `all` to `any` in the conditional detection | `test_document_store_queue_on_dynamodb.py` | caught, 1 failed, 27 passed |

After the run `git status --short` showed only this record as new.

## Not checked

- No Kafka, Redis, DynamoDB, Docker or Ollama was used.
- The model runtime proof composition and Celery deployments of the sweep schedule were not run.
- The register was not regenerated; its test passed.
- No `test-claim` or `test-record` was made.

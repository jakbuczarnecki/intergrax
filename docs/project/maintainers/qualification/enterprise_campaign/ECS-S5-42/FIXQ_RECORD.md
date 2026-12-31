# ECS-S5-42-FIXQ record

Item: repair of the low findings of `INDEPENDENT_CHECK_FIXO.md`.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`.

## Findings

| Finding | Result |
|---|---|
| V1 | Repaired. A worker with a tenant coverage refuses a record of an uncovered tenant before the status read: no status, result or lifecycle event under that tenant; the refusal is logged, kept as `refused-record:<position>:<task digest>` under the host tenant, then committed. A failed write of that entry leaves the record uncommitted. The Local Workspace default worker passes its retention tenants as the coverage. A covered tenant that is not the host tenant keeps `FAILED` `host_tenant_mismatch`. |
| V2 | Repaired: `topic_replication_factor` (`INTERGRAX_KAFKA_TOPIC_REPLICATION_FACTOR`). Default is the broker's own (`-1`, Kafka 2.4 or newer). The client is not installed here, so `-1` was not verified against a live client or broker. |
| V3 | Repaired: broker healthcheck, `service_healthy` for the topic setup, `set -e` in the loop. Docker was not started. |
| V4 / F6 | Repaired: `parse_envelope` refuses a tenant with surrounding blanks. `FIXO_RECORD.md` F2 and F6 are corrected. |
| V6 | Not changed, see below. |
| V8 | Repaired: the proof script names the derived task topic; the constructor docstring; a host environment failure of the watcher is `host_environment_initialization_failed`; an existing topic with another partition count is logged as a warning (and left as it is). |
| V9 | Repaired in the Local Workspace worker: the registered sweep refuses a tenant that retention does not cover. `intergrax/runtime/execution` is unchanged. |

## V6: a caller enqueues the same run id again

The file watcher keeps its pending changes when an enqueue raises (`file_watcher/runtime.py`, `enqueue_failed`)
and enqueues the same batch in the next cycle. The job carries no run id, so the run id is the deterministic
`background_ingest_idempotency_key`. A publish that raised but was delivered may already be settled; refusing
the second enqueue would then fail on every cycle. Nothing was changed.

## Stays open

- A record of a covered tenant that is not the host tenant still writes a `FAILED` row under that tenant.
- The coverage is bound to the default worker constructor. An injected constructor (qualification and tests) gets none.
- `KafkaWorker` without a coverage behaves as before. The RabbitMQ worker has no coverage (other work item).
- Refusal entries have no retention of their own.
- Another composition that registers the retention sweep is unchanged; only the Local Workspace wraps it.

## Checks

Red before the repair: a record of an uncovered tenant changed that tenant's pending row (two task names), the
sweep handler ran for an uncovered tenant, and a padded envelope tenant parsed. The new queueing test file
could not be imported.

Green (bounded runs, some files in more than one):
- Kafka gate, Local Workspace foreign tenant, isolation, topic setup, watcher, constructor seam: 71 passed.
- Dependent unit, qualification and compose files: 120 passed, 4 compose tests failed for a missing `.env`;
  the compose file rerun with `.env` copied from `.env.example` (removed afterwards): 38 passed.
- Dependent host files: 30 passed.
- Queueing, Kafka task queue, topic setup after the final format: 127 passed.

`config.py` of the Kafka integration was reformatted as a whole by the pre-commit format rule.
Not run: live Kafka, a Docker daemon, the proof scripts, broad runs.

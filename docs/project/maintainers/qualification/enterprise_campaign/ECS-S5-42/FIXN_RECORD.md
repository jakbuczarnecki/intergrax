# ECS-S5-42-FIXN record

Base: `b2ffb31304`. Follows the observation in `FIXM_RECORD.md`, section FIXJ-J1.
No live Kafka, Redis or containers were used.

## Trace: the HTTP host does use the bus

Paths are under `applications/local_workspace_application/` unless they start with `intergrax/`. Line numbers are of the
base.

- `host/environment_profile.py:126,134` puts the catalog Kafka binding on the profile when the message bus is enabled.
- `intergrax/applications/_shared/environment_wiring.py:446` builds the tool context from that profile
  (`ToolWiringContext.from_integration_profile`); its `message_bus` is resolved from the catalog without a key-value
  store, which `create_kafka_message_bus` turns into a disabled integration
  (`intergrax/integrations/providers/message_bus/kafka/bundle.py`, `create_kafka_message_bus`).
- `host/factory.py`, `mount_local_workspace_background_task_proof_routes(...)`, gives that context to
  `serving/background_task_proof_routes.py`, which calls `enqueue_background_ingest_job`, `message_bus_get_status` and
  `message_bus_get_result` on it (routes mounted in DEV and STAGE).
- `intergrax/applications/_shared/integration_tool_profile.py:182` adds the `message_bus.*` tools for a configured bus;
  their handlers hold the same context object.
- Managed workspace sync and knowledge intake do not use it: `serving/workspace_routes.py:761` builds the sync runtime
  without an injected bus, so they stay on the document-store queue.

## Cause

The host never composed the bus the way the worker, sweep and file watcher do. `POST .../proof/background-task/enqueue`
returned 502 `IntegrationConfigurationError`.

## Change

- `host/factory.py`: with the message bus enabled, the host sets
  `create_local_workspace_kafka_message_bus(tenant_id=host_tenant_id)` on the built tool context (Redis KV state, the
  tenant task topic of `lkw_kafka_task_names`). No new wiring path; with the bus disabled nothing changes.
- `host/message_bus_wiring.py`: the docstring no longer says that `profile.resolve` composes a live bus.

## Tests

`tests/host/test_lkw_http_host_message_bus.py` boots the strict process host with the bus enabled (in-process Kafka
producer and KV store) and posts to the enqueue route. Before the change it failed on behaviour (502, expected 200);
after it, the only job record is on the topic of the host tenant.

Targeted run, one process, 42 passed:
`test_lkw_http_host_message_bus.py`, `test_message_bus_wiring.py`, `test_message_bus_tool_wiring.py`,
`test_local_workspace_tool_wiring.py`, `test_lkw_kafka_tenant_isolation.py`, `test_strict_host_boot.py`,
`test_strict_tenant_routes.py`, `background_ingest/test_producer_principal.py`,
`tests/unit/applications/test_integration_message_bus_selection_wiring.py`.
The other tests that enable the bus compose the worker or a proof script, not `host/factory.py`; they were not run.

## Limits

- With the bus enabled, a host that cannot construct the Kafka producer or the Redis store now fails at start, as the
  worker and the file watcher already do; before, it started with a bus that refused every call.
- A proof job published for a tenant other than the host tenant goes to the host tenant's topic; the worker then serves
  it or hands it to the owner's topic as described in FIXM. No such case was run.
- The status and result routes were not exercised beyond the status read the enqueue route performs itself.

## Not run

Live Kafka and Redis, the proof scripts, compose checks, whole tiers, full CI.

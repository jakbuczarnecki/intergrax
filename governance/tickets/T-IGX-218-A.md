# T-IGX-218-A | shipped Legal worker composes the artifact retention sweep (EX-D8-01)

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 78e10d66a

## Scope

Gap `EX-D8-01` (retention part): no shipped composition passed an artifact store, an audit recorder or `artifact_sweep_tenant_ids` to `wire_optional_queue_execution`.

Change:

- The Legal host passes the durable queue inputs (document store, idempotency ledger, topology) and the retention inputs (SQLite artifact store, audit recorder, tenant ids) to the queue wiring.
- Tenant ids and the store path come only from `LEGAL_ARTIFACT_RETENTION_TENANT_IDS` and `LEGAL_ARTIFACT_STORE_SQLITE_PATH`. A STRICT queue worker without them, retention settings without a STRICT queue worker, and a `SHARED_MULTI_HOST` environment are refused.
- The audit recorder writes to the platform document store.
- `create_legal_worker_celery_app` exposes the Celery app whose beat schedule carries the sweep.

## Test contract

- `applications/legal_application/tests/host/test_legal_retention_composition.py`: real factory, retention inputs, queue wiring, worker registry and sweep; the sweep deletes an expired artifact and writes an `AUDIT_EVIDENCE` report. Celery is a double, and the host runtime (not the queue worker) is composed in a relaxed posture with a test host tenant; interaction and MCP surfaces are off.

## Write set

- `applications/legal_application/.env.example`
- `applications/legal_application/host/README.md`
- `applications/legal_application/host/factory.py`
- `applications/legal_application/host/main.py`
- `applications/legal_application/host/retention_wiring.py`
- `applications/legal_application/host/settings.py`
- `applications/legal_application/tests/host/test_legal_retention_composition.py`
- `governance/tickets/T-IGX-218-A.md`
- `intergrax/runtime/agent_governance/document_store_audit_sink.py`

## Out of scope

- The STRICT Legal host runtime does not start from the repository configuration alone (beta in-memory vector store, no OTLP endpoint, no notification channel, no host tenant, no qualified memory provider); this predates the ticket.
- No Legal execution path writes ordinary artifacts into the worker artifact store yet.
- Running Celery worker and beat in a deployment; other hosts; changing the `EX-D8-01` register row.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ e23f422d4484c6684645e443244d23e2c56348dc
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

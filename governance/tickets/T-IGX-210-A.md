# T-IGX-210-A | supply chain: retention sweep trigger, audit evidence producer, host helper provenance (T-IGX-051-B delta)

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 47c421926

## Scope

Remainder of `T-IGX-051-B` left out of scope by `T-IGX-194-A`.

Measured at the base:

- The retention sweep was registered on the worker but nothing triggered it.
- `produce_audit_evidence_artifact` had no product caller.
- `build_application_tool_wiring` and `build_application_skill_wiring` without a `catalog_bootstrap`, and registry validation in `registry_ops_wiring`, imported entry points without provenance.

Change:

- `wire_optional_queue_execution` takes `artifact_sweep_tenant_ids` and adds the sweep to the Celery beat schedule of the out-of-process durable worker; a request it cannot honour is refused. No existing caller passes it.
- A sweep that deletes artifacts writes an `AUDIT_EVIDENCE` report artifact.
- Host helpers discover entry points only with a `plugin_provenance` policy; without one discovery is skipped with a warning and the host still starts. Registry validation does not discover.

## Test contract

- `tests/unit/runtime/security/test_supply_host_helper_entry_point_provenance.py` (red at the base, then green).
- `tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py`.
- Affected suites compared with the unmodified base: the 16 failures there are identical.

## Write set

- `governance/tickets/T-IGX-210-A.md`
- `intergrax/applications/_shared/queue_worker_wiring.py`
- `intergrax/applications/_shared/registry_ops_wiring.py`
- `intergrax/applications/_shared/skill_wiring.py`
- `intergrax/applications/_shared/tool_wiring.py`
- `intergrax/core/plugin_env.py`
- `intergrax/runtime/nexus/artifacts/retention.py`
- `intergrax/runtime/task/worker_bootstrap.py`
- `tests/unit/runtime/security/test_supply_host_helper_entry_point_provenance.py`
- `tests/unit/runtime/task/test_retention_sweep_trigger_and_evidence.py`

## Out of scope

- This ticket closes nothing in `T-IGX-051-B` and claims no FRZ PASS.
- Running a Celery beat process in a deployment; choosing the swept tenants for shipped applications.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ 229c7f24041d64cb5d6293555254985e599729cb
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

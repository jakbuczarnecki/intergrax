# T-IGX-194-A | supply chain: catalog entry-point provenance and worker retention composition (T-IGX-051-B delta)

Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
Mandate: governance/mandates/M-002.yaml
Base: origin/development 26dcea239

## Scope

Remaining product delta of `T-IGX-051-B` (FRZ-SEC-06, EX-D6-03 host chain, EX-D8-01 composition; Q-SUP-09 default "compose", approved with plan amendment A1; gap G-11).

Measured at the base:

- A STRICT host imported unattested `intergrax.integrations` entry points: `wire_application_environment` bootstrapped the integration catalog first, without the provenance policy.
- `intergrax.context` entry points had no provenance admission at all.
- No shipped root called `require_retention_composition`.

Change:

- The integration and context catalog bootstraps take the same `PluginProvenanceAdmission` as the tool and skill catalogs; rejected entry points are not imported; a STRICT host without a policy fails closed.
- Later context catalog checks on a STRICT host do not discover entry points.
- The Nexus worker root applies the retention gate: `production_mode=True` needs an artifact store, a governance audit recorder and the sweep registration. `wire_optional_queue_execution` passes `artifact_store` and `artifact_audit` to the out-of-process worker.

## Test contract

- `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py` (red at the base, then green).
- `tests/unit/runtime/task/test_worker_retention_composition.py` (the two refusal nodes red at the base).
- Affected suites compared with the unmodified base.

## Write set

- `governance/tickets/T-IGX-194-A.md`
- `intergrax/applications/_shared/context_wiring.py`
- `intergrax/applications/_shared/environment_wiring.py`
- `intergrax/applications/_shared/integration_wiring.py`
- `intergrax/applications/_shared/queue_worker_wiring.py`
- `intergrax/context/bootstrap.py`
- `intergrax/runtime/execution/agent_runtime_context.py`
- `intergrax/runtime/nexus/artifacts/retention.py`
- `intergrax/runtime/task/worker_bootstrap.py`
- `tests/unit/applications/test_rw_plg05_strict_composition_installed_digest.py`
- `tests/unit/runtime/security/test_rw_supply_defense_plugin_provenance_required.py`
- `tests/unit/runtime/security/test_supply_catalog_entry_point_provenance.py`
- `tests/unit/runtime/task/test_worker_retention_composition.py`

## Out of scope

- This ticket closes nothing in `T-IGX-051-B` and claims no FRZ PASS.
- Q-AB-02, Q-AB-04, Q-AB-06, Q-AB-07 (Operator).
- A periodic trigger for the retention sweep and a product caller of `produce_audit_evidence_artifact`.
- Host `tool_wiring` and `skill_wiring` helpers that bootstrap catalogs without a host environment.
- `intergrax/runtime/events/`, eval code, history admission code.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ a2bd999c4ba6a203defdd1c68d836120de96d6e6
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97

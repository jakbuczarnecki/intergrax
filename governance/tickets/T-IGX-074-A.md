# T-IGX-074-A — EC-V3-W02 guarded OTLP and sandbox composition (A4-032a, A4-032b)

## Scope

Enterprise Campaign V3 wave **EC-V3-W02** (OD-EC-W02-01, OD-EC-W02-02): close EQOA-A4-032a (silent OTLP event-delivery degradation) and A4-032b / WP2-OBS-02 (implicit sandbox root under guarded composition). Decisions **DP-24**, **Q4=A**, **Q5=A**.

Primary write set:

- `intergrax/applications/_shared/runtime_event_delivery_wiring.py`
- `intergrax/applications/_shared/sandbox_wiring.py`
- `tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py`
- `tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py`

Conditional fixture-only compatibility: `strict_product_manifest_ci_gates.py`, `package_wiring.py`, `check_sandbox_policy_wiring.py`, `task_control_product_host_test_support.py`, `test_reference_capability_bundle.py`, `test_local_workspace_environment_profile.py` as required for explicit test-owned configuration.

## Approved

Approved: operator @ 2026-11-24T12:00:00+01:00

Authorization: OD-EC-W02-01, OD-EC-W02-02 (EC-V3-W02 corrective package).

## Test contract

```text
uv run pytest tests/unit/applications/test_ec_v3_w02_otlp_fail_closed.py tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q
uv run pytest tests/unit/applications/test_reference_capability_bundle.py applications/local_workspace_application/tests/host/test_local_workspace_environment_profile.py tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/scripts/test_check_application_production_gates.py -q
uv run pytest tests/unit/runtime/observability/test_otlp_exporter.py tests/unit/runtime/observability/test_otlp_http_transport.py tests/unit/runtime/observability/exporters/test_otlp_transport_adapter.py tests/unit/runtime/integrations/test_otlp_observability_integration.py -q
uv run pytest tests/unit/runtime/sandbox/test_sandbox_session.py tests/unit/runtime/security/test_p0_safety_7_sandbox_isolation_fail_closed.py tests/unit/tools/providers/sandbox/test_sandbox_exec.py -q
uv run python scripts/maintenance/check_sandbox_policy_wiring.py
uv run python scripts/gates/check_application_production_gates.py
```

## Out of scope

T-IGX-043-B historical scope; EC-V3-W01 / PR #804; FRZ-SEC-06 qualification; IIAC; ARCH-FREEZE train merge; production default changes; CI/workflow/hook/pyproject changes.

## Lifecycle state

in_progress

## Checkpoint (ENT-PRD-01-RECOVERY)

Corrective: register missing shipped tool bundles in package-gate qualification before `product_requires_sandbox` resolves `enabled_bundles` (`UnknownToolBundleError: catalog` removed on scoped path).

Evidence @ recovery worktree `recovery/ent-prd-01-recovery`:

- `uv run pytest tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q` → exit 0 (9 passed)
- `uv run python scripts/maintenance/check_sandbox_policy_wiring.py` → exit 0
- `uv run python scripts/gates/check_application_production_gates.py` → exit 1 (residual: strict product wire/health violations for `inmemory` vector_store catalog status beta — outside this ticket write set; no UnknownToolBundleError)


## Checkpoint (ENT-PRD-01-COMPLETION)

Corrective: package-gate qualification integration profile binds STABLE qdrant with tenant-scoped options (replaces BETA inmemory under strict admission).

Evidence @ recovery worktree `recovery/ent-prd-01-recovery` (after vector-store fix):

- `uv run pytest tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q` → exit 0 (10 passed)
- `uv run python scripts/maintenance/check_sandbox_policy_wiring.py` → exit 0
- `uv run python scripts/gates/check_application_production_gates.py` (with dev-unit-cert + qdrant-client available) → exit 1 residual: strict memory provider qualification evidence and/or embedding env (outside T-074-A write set); BETA inmemory wire refusal cleared

## Checkpoint (ENT-PRD-01-SCOPE-CLOSE)

Corrective: `package_gate_integration_profile(env)` uses `wiring_fails_closed(env)` — STABLE Qdrant + `PACKAGE_GATE_TENANT_ID` for guarded posture; `INMEMORY` vector store preserved for unguarded LAB (`LAB` + `BALANCED`). Catalog bundle identity assertions strengthened (`is` on existing entries).

Evidence @ recovery worktree `recovery/ent-prd-01-recovery` (ENT-PRD-01-SCOPE-CLOSE):

- `uv run pytest tests/unit/applications/test_ec_v3_w02_sandbox_fail_closed.py -q` → exit 0 (14 passed)
- `uv run python scripts/maintenance/check_sandbox_policy_wiring.py` → exit 0
- Prior ENT-PRD-01 production gate outcome retained (residual outside T-074-A write set)

## Checkpoint (ENT-PRD-01-FINALIZE)

Corrective: `register_all_catalog_bundles` package-gate qualification registers only missing shipped bundle IDs via `register_default_tools(bundle_ids=missing)`; partial catalog entries remain unchanged. STABLE Qdrant binding stays on package-gate metadata projection only; source lab/product integration profile unchanged.

Regression: `test_package_gate_register_all_catalog_registers_only_missing_bundles`, `test_package_gate_metadata_stable_vector_store_preserves_source_integration` in sandbox fail-closed suite.

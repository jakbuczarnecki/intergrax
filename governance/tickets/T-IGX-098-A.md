# T-IGX-098-A — EC04-DELTA-02 Package 0 architecture and governance recovery

## Scope

EC04-DELTA-02 Package 0 (R01, R19): remove rejected GCA production delta from commit `23393b4ab` via path-scoped inverse diff on five files; restore `build_registry_projection()` as sole projection materialization; register corrective owner ticket bindings per OD; preserve OTLP/P2C/R6 and historical evidence.

## Plan digest

Plan digest: n/a (EC04-DELTA-02 operator batch Package 0)

## Approved

Approved: operator @ 2026-11-29T07:39:00+01:00 — EC04-DELTA-01 consolidated OD registrations (OPERATOR_DECISION_REGISTRATION.md).

## Write set

```text
agents/external_contractor_adapter/external_contractor_adapter_agent.py
agents/external_contractor_adapter/strict_host_dependency_injection.py
applications/governed_contractor_application/host/factory.py
applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py
applications/governed_contractor_application/host/strict_sanctioned_external_work_registry_projection.py
governance/tickets/T-IGX-097-B.md
governance/tickets/T-IGX-098-A.md
governance/tickets/T-IGX-098-B.md
governance/tickets/T-IGX-098-C.md
governance/tickets/T-IGX-098-D.md
governance/tickets/T-IGX-098-E.md
docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_04_delta_02/**
```

## Test contract

Adjacent tier-boundary regressions on restored GCA paths; `uv run ruff check` on write set; `git diff --check`; `uv run python -m scripts.governance.igx_gov ticket`.

## Out of scope

GCA STRICT re-implementation (Package B); OTLP transport (Package A); COMPAT/REPLAY/W4/EDER execution batches.

## Lifecycle state

in_progress

## Checkpoint

- EC04-DELTA-02 Package 0: inverse diff parent `7c9b1eb5` for five GCA files; GCA residual OPEN; AUD-EC04-06 process finding — nominal T-IGX-097-B write-set split to T-IGX-098-B/C/D/E.
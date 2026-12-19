# T-IGX-197-A | ARCH-FREEZE known-red KR-01/KR-02: gate-tests dependency sync

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

KNOWN_RED_REGISTER rows KR-01 (`pyarrow` missing, 19 VPI modules) and KR-02 (`psycopg` missing, 5 modules), both
ENV: the `gate-tests` job did not install dependencies that `tests/unit` imports at collection. Its sync line now adds
the already declared `integrations-postgresql` extra and `platform-proofs-vpi-dataset` dependency group.
No new dependency, no `pyproject.toml` or `uv.lock` change, no live PostgreSQL.

## Test contract

- `uv sync --extra dev-ci --extra dev-unit-cert --extra integrations-postgresql --group platform-proofs-vpi-dataset --frozen`
- `uv run --frozen pytest <the 24 KR-01/KR-02 modules> tests/unit/runtime/architecture/test_unit_certification_environment_contract.py`

## Write set

- `.github/workflows/unit-tests.yml`
- `governance/tickets/T-IGX-197-A.md`

## Out of scope

Known-red register status changes, other known-red rows, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

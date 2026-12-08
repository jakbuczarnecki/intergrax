# T-IGX-391-A | Remove direct getattr/setattr calls under intergrax/

Mandate: governance/mandates/M-000.yaml
Implementer session: local_8cbfb0f3-9d40-4185-9259-b9d087beb728

## Scope

Operator order (English rendering): "Fix everything" - remove the violations that make the full dispatch step
"Tier boundary and registry audits" fail; no baseline and no change of gate policy. This package:

- `intergrax/` no longer calls `getattr`/`setattr` directly outside the bridge modules.
- Typed attribute access where the type is declared; `intergrax/utils/attribute_access` only for dynamic or
  boundary access.
- Behaviour unchanged. Stacked on T-IGX-390-A.

## Test contract

Operator decision: no pytest run for this package.

- `uv run python scripts/maintenance/check_harness_no_getattr.py` reports nothing under `intergrax/`.
- `py_compile`, `ruff check` and an import of every changed module.

## Write set

- `governance/tickets/T-IGX-391-A.md`
- `intergrax/` files reported by the gate

## Out of scope

`tests/` violations (T-IGX-392-A), test purity (T-IGX-393-A), gate script and its GRANDFATHER list, re-pinning of
file hashes.

## Lifecycle state

quality_gate

## Review

Independent review pending.

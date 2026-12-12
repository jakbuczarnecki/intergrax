# T-IGX-390-A | Make the full getattr gate parse and cover its non-product debt

Mandate: governance/mandates/M-000.yaml
Implementer session: local_8cbfb0f3-9d40-4185-9259-b9d087beb728

## Scope

Operator order (English rendering): "Fix everything" - remove the violations that make the full dispatch step
"Tier boundary and registry audits" fail; no baseline and no change of gate policy. This first package:

- `intergrax/utils/attribute_access` behaves like `getattr` for instances, classes and modules.
- Two scripts that do not parse are repaired.
- `scripts/` and `testing_support/` no longer call `getattr`/`setattr` directly.
- Job `gate-governance-tier` installs the same dependencies as `gate-tests`.

`scripts/`, `testing_support/` and `.github/` are outside M-000 paths: the Operator merges this PR.

## Test contract

- `uv run python scripts/maintenance/check_harness_no_getattr.py` reports nothing under `scripts/` and `testing_support/`.
- `uv run pytest` on the bridge tests, `tests/unit/architecture/test_g01_ebh3_scan_roots.py` and the tests that
  import the changed modules.

## Write set

- `governance/tickets/T-IGX-390-A.md`
- `intergrax/utils/attribute_access.py`
- `scripts/` and `testing_support/` files reported by the gate
- `tests/unit/architecture/test_g01_ebh3_scan_roots.py` (unparseable census)
- tests for the bridge under `tests/unit/`
- `.github/workflows/unit-tests.yml` (dependency step of `gate-governance-tier` only)

## Out of scope

`intergrax/` and `tests/` violations (T-IGX-391-A, T-IGX-392-A), test purity (T-IGX-393-A), gate scripts' policy.

## Lifecycle state

quality_gate

## Review

Independent review pending.

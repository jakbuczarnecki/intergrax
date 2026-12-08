# T-IGX-399-A | Proof data installer tests: own byte-exact package instead of the scenario fixture

Mandate: governance/mandates/M-000.yaml
Implementer session: local_fa67e5f1-f2f8-4771-8696-783457963ea2

## Scope

Operator chat order (English rendering): "M-000: fix the 3 failing tests in test_installer.py and merge into
development."

Cause: the `tiny_v1` fixture under `platform_proofs/` records some checksums over CRLF bytes and others over LF bytes,
so it cannot be installed from any checkout. The installer unit tests now build their own package byte for byte.

## Write set

- `tests/unit/intergrax/proof_data/test_installer.py`
- `governance/tickets/T-IGX-399-A.md`

## Test contract

`uv run pytest tests/unit/intergrax/proof_data`.

## Acceptance

- All `tests/unit/intergrax/proof_data` tests pass, independent of checkout line endings.
- The installer tests assert the same behaviour as before.

## Residual (outside M-000)

The `tiny_v1` fixture stays inconsistent; `test_data_package.py` for the VPI scenario still fails on it.

## Lifecycle state

quality_gate

## Review

Independent review pending.

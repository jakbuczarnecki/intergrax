# T-IGX-398-A | Proof data descriptor: wrong file encoding raises the domain error

Mandate: governance/mandates/M-000.yaml
Implementer session: local_fa67e5f1-f2f8-4771-8696-783457963ea2

## Scope

Operator chat order (English rendering): "M-000: in intergrax/proof_data/descriptor.py a data descriptor file in a
wrong encoding must produce DataPackageDescriptorError instead of UnicodeDecodeError. Bring it to a merge into
development."

## Write set

- `intergrax/proof_data/descriptor.py`
- `tests/unit/intergrax/proof_data/test_descriptor.py`
- `governance/tickets/T-IGX-398-A.md`

## Test contract

`uv run pytest tests/unit/intergrax/proof_data`.
RED before the fix: the non-UTF-8 test fails with `UnicodeDecodeError`.

## Acceptance

- Loading a non-UTF-8 descriptor raises `DataPackageDescriptorError`, with `UnicodeDecodeError` as its cause.
- Other load and validation behaviour is unchanged.

## Lifecycle state

quality_gate

## Review

Independent review pending.

Review: PASS @ 49a00db3c46829e37cea233a7479c176a88d9201
Reviewer session: local_af302d01-1e20-4f20-85d1-4ac792256b8e

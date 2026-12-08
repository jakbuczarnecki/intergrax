# T-IGX-400-A | VPI tiny_v1 data package fixture: checksums over LF bytes, no line-ending conversion

Mandate: governance/mandates/M-000.yaml
Implementer session: local_fa67e5f1-f2f8-4771-8696-783457963ea2

## Scope

Operator chat answer "Yes, fix the fixture" (English rendering) to the question: "Do you allow fixing the `tiny_v1`
fixture under `platform_proofs/` and adding a rule for it in `.gitattributes`?"

`.gitattributes` and `platform_proofs/` are outside M-000 and outside the agent-mergeable paths: the Operator merges
this PR.

## Write set

- `.gitattributes`
- `platform_proofs/scenarios/verified_product_identification/data_package/fixtures/tiny_v1/package.json`
- `governance/tickets/T-IGX-400-A.md`

## Test contract

`uv run pytest tests/unit/platform_proofs/scenarios/verified_product_identification/test_data_package.py tests/unit/intergrax/proof_data`.

## Acceptance

- Every `package.json` entry matches the committed bytes of its file; `total_size_bytes` is their sum.
- The fixture files are checked out byte for byte on every platform and `core.autocrlf` setting.

## Residual (not in this package)

The test contract gives 31 passed, 2 failed. Both tests in `test_data_package.py` fail after the checksum stage with
`unknown embedding provider slug 'hf'`: the VPI data package path never loads the Integrations catalog, so
`load_vpi_embedding_configuration()` also fails in a fresh process. With the full catalog loaded by a throwaway pytest
plugin, both tests pass. Fixing the VPI code is outside this authorization.

## Lifecycle state

quality_gate

## Review

Independent review pending.

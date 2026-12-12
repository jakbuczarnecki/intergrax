# T-IGX-401-A | VPI embedding configuration: register the provider in the loader; fix Quick Start commands

Mandate: governance/mandates/M-000.yaml
Implementer session: local_fa67e5f1-f2f8-4771-8696-783457963ea2

## Scope

Operator chat answer "Yes, fix it" (English rendering) to the question: "After 1184 is merged, should I fix the
registration in these five entry points and the instruction in the README?"

The five entry points reach `load_vpi_embedding_configuration()`, so the registration is done once, in the loader.
`platform_proofs/` is outside M-000 and outside the agent-mergeable paths: the Operator merges this PR.

## Write set

- `platform_proofs/scenarios/verified_product_identification/application/config/embedding_configuration.py`
- `platform_proofs/scenarios/verified_product_identification/README.md`
- `platform_proofs/scenarios/verified_product_identification/DATASET_REPRODUCIBILITY.md`
- `tests/unit/platform_proofs/scenarios/verified_product_identification/test_embedding_configuration.py`
- `governance/tickets/T-IGX-401-A.md`

## Test contract

`uv run pytest` on `test_embedding_configuration.py`, `test_data_package.py`, `test_vpi_architecture_conformance.py`,
`test_vpi_vendor_import_gate.py` (all under the VPI unit tests) and `tests/unit/intergrax/proof_data`.

## Acceptance

- The loader succeeds in a fresh process with the default provider.
- The README `tiny_v1` install command exits 0 as written.

## Residual (not in this package)

97 passed, 5 failed; the same set gives 10 failures on `development`. Remaining:

- `test_vendor_swap_through_environment`, `test_openai_provider_string_is_configurable`: only `hf` is registered, so a
  provider chosen through `VPI_EMBEDDING_PROVIDER` is still unknown in a fresh process.
- One architecture conformance test and two vendor import gate tests: unrelated to this change.

Entry points that need `pyarrow` were not run: it is not in the default environment.

## Lifecycle state

quality_gate

## Review

Independent review pending.

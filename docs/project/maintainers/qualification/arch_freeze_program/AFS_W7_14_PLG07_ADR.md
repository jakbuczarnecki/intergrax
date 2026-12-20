# ADR - AFS-W7-14 integration registry closure (FRZ-PLG-07)

Status: accepted by the Operator ruling R22 option b ([OD-AF-36](operator_decisions/OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20.md)).

Context: `register_integration` returned early for a slug outside the provider layout and accepted `override=True` for any existing slug, so an integration package could expand its own authority.

Decision: refuse non-layout slugs; refuse `override` over a row with another `env_prefix`; lift both only in the explicit test scope `unrestricted_registration_for_tests` (enabled by an autouse fixture in `tests/conftest.py`). A gate test asserts no production tier references the test scope.

Alternatives rejected: keep the gap as a documented limitation (R22 option a); blanket refusal of every override (breaks provider re-registration and `augment_integration_contract_specs`).

Known limit: ownership is identified by `env_prefix`, the provider-owned manifest field; a package that copies another provider's `env_prefix` is not distinguished.

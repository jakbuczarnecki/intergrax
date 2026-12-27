# Scenario Factory (`agents/scenario_factory`)

Tier-2 package of SCENARIO-FACTORY-X: the only semantic implementation of the factory.
Specification: `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md`.

Current content (SFS-W1-01) is contracts and canonical identity only. No agent class is
mounted and nothing is registered as a runnable or production agent.

## Public surface

| Import | Content |
|--------|---------|
| `agents.scenario_factory.contracts` | SFX-CON-01..17, shared types, `SfxContractModel`, decided approval rules (OD-SFX-17/18) |
| `agents.scenario_factory.canonical` | `canonical_json_bytes`, `canonical_digest`, `parse_json_strict`, `CanonicalizationError` |
| `agents.scenario_factory.contracts.schema_export` | schema export, drift and design-agreement checks |

Build a record with `Contract.sealed(...)`; after loading a stored record call
`verify_digest()`. Contracts do not check the digest on construction.

## Schemas

Committed under `contracts/schemas/`. Regenerate and check:

```bash
uv run python -m agents.scenario_factory.contracts.schema_export
uv run python -m agents.scenario_factory.contracts.schema_export --check --design-dir docs/project/maintainers/qualification/scenario_factory_x/design/schemas
```

## Left to the service layer

- The approver differs from the author of the approved artifact (OD-SFX-18).
- API-key callers stay at L0 and L1 (OD-SFX-17).
- The lifecycle stream is gap-free and chained by `previous_record_digest`.

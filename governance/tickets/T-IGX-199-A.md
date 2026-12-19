# T-IGX-199-A | T-AF2-CLOSED-WORLD: remove the `exec` signature mirror and move the six shifted disposition keys

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

`arch_freeze_b1_closed_world_inventory.py --strict-certify` exits 1 with `undisposed_mandatory:7` (T-IGX-193-A).

- Six keys are the same calls in the same functions at new lines (independent reviewer confirmation): the keys move,
  the verdict `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` is unchanged.
- The seventh is the `exec` in `mcp_server_engine.py`. It is replaced, red-first, by a wrapper that sets
  `__signature__`; keyword-only parameters and defaults without a source `repr` must work. No disposition is added.

## Test contract

- `uv run pytest tests/unit/applications/test_mcp_server_engine.py` and the other MCP engine test files.
- `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify`
- `uv run ruff check` on the changed Python files.
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-199-A.md` (new)
- `intergrax/applications/_shared/mcp_server_engine.py`
- `tests/unit/applications/test_mcp_server_engine.py`
- `docs/project/maintainers/qualification/arch_freeze_b1_mandatory_dispositions.json` (protected path: human merge)

## Out of scope

New dispositions, the stale `product_manifest_registry.py:30` entry, the inventory engine, ledger, roadmap, review
record, merge.

## Lifecycle state

quality_gate

## Review

Pending: independent review by a session that did not implement.

Review: PASS @ d9cdcab3dc314be97c2b98852405de9756997865
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

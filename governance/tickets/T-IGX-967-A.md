# T-IGX-967-A - Closed-world strict certify: move two shifted disposition keys, retire one by a static import

Mandate: governance/mandates/M-002.yaml
Implementer session: fc442a9f-cb27-4828-b652-548d0dc7f572

## Scope

`arch_freeze_b1_closed_world_inventory.py --strict-certify` exits 1 with `undisposed_mandatory:3`.

- Two keys are the same dynamic calls at new lines (`wiring.py` 83 to 84, vectorstore `prod_slo.py` 57 to 70): the
  keys move, the verdict `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` is unchanged.
- The seam qualification test imported a fixed module name through a variable: it becomes a static import after the
  install step, and its disposition key is removed. No disposition or disposition kind is added.

## Test contract

- `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/...`
- `uv run pytest` on the edited seam qualification test file.
- `uv run ruff check` on the edited test file.
- `uv run python -m scripts.governance.igx_gov ticket`

## Write set

- `governance/tickets/T-IGX-967-A.md`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_scoped_source_seam_qualification.py`
- `docs/project/maintainers/qualification/arch_freeze_b1_mandatory_dispositions.json` (protected path: human merge)

## Out of scope

The inventory engine, other disposition entries, product code, ledger, roadmap, review record, merge.

## Lifecycle state

quality_gate

## Review

Pending: protected path, Operator merge.

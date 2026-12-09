# T-IGX-967-A - Closed-world strict certify: move two shifted disposition keys, retire one by a static import

Mandate: governance/mandates/M-002.yaml
Implementer session: local_280e3460-8d7c-427e-9028-f6c72195cdba

The work ran as a subagent of that host session (transcript `fc442a9f-cb27-4828-b652-548d0dc7f572`, agent
`a12d221d3ccc0a140`).

## Scope

`arch_freeze_b1_closed_world_inventory.py --strict-certify` exits 1 with `undisposed_mandatory:3`.

- Two keys are the same dynamic calls at new lines (`wiring.py` 83 to 84, vectorstore `prod_slo.py` 57 to 70): the
  keys move, the verdict `EXTRACTOR_LIMITATION_ARCH_FREEZE_B1_V1` is unchanged.
- #1305, merged during the package, shifted a third such key the same way (`vision_adapter_registry.py` 60 to 62).
- #1308 (merged after the review) shifted or removed further keys: `agent_resolution.py` 61 to 62 and 129 to 130 (one
  added import above, both `importlib.import_module` calls unchanged) and `utils/lazy_export.py` 25 to 28
  (`export_from_import_path` unchanged, three lines added above) are moved; `agents/authoring/__init__.py:38` is
  deleted because #1308 removed its `importlib.import_module` call (it now calls `export_from_import_path`). The
  review recorded below does not cover these moves.
- The seam qualification test imported a fixed module name through a variable: it becomes a static import after the
  install step, and its disposition key is removed. No disposition or disposition kind is added.
- The test's install step works in a uv environment without `pip` (`uv pip install`, `pip` as fallback).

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

Review: PASS @ e75ff0c1157395d85f00c022869fde1d0f09b41c
Reviewer session: cli_ace36b68-82f7-47cb-8fc8-55d2a3dc53a3

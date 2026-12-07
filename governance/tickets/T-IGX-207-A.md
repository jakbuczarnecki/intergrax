# T-IGX-207-A | repair governance-tier gates left red after T-IGX-205-A

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

- knowledge_document_conformance: the frozen public surface predates the scoped reference-read port
  (`docs/project/architecture/RAG.md`, MP-5F B2).
- scaffold_harness_alignment: the lab host factory imported `integration_wiring` instead of the `wiring` seam.
- plugin_catalog: the side-effect plugin test did not bind the active execution governance identity.

## Test contract

- `uv run pytest tests/unit/tools/test_external_tool_plugin.py tests/unit/architecture/test_knowledge_document_conformance_gate.py`

## Write set

- `applications/lab_application/host/factory.py`
- `scripts/maintenance/check_knowledge_document_conformance.py`
- `tests/unit/tools/test_external_tool_plugin.py`
- `governance/tickets/T-IGX-207-A.md`

## Out of scope

`check_harness_no_getattr` (includes protected `scripts/governance/igx_gov`), `check_ci_gate_test_purity`,
`intergrax doctor --ci`, the external contractor smoke test, files of open PRs, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

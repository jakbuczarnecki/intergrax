# T-IGX-260-A | republish the governance-tier gate repairs of PR #1049

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84

## Scope

PR #1049 was merged into the stale branch `igx/t-igx-205-a-ci-reds`, so its changes never reached `development`.
This ticket republishes them. A new id is used because `T-IGX-207-A` on `development` names another ticket.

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
- `governance/tickets/T-IGX-260-A.md`

## Out of scope

`check_harness_no_getattr`, `check_ci_gate_test_purity`, `intergrax doctor --ci`, files of open PRs, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 6bc4b41b449a26591036960e3e7108f3a45d6cf5
Reviewer session: local_2ef8efa0-5c17-470f-9748-ba78904f8b97
Reviewed PR: #1077 merged as 19544ed2427a51fdbf101d71d53e7fd2760c1076

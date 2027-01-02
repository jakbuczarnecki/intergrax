# Architecture Reopen Record - IDENTITY

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0004. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0004 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0004 must be regenerated at the final candidate; they were not regenerated here.

## Trigger and scoped surface

Trigger: Public contracts change (`AgentRunRequest`, `ToolExecutionRequest`, `ToolWiringContext`, the `bind_run` protocol signature) and identity propagation changes.

Change: The run request, tool execution request, tool wiring context and declarative run binding carry the canonical request identity from the runtime request to the tool call; a tenant or user conflict is refused.

Surfaces: Identity authority; `ExecutionRequest` boundary; Decision and governance authorization (identity input). Exactly these 12 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/agents/authoring/acp_run.py`
- `intergrax/agents/persistence/declarative_run_binding.py`
- `intergrax/contracts/agent_run.py`
- `intergrax/contracts/request_identity_spine.py`
- `intergrax/runtime/nexus/agents/acp_uaep_shim.py`
- `intergrax/runtime/nexus/agents/catalog_declarative_invoker.py`
- `intergrax/runtime/nexus/agents/runtime_request_bridge.py`
- `intergrax/runtime/nexus/tools/nexus_execution_bound_catalog_tool_invoker.py`
- `intergrax/tools/core/run_tenant_handler.py`
- `intergrax/tools/execution_models.py`
- `intergrax/tools/registry/tenant_binding.py`
- `intergrax/tools/registry/wiring.py`

## Affected invariants

INV-2, INV-3, INV-5, INV-8; REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Tool execution could not tell which identity a run was started for, so tenant checks used model-supplied values.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Keep tenant checks on tool arguments only: rejected, arguments are model controlled. (b) Ambient context variable: rejected, hidden extension mechanism. (c) Explicit carrier on the request contracts: chosen.

## Compatibility and migration

New request and context fields are optional. The `bind_run` protocol gains the `canonical_identity` keyword, so third-party implementations must be updated. The identity on `AgentRunRequest` is runtime-only and is lost on serialization. No data migration.

Version markers: a constant marks the `bind_run` contract (ECS-S5-42-FIXX). `AgentRunRequest` keeps its version literal, and the tool execution request and wiring models have no version field; this record and the migration text name the change instead.

Installer texts: `MIGRATION_AND_ROLLBACK.md` C-M1.

## Recertification scope

Gate families 8, 1, 2, 3 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Identity single-authority gate and EE-A2 certification.

Existing check: AI sessions. `ECS-S5-42/INDEPENDENT_CHECK_REC.md`: NOT ACCEPTED at `0c66c7aa1d..4facb14c9a`, delta `4facb14c9a..a9978a2943` ACCEPTED with LOW findings. `ECS-S5-42/INDEPENDENT_CHECK_SCH2.md`: CONFIRMED WITH FINDINGS at `807539b774`.

Open: Independent check of the contract files `agent_run.py`, `request_identity_spine.py`, `declarative_run_binding.py`, `acp_run.py` and the three agent shim files was not found in the searched check ranges. No version marker for the evolved contracts.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. Restore `TOOL_AUTHORIZATION` before this group or together with it.

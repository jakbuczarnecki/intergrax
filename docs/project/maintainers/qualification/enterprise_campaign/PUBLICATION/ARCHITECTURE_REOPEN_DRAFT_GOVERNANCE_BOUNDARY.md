# Architecture Reopen Record - GOVERNANCE_BOUNDARY

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0002. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0002 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0002 must be regenerated at the final candidate; they were not regenerated here.

Assigned to this group after the inventory (ECS-S5-42-REG11, producer assignment, to be confirmed by the review): the dashboard tenant guard of ECS-S5-42-FIXAC in `intergrax/applications/_shared/product_observability_dashboard_routes.py` and `intergrax/applications/_shared/product_observability_dashboard_wiring.py`. It is a tenant scope denial at a serving boundary, which is inside the title of this group. The two paths did not differ from `G2` at the inventoried revision, so they are in neither the path list nor the draft record; add them to `CLASSIFICATION_INPUT.json` at the regeneration.

## Trigger and scoped surface

Trigger: `DENY` semantics and the authorization boundary change. The audit bound is ambiguous (evidence retention), so C.

Change: Blocking context hooks now stop graph execution; a tenant request on a tenant-less resource is denied unless marked global; the UAEP executor in strict or production posture refuses to build without context engine and model adapter; the in-memory audit sink is bounded and drops the oldest entries.

Surfaces: Governance boundary; Nexus ownership; evidence. Exactly these 8 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/applications/_shared/application_security_wiring.py`
- `intergrax/contracts/middleware_hook_semantics.py`
- `intergrax/runtime/agent_governance/audit.py`
- `intergrax/runtime/nexus/context/context_manager.py`
- `intergrax/runtime/nexus/execution/graph_executor.py`
- `intergrax/runtime/nexus/uaep/uaep_executor.py`
- `intergrax/runtime/security/defense_plugin.py`
- `intergrax/runtime/security/tenant_scope.py`

## Affected invariants

INV-2, INV-5, INV-9; REL-5, REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Blocking decisions were not honoured on the graph path and a tenant request could pass on a tenant-less resource.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Warn only: rejected, not fail-closed. (b) Per-host policy switch: rejected, second authorization behaviour. (c) Deny in the shared rule, with an explicit global marker: chosen.

## Compatibility and migration

Resources that are intentionally global must set `resource_is_global` or they are denied. Hosts building the executor in strict or production posture without a context engine and model adapter now fail at construction.

Production hosts do rely on the in-memory audit sink: the declarative tool wiring (`intergrax/applications/_shared/declarative_tool_wiring.py`) builds the boundary without a sink, and no shipped host passes a durable one. The trail is lost at a restart and, with the new bound, is incomplete after 10,000 events. This is a REL-5 question that the reviewer must answer. The audit read reports an incomplete trail and the wiring accepts an optional sink (ECS-S5-42-FIXX).

Version markers: a constant marks the middleware subject contract (ECS-S5-42-FIXX).

Installer texts: `MIGRATION_AND_ROLLBACK.md` C-M7, C-M8, C-M9.

## Recertification scope

Gate families 3, 14, 7 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Nexus and governance gates. The statement on production hosts and the in-memory audit sink is under Compatibility and migration.

Existing check: AI sessions. D01 delta check (`0cc58f6d1c`) for `uaep_executor.py` only. Final delivered fixes verdict at `a506e17367` covers the run-time guard and reports the build-time refusal as not delivered at that revision.

Open: Audit C (AI session, `INDEPENDENT_AUDIT_C.md`) read the group; its finding F3 (LLM hook subject without `resource_tenant_id`) is not assigned to a fix package. Before that audit no independent check was found for `tenant_scope.py`, `defense_plugin.py`, `application_security_wiring.py`, `middleware_hook_semantics.py`, `context_manager.py`, `graph_executor.py`, `audit.py`.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. The old unbounded sink returns.

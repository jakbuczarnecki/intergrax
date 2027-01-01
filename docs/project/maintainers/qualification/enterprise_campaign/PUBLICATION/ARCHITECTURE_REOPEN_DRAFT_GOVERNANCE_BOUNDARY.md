# Architecture Reopen Record - GOVERNANCE_BOUNDARY

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0001. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: `DENY` semantics and the authorization boundary change. The audit bound is ambiguous (evidence retention), so C.

Change: Blocking context hooks now stop graph execution; a tenant request on a tenant-less resource is denied unless marked global; the production UAEP executor refuses to build without context engine and model adapter; the in-memory audit sink is bounded and drops the oldest entries.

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

INV-2, INV-9; REL-5, REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Blocking decisions were not honoured on the graph path and a tenant request could pass on a tenant-less resource.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Warn only: rejected, not fail-closed. (b) Per-host policy switch: rejected, second authorization behaviour. (c) Deny in the shared rule, with an explicit global marker: chosen.

## Compatibility and migration

Resources that are intentionally global must set the marker or they are denied. Hosts building the executor in production mode without engine and adapter now fail at construction. The bounded sink discards old in-memory audit entries.

## Recertification scope

Gate families 3, 14, 7 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Nexus and governance gates; a statement on whether any production host relies on the in-memory audit sink.

Existing check: AI sessions. D01 delta check (`0cc58f6d1c`) for `uaep_executor.py` only. Final delivered fixes verdict at `a506e17367` covers the run-time guard and reports the build-time refusal as not delivered at that revision.

Open: No independent check found for `tenant_scope.py`, `defense_plugin.py`, `application_security_wiring.py`, `middleware_hook_semantics.py`, `context_manager.py`, `graph_executor.py`, `audit.py`.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.

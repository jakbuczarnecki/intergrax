# Architecture Reopen Record - TOOL_AUTHORIZATION

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `c410fc49e24dc8bb1d31e8384d80171322b1c426`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0012. Freeze remains in force for all unaffected surfaces.

## Trigger and scoped surface

Trigger: Authorization behaviour changes: a previous ALLOW becomes a refusal, one change is breaking, and two public models gain fields.

Change: Cost, approval (HITL), memory, platform and record tools act only for the run tenant and, where needed, a trusted identity; calls accepted before are refused, and the unscoped record partition is gone. Quotas gain a scope kind.

Surfaces: Governance boundary; identity authority; tool contracts. Exactly these 16 held paths; `intergrax/runtime/execution` is not among them.

- `intergrax/runtime/architecture/cost_quota.py`
- `intergrax/runtime/architecture/tenant_fairness_quota.py`
- `intergrax/skills/providers/platform/manifests.py`
- `intergrax/skills/providers/platform/platform.secret_admin/USAGE.md`
- `intergrax/skills/providers/platform/platform.secrets_flags/USAGE.md`
- `intergrax/tools/providers/cost/handlers.py`
- `intergrax/tools/providers/cost/service.py`
- `intergrax/tools/providers/hitl/contracts.py`
- `intergrax/tools/providers/hitl/handlers.py`
- `intergrax/tools/providers/hitl/service.py`
- `intergrax/tools/providers/memory/handlers.py`
- `intergrax/tools/providers/memory/service.py`
- `intergrax/tools/providers/platform/handlers.py`
- `intergrax/tools/providers/platform/service.py`
- `intergrax/tools/providers/records/handlers.py`
- `intergrax/tools/providers/records/service.py`

## Affected invariants

INV-2, INV-8; REL-6. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Tools could read or write another tenant's quota, approval, memory, flag or record data.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Document the limit: rejected, cross-tenant access. (b) Per-host filtering outside the tools: rejected, not all hosts would apply it. (c) Bind in the tool handlers: chosen.

## Compatibility and migration

Callers without a run tenant, and approvals without a trusted human identity, are now refused. Records in the unscoped legacy partition are no longer reachable through the tools; no migration is delivered.

## Recertification scope

Gate families 3, 8 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Tool provider unit tests listed in the classification summary.

Existing check: AI sessions. FIXB check: CONFIRMED WITH FINDINGS (`093f072550..4ce53fc64b`, checked at `0af3d3b426`). FIXC check: CONFIRMED WITH FINDINGS (`b8ef162ed2..424737da29`, checked at `f0c15b6a1f`). REC delta: ACCEPTED (`a9978a2943`).

Open: `platform/service.py` and `records/handlers.py` changed after every checked revision. No migration statement for data in the unscoped record partition.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: revert the group's changes to the `G2` blobs with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must pass the group tests before it is merged; IDENTITY underlies TOOL_AUTHORIZATION and cannot be reverted alone.

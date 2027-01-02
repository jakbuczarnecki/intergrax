# Architecture Reopen Record - TOOL_AUTHORIZATION

DRAFT. Not approved. Approval is the Operator's.

Type: scoped. Inventory revision `d008cb682d2f687dfb735671490953e5cacef6b5`, baseline `G2` `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`. Exception record draft: HPX-0013. Freeze remains in force for all unaffected surfaces.

## Precondition

`held_path_freeze.v1.json` has phase `POST_FREEZE` (OD-AHE-01, 2027-01-01), so exception records are read. No phase switch is part of the campaign's publication. This record and HPX-0013 are drafts: they allow nothing until the Operator approves the exception after recertification and independent review. Numbering starts at HPX-0002 because HPX-0001 is taken on `development` by Adaptive Harness; records are append-only and the last record that lists a path governs it. The inventory, the path list and the blob hashes of exception record draft HPX-0013 must be regenerated at the final candidate; they were not regenerated here.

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

INV-2, INV-5, INV-7, INV-8; REL-6. INV-7 is listed because the record partition key changes. Review must confirm that each still holds; this draft does not certify it.

## Reason and alternatives considered

Reason: Tools could read or write another tenant's quota, approval, memory, flag or record data.

Alternatives (reconstructed for this draft, not a record of a past decision): (a) Document the limit: rejected, cross-tenant access. (b) Per-host filtering outside the tools: rejected, not all hosts would apply it. (c) Bind in the tool handlers: chosen.

## Compatibility and migration

Callers without a run tenant, and approvals without a trusted human identity, are now refused. Records stored without the tenant prefix are no longer reachable through the tools; no migration is delivered.

Version markers: `QuotaGovernanceReport` and `TenantFairnessQuotaPlan` move to `schema_version` `2.0.0` (ECS-S5-42-FIXX). The human decision output has no version field; its new field is named here.

Installer texts: `MIGRATION_AND_ROLLBACK.md` C-M2, C-M3, C-M4, C-M5.

## Recertification scope

Gate families 3, 8 (files in `PUBLICATION_CLASSIFICATION.md`), the group's EC test files, ruff, format, pyright, and an independent audit of the published SHA.
Additionally: Tool provider unit tests listed in the classification summary.

Existing check: AI sessions. FIXB check: CONFIRMED WITH FINDINGS (`093f072550..4ce53fc64b`, checked at `0af3d3b426`). FIXC check: CONFIRMED WITH FINDINGS (`b8ef162ed2..424737da29`, checked at `f0c15b6a1f`). REC delta: ACCEPTED (`a9978a2943`).

Open: `platform/service.py` and `records/handlers.py` changed after every checked revision. No migration statement for data in the unscoped record partition.

## Rollback

Before publication: drop the group from the publication; nothing on `development` changes. After publication: restore the group's files to their `G2` versions with a new commit and re-run the same families (a path restored to `G2` needs no exception). Groups share callers, so a partial revert must be built and pass the group tests before it is merged. Restore this group before `IDENTITY` or together with it.

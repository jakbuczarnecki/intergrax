# DECISION - OD-AF-36 (AFS-W7-14) FRZ-PLG-07 / R22 option b: close integration registry registration, and the G2 re-pin

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-14 (FRZ-PLG-07: an integration package cannot self-expand authority) |
| **Basis** | Operator chat reply on 2026-12-20, verbatim (Polish): "Zatwierdzam R22 opcja b". It answers the presented option: "b) Close it: slugs outside the provider layout are refused, and `override` is limited to the owning row or tests. This is a product change (C) and needs a new pin." Authority: Operator. Ratification of the G2 re-pin is the Operator's merge. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-14 implementer, on the orchestrator's instruction |

## Status

R22 ruling (option b): RATIFIED (Operator, 2026-12-20). G2 re-pin: PENDING OPERATOR RATIFICATION (see below).

## Decision

- `intergrax/integrations/registry/catalog.py` refuses a slug outside the provider layout (`SLUG_CATEGORY`) and refuses `override=True` over a row that belongs to another provider (different `env_prefix`). `override` stays allowed for the owning row and, through `unrestricted_registration_for_tests`, for tests.
- Defect closed: the earlier guard returned for any slug outside the layout, so any package could register any category, and any caller could replace another provider's slug with `override=True`.
- Known limit: ownership is identified by the manifest `env_prefix`; a package that copies another provider's `env_prefix` is not distinguished.
- Product change, class C. Entry point plugins with a slug outside the layout are refused at admission (MANIFEST_INVALID, fail-closed).

## G2 re-pin

**G2'''''''' = `09972de31e538800d7b3236ff2eaa4b6b23f4b0e`**, the last held-path commit of the pull request of this item (previous G2''''''' = `aabbddf4e70cf9c4dc0e5526359434069af06b2d`). Reason: the product change above is a held-path change.

- The commit after it changes docs only: `held_path_freeze.v1.json` (`g2_sha` and one new history entry naming this record), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, the republished final manifests, the register row and this record.
- The pull request MUST be merged with a merge commit (not squash), so that the new G2 stays an ancestor of development.
- The re-pin uses the mechanism ruled in OD-AF-29 option A (record [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md)), as in OD-AF-32 and OD-AF-34.
- Development already carries PR #2237 (prod_q r1 follow-on test re-aligned to OD-AF-32 B2); the merge commit of this pull request includes it in the pinned history.
- The re-pin is a reserved decision and is PENDING OPERATOR RATIFICATION by the Operator's merge with a merge commit.
- FCS'''' / M3'''' is proposed at the merge commit after a green full CI (a later record, not in this pull request). M3''' `aabbddf4` is superseded for FRZ-PLG-07 by that record.

## Not decided here

ENTRY, CLOSED, any PASS claim and any qualification status.

# DECISION - OD-AF-36 (AFS-W7-14) FRZ-PLG-07 / R22 option b: close integration registry registration

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-36-PLG07-R22-REGISTRY-CLOSURE-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-14 (FRZ-PLG-07: an integration package cannot self-expand authority) |
| **Basis** | Operator chat reply on 2026-12-20, verbatim (Polish): "Zatwierdzam R22 opcja b". It answers the presented option: "b) Close it: slugs outside the provider layout are refused, and `override` is limited to the owning row or tests. This is a product change (C) and needs a new pin." Authority: Operator. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-14 implementer, on the orchestrator's instruction |

## Status

RATIFIED (Operator, 2026-12-20).

## Decision

- `intergrax/integrations/registry/catalog.py` refuses a slug outside the provider layout (`SLUG_CATEGORY`) and refuses `override=True` over a row that belongs to another provider (different `env_prefix`). `override` stays allowed for the owning row and, through `unrestricted_registration_for_tests`, for tests.
- Defect closed: the earlier guard returned for any slug outside the layout, so any package could register any category, and any caller could replace another provider's slug with `override=True`.

## Consequence

- Product change, class C, on the held path `intergrax/integrations/registry/catalog.py`.
- M3''' `aabbddf4e70cf9c4dc0e5526359434069af06b2d` is superseded for FRZ-PLG-07 by a later re-pin decision. The held-path freeze phase stays `FREEZE_HOLD` until that decision: the exception HPX-0001 is recorded but honoured only in `POST_FREEZE`.
- Entry point plugins with a slug outside the layout are refused at admission (MANIFEST_INVALID, fail-closed).

## Not decided here

The re-pin (new G2 and M3'''), ENTRY, CLOSED, any PASS claim and any qualification status.

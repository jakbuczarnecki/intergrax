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
- The policy lift is private to tests: `_unrestricted_registration_for_tests` raises `RuntimeError` unless `_pytest` is loaded (`sys.modules`), and a gate test scans intergrax/, agents/, applications/, scripts/ and examples/ for every name of the mechanism.
- Residual limit: in-process code can still monkeypatch module state. In-process plugins are inside the trust boundary; the closure guards against accidental and declarative expansion, not hostile in-process code.
- Known limit: ownership is identified by the manifest `env_prefix`; a package that copies another provider's `env_prefix` is not distinguished.
- Product change, class C. Entry point plugins with a slug outside the layout are refused at admission (MANIFEST_INVALID, fail-closed).

## G2 re-pin

**G2'''''''' = `1d1f39c3c04333c352942cd21f5aba8206fd6e53`**, the last held-path commit of the pull request of this item (previous G2''''''' = `aabbddf4e70cf9c4dc0e5526359434069af06b2d`). Reason: three held-path changes in this pull request, each an I-2 return to W7:

- `intergrax/integrations/registry/catalog.py` (commit `da761366e7`): PLG-07 R22 option b, the registry closure above.
- `scripts/qualification/pdc_x_requirements.py` (cherry-picked from #2238, original commits `c77959f01a` and `ecfcf160d4`): the PDC generator fix for the #2234 generated-output drift that turned `tests/unit/governance/test_pdc_x_requirements.py::test_committed_outputs_are_current_and_valid` red on development (DOC-03 and DEBT-04..06 records, `AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`).
- `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (cherry-picked from #2239, original commits `4f9abe5877` and `ddcb2522ac`): the R4 allowlist entries per OD-AF-28 R4.

The pin is the last of them.

- The commit after it changes docs only: `held_path_freeze.v1.json` (`g2_sha` and one new history entry naming this record), the `G2` row of `ARCH_FREEZE_SHA_LADDER.md`, the republished final manifests, the register row and this record.
- The pull request MUST be merged with a merge commit (not squash), so that the new G2 stays an ancestor of development.
- The re-pin uses the mechanism ruled in OD-AF-29 option A (record [`OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md`](./OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19.md)), as in OD-AF-32 and OD-AF-34.
- Development already carries PR #2237 (prod_q r1 follow-on test re-aligned to OD-AF-32 B2); the merge commit of this pull request includes it in the pinned history.
- The re-pin is a reserved decision and is PENDING OPERATOR RATIFICATION by the Operator's merge with a merge commit.
- FCS'''' / M3'''' is proposed at the merge commit after a green full CI (a later record, not in this pull request). M3''' `aabbddf4` is superseded for FRZ-PLG-07 by that record.

## Not decided here

ENTRY, CLOSED, any PASS claim and any qualification status.

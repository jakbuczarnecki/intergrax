# ARCH-FREEZE ECAP section 16 handoff record (AFS-W8-07)

**Final fields written by AFS-W8-08-P478 (2027-01-01) for the closure SHA `1d6173e62b18d0bd141855d4ae7a4a98a6f75312`. ARCH-FREEZE is CLOSED with declared scope and residuals.**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-07 (depends on AFS-W8-06; do not edit it). ECAP: [protocol section 16](../ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md).

[OD-AF-118](operator_decisions/OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 8: the references for the receiving programmes are recorded here, under `qualification/`; their files are not edited. Whether that meets the acceptance "each receiving programme references the frozen contracts" is **not established** and is judged at AFS-W8-07.

## Handed-over facts

| Fact | Reference |
| --- | --- |
| FORMAL_CLOSURE_PUBLICATION_SHA (`<S>`) | `1d6173e62b18d0bd141855d4ae7a4a98a6f75312` ([ladder](../ARCH_FREEZE_SHA_LADDER.md)) |
| CLOSED declaration | [closure publication](w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md), applied at `<S>` by [OD-AF-125](operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md); [terminal check](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md) |
| M3 / G2 | `af686cd497310f2133eae49caac86428a2a77546` / `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Frozen manifests | [`manifests/FINAL_INDEX.json`](manifests/FINAL_INDEX.json), generated from G2; drift gate `scripts/maintenance/check_arch_freeze_manifest_drift.py` |
| Layer manifest | `layer_manifest.json`, SHA-256 `318fc426416ebca222ca7f1bdafba199501e45cf8215275207d470abbf03fe38` |
| Contract manifest | `contract_manifest.json`, SHA-256 `8ff4eb8cd619903be54723676cf429e05b1f7d84389d314d65c04a9754e7cee4` (versioning gate limit: DF-302) |
| Ownership manifest | `ownership_manifest.json`, SHA-256 `2f035bf0487b658b3994fea17464720ca1a74c619b6d7f4c5eee56788075f241` |
| Composition manifest | `composition_manifest.json`, SHA-256 `e74d07b529f2dad24bb2af7b1a2fc0fdbbe90ca4fa272e5114b9914902e112b7` |
| Post-freeze change policy | OD-AF-25; [`../AFS_W5_07_PFP_ACTIVATION_RECORD.md`](../AFS_W5_07_PFP_ACTIVATION_RECORD.md); [`w8_records/AFS_W8_01_CHANGED_SINCE_AUDIT.md`](w8_records/AFS_W8_01_CHANGED_SINCE_AUDIT.md) |
| Post-freeze ENT baseline | `ACCEPTED_BASELINE_SHA` `af686cd497310f2133eae49caac86428a2a77546` ([run record](w8_records/AFS_W8_02_CERTIFYING_RUN_RECORD.md)) |
| Continuous enforcement and reopen triggers | ECAP section 16 (`FULL`, `FREEZE`, `CHANGED-SINCE`; expected-red set of section 16.2); the G2 value printed in section 16.1 is outdated (DF-304) |
| Limits that travel with the handoff | [admission dossier](ARCH_FREEZE_W8_ADMISSION_DOSSIER.md), declared residuals; no production readiness and no scenario readiness is claimed |

## Receiving programmes

Each receives: the four manifests above at G2, the post-freeze policy, the ENT baseline, and `<S>`.

The frozen-contract reference is the same for the three programmes: the contract, layer, ownership and composition manifests pinned by [`manifests/FINAL_INDEX.json`](manifests/FINAL_INDEX.json) (G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`; SHA-256 values above), as frozen at `<S>` = `1d6173e62b18d0bd141855d4ae7a4a98a6f75312`.

| Programme | Its carrier document (not edited) | Frozen-contract reference |
| --- | --- | --- |
| SFX | `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` (OD-ECAP-16) | `FINAL_INDEX.json` and the four manifests at `<S>`, recorded here |
| SEF-X | `docs/project/maintainers/plans/satellites/ASF_SEF_MASTER_ARCHITECTURE_AND_IMPLEMENTATION_PLAN.md` | `FINAL_INDEX.json` and the four manifests at `<S>`, recorded here |
| SCENARIO-READINESS-X | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` section 3.0.7 | `FINAL_INDEX.json` and the four manifests at `<S>`, recorded here |

## Acceptance (AFS-W8-07)

- "Each receiving programme references the frozen contracts" is **met by decision, not literally**: OD-AF-118 point 8 records the references required by AFS-W8-07 here and leaves the carrier documents unedited, so those documents themselves do not carry the reference. This is the authoring session's reading, not an independent verdict.
- The four manifest files hash to the SHA-256 values in the table above at `<S>`.
- Also travelling with the handoff: DF-305 (six `FRZ-EVOL` rows keep `SCOPED` labels), DF-307 (the ENT-AUDIT-X closure preflight fails) and DF-308 (no PFP audit run at `<S>`).

## After CLOSED

Deferred corrections keep their rows in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](ARCH_FREEZE_DEFERRED_FINDINGS.md) (among them DF-128, DF-297, DF-299, DF-300, DF-301, DF-302).

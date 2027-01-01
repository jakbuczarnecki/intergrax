# ARCH-FREEZE ECAP section 16 handoff record (AFS-W8-07)

**DRAFT - the fields marked `<S>` or "pending" depend on CLOSED. Nothing is handed over while ARCH-FREEZE is not CLOSED.**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-07 (depends on AFS-W8-06; do not edit it). ECAP: [protocol section 16](../ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md).

[OD-AF-118](operator_decisions/OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 8: the references for the receiving programmes are recorded here, under `qualification/`; their files are not edited. Whether that meets the acceptance "each receiving programme references the frozen contracts" is **not established** and is judged at AFS-W8-07.

## Handed-over facts

| Fact | Reference |
| --- | --- |
| FORMAL_CLOSURE_PUBLICATION_SHA | `<S>` pending |
| CLOSED declaration | pending |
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

Each receives: the four manifests above at G2, the post-freeze policy, the ENT baseline, and `<S>` once it exists.

| Programme | Its carrier document (not edited) | Reference state |
| --- | --- | --- |
| SFX | `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` (OD-ECAP-16) | recorded here; `<S>` pending |
| SEF-X | `docs/project/maintainers/plans/satellites/ASF_SEF_MASTER_ARCHITECTURE_AND_IMPLEMENTATION_PLAN.md` | recorded here; `<S>` pending |
| SCENARIO-READINESS-X | `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` section 3.0.7 | recorded here; `<S>` pending |

## State before `<S>` (2027-01-01, at `43b7b3f80890eb2393a0b9ee39b27bda8efaa1f3`)

- The four manifest files hash to the SHA-256 values in the table above.
- The handoff itself, and the acceptance "each receiving programme references the frozen contracts", are IMPLEMENTED - PENDING VERIFICATION (AFS-W8-07 depends on AFS-W8-06).
- Fields to fill after `<S>`: `FORMAL_CLOSURE_PUBLICATION_SHA`, the CLOSED declaration and the reference state of the three programmes.
- Also travelling with the handoff: DF-305 (six `FRZ-EVOL` rows keep `SCOPED` labels) and DF-307 (the ENT-AUDIT-X closure preflight fails).

## After CLOSED

Deferred corrections keep their rows in [`ARCH_FREEZE_DEFERRED_FINDINGS.md`](ARCH_FREEZE_DEFERRED_FINDINGS.md) (among them DF-128, DF-297, DF-299, DF-300, DF-301, DF-302).

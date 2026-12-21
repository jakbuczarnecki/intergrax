# AFS-W7-04 VBN independent acceptance (PT-VBN) at M3

Source SHA: `026479a835588a281517cf302e390e6770b725bc`

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-04).

This record is dated 2026-12-21 and sits beside [`AFS_W7_04_PT_VBN_VERDICT_RECORD.md`](AFS_W7_04_PT_VBN_VERDICT_RECORD.md), which stays as the history for the superseded pin `4ca3faaa6c935424ecfb4ac027ae6222317cb412`. It states facts and evidence. It does not change a requirement, an acceptance criterion or a row status; FRZ-RPL-01 to FRZ-RPL-04 stay OPEN in the acceptance matrix and are not promoted here.

## Subject

M3 = `026479a835588a281517cf302e390e6770b725bc` (FCS). G2 = `a07699795568a1778e1e7a49528eaccc4d3ee721`. The dossier is [`AFS_W5_10_VBN_DOSSIER_FINAL.md`](../AFS_W5_10_VBN_DOSSIER_FINAL.md).

## Runs at M3

- pt_v03 (CI run 50854175555, conclusion success, head SHA = M3). The run checks out the exact SHA and runs all of `ebh_5`. Its JUnit set is archived locally and was read for this record:
  - `ebh_5.xml`: 248 tests, 0 failures, 0 errors, 0 skipped (`ebh_5.log`: "248 passed"); sha256 `fd818dfdfc5bfdc5004ad2e7655e2e1dd00f4bfa72ecb902acbbc152ee6a1d79`.
  - `ebh_5.collect.txt` sha256 `b7f45ab314c851ef611c586bd4cc27ac1f2ec43318c3b44dfe34f288d64d95d9`.
  - `harness_01.xml`: 134 tests; sha256 `1d9ecee3417cfa9c3bdee5f9cbfc3701a6cc1d60311f60b38ab63e90cec58204`.
  - `qualification_sha.txt` reads `026479a835588a281517cf302e390e6770b725bc`.
- ci full (CI run 50854742120, success, taken from the order; the gate-marked tests it selects were not separately run for this record).
- ENT-AUDIT FULL and FREEZE runs at M3 (artifacts `ent-audit-nightly-FULL`, `vbn_domains.v1.json` sha = M3).
- Semantic gates: `ENT_AUDIT_X_SEMANTIC` modules, 12 passed, 0 skipped, 95 deselected (local run `x_vbn`, exit 0).

The independent auditor wrote that the pt_v03 JUnit was not local to it; the digests above close that point.

## Operator rulings

OD-AF-26 R1 to R5: [`operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md`](../operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md). R1 SQLite single writer, R2 in-memory graph defaults, R3 `LLMProfile.lab()` limitation, R4 V-01 to V-04 limitations, R5 withdrawal of the extensibility promise for `application.composition_root` and `prodq.colocated_runtime_adapter_isinstance`.

## Independent verdict (published as given)

Full text: `AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT_M3.md` (5944 bytes, sha256 `0318be98d182600ad7aba189bdd17f5e380b850769316f6542bd6dcbb3fe1bb2`), copied verbatim.

| Section | Artefact | Verdict | Remaining |
|---|---|---|---|
| 2.1 | Vendor/backend dependency inventory | PASS (relies on pt_v03) | closed by this record and the dossier edit |
| 2.2 | Core hardcoding register | PASS | `lab()` fallback is not detected by the silent-fallback gate; not blocking, OD-AF-26 R3 |
| 2.3 | Cross-layer replaceability matrix | PASS (relies on pt_v03) | the overlay still marks the two INTERNAL rows promise=YES (`_ebh7_terminal_inventory_overlay.py:28-32`); R5 governs |
| 2.4 | Fixed substrate registry | PASS, ratified within the recorded scope: single-node, single writer, multi-instance outside the claim | none |
| 2.5 | Reachability / production-path proofs | PASS | none |
| 2.6 | Behavioral qualification | PASS (relies on pt_v03) | JUnit archived, digest above |
| 2.7 | Current-head rollup | PASS | none |

SQLite annex: PASS, scoped by OD-AF-26 (54 touchpoints; split 5 adapter, 24 fixed, 25 internal, 0 requiring a decision; VBN-SQLITE-EFFECTIVE 12 passed in both ENT-AUDIT runs). The PASS does not cover multi-process use or the unproven 14400 s soak. The 39 older rows were searched for `ADD COLUMN` only, not reviewed store by store.

> PT-VBN VERDICT: 7/7 PASS 026479a835588a281517cf302e390e6770b725bc

## Recorded gaps (non-blocking)

- VBN-SILENT-FALLBACK does not detect the `lab()` fallback (OD-AF-26 R3).
- The EBH-7 overlay marks the two INTERNAL rows promise=YES; R5 lives in the record.
- The 48 / 17 / 4 split of the 69 concerns was not recounted row by row by the auditor; it rests on the dossier and the closed-world inventory gates.
- Versioning of the older SQLite rows is not reviewed store by store. Additive `ALTER TABLE` migrations exist in older stores beyond the 15 rows of dossier section 3.2, for example `intergrax/runtime/long_running/store.py:128-256`.

## Documentation edits made by AFS-W7-05 after this verdict

- Dossier: the pins re-verified at M3 and G2, the sign block linked to this record, the five substrate cells "RATIFIED, scoped", the two formerly missing records cited as OD-AF-26 R1 and R2, and the "only row 9 migrates" statement limited to the 15 rows of section 3.2.

## Independent auditor

Added by AFS-W7-10 on 2026-12-21 at the coordinator's instruction; the facts below are the only ones stated here.

- Auditor: agent `a82d388d1645469e7`, type `igx-reviewer` (read-only, no shell), dispatched 2026-12-21T18:12:15Z.
- The dossier author is agent `a5535b56876d78d6c` and the author of this record is agent `ae55836ae472c901e`. The auditor wrote neither.

Comparison with other audit results by identifier: the PT-Q02 auditor (`audits/PT_Q02_W4_01_AUDIT_35fbfa7ff.md`) is agent `ab6965cbd4c4153ae`, a different agent. The ECAP-2C record names its auditor without an identifier, so distinctness from it is not shown here. W8-INDEP-CONFIRM has not run. This record does not claim Q2 as met and does not state the relation of the auditor to the executors of the audited runs.

Nothing further about the auditor is claimed here. No Operator ruling on its independence is recorded in this file.

## Acceptance

The independent auditor's final line is quoted above. This record states that line and the evidence for it; it sets no status.

**Independent VBN acceptance, AFS-W7-04 / N5, at M3 = `026479a835588a281517cf302e390e6770b725bc`: 7/7 PASS, and the SQLite annex PASS within the scope ruled in OD-AF-26.**

Paths below are relative to these roots:
- `W` = `D:/Projekty/_wt/intergrax/w7-m3final`
- `Q` = `W/docs/project/maintainers/qualification`
- `E` = `D:/Projekty/intergrax/.tmp/proof/w7-05/m3final-ci`

The VBN document is `Q/arch_freeze_program/AFS_W5_10_VBN_DOSSIER_FINAL.md`.

**What I could not check directly**
- **pt_v03:** its JUnit artifact is not local. For run 50854175555, success and headSha = M3 come from your brief; I did not open its cases. The workflow (`W/.github/workflows/unit-tests.yml:1604-1719`) checks out the exact SHA and runs all of `ebh_5`. It fails on an empty, skipped or failed set. Verdicts marked (†) rely on this run.
- **ci full:** run 50854742120 is also taken from the brief.
- **69-concern split:** I did not recount the 48 / 17 / 4 split row by row. It rests on the dossier plus the closed-world inventory gates.

| Section | Artefact | Verdict | Evidence | What is missing |
| --- | --- | --- | --- | --- |
| 2.1 | Vendor/backend dependency inventory | PASS (†) | `vbn_domains.v1.json` in FULL and FREEZE: sha = M3, 31 domains, 25 QUALIFIED and 6 NA_WITH_EVIDENCE (4, 10, 19, 20, 28, 30), 0 inventory errors. This matches the dossier and Annex D. ENT-A-VBN-01 and VBN-INVENTORY-DRIFT are green in both runs. The CONFIG-X = 54 gate is in `test_ebh_5_l2_integrity_gates.py` (VBN-SQLITE-EFFECTIVE, 12 passed). | P-1, D-IN-1 |
| 2.2 | Core hardcoding register | PASS | `test_ebh6_prohibited_unresolved_zero` ran in FULL and FREEZE through ENT-A-VBN-02 and VBN-CORE-HARDCODING (1 passed each). A4-018: Ollama SDK imports in product code exist only under `intergrax/llm_adapters/providers/`. Its gate test is marked `unit, gate`, so ci full selects it. D3-R019: the `LLMProfile.lab()` fallback is still in the code and is a recorded limitation (OD-AF-26 R3). | P-1. The silent-fallback gate does not detect `lab()`; this is not blocking, because R3 covers it. |
| 2.3 | Cross-layer replaceability matrix | PASS (†) | VBN-REPLACEABILITY-MATRIX: 8 passed in both runs. I counted 56 proof bindings, and the proof-integrity gate requires that number to equal the matrix rows. The promise is withdrawn for the 2 INTERNAL rows (OD-AF-26 R5). | P-1. Test data still marks those 2 rows promise=YES (`_ebh7_terminal_inventory_overlay.py:28-32`); R5 governs, so this is not blocking. |
| 2.4 | Fixed substrate registry | PASS | 5 scoped records are in the registry. The two formerly missing records are OD-AF-26 R1 (SQLite single writer) and R2 (in-memory graph defaults). Code agrees: `hosting/runner.py:166-179` uses the file guard except in MULTI_INSTANCE mode, and `graph_store_bootstrap.py:25-26` defaults to in-memory. **I ratify each substrate only within its recorded scope:** single-node, single writer, multi-instance outside the claim. | P-1, D-IN-2 |
| 2.5 | Reachability / production-path proofs | PASS | VBN-REACHABILITY: 86 passed in both runs. VBN-SHADOW-SELECTION and ENT-A-VBN-03: executed, exit 0, no findings. VBN-SILENT-FALLBACK: 4 passed in both runs. | P-1 |
| 2.6 | Behavioral qualification | PASS (†) | All 56 bindings name a test node: 48 qualified plus 8 promised but fixed or internal. The v2 and dual-slug modules ran in ENT-AUDIT. Most bindings point to `test_ebh_5_behavioral_package_c.py`, `test_ebh_5_behavioral_proofs.py` and `test_ebh_5_factory_rpl_one_pass.py`; I rely on pt_v03 for these. | P-1. Archive the pt_v03 JUnit with the record. |
| 2.7 | Current-head rollup | PASS | 12/12 semantic gates passed at M3 with 0 skipped (`D:/Projekty/intergrax/.tmp/session/w7/ev_m3/x_vbn.xml`). These tests skip unless `ENT_AUDIT_X_SEMANTIC=1`, so 0 skipped shows the variable was set. All VBN checks are green in FULL and FREEZE. | P-1, D-IN-1 |

**SQLite annex: PASS (scoped)**
- **Closed world:** the register has 54 touchpoints, and I found 54 connecting files under `intergrax/` at M3. The dossier's split is 5 adapter, 24 fixed, 25 internal and 0 requiring a decision. VBN-SQLITE-EFFECTIVE passed 12/12 in both runs.
- **Versioning:** by token search, the two governance stores and `sqlite_replay_store.py` still carry no version. OD-AF-26 R4 accepts V-01 to V-04 as limitations.
- **Older rows:** the dossier (l.131) leaves versioning of the 39 older rows to this item. I only searched them for `ADD COLUMN`; I did not review them store by store.
- **Multi-instance:** no guard is shown on every touchpoint, and R1 states that none is claimed. This PASS does not cover multi-process use or the unproven 14400 s soak.

**Open items (none changes a verdict)**
- **P-1:** publish an AFS-W7-04 verdict record for this M3. The existing `Q/arch_freeze_program/w7_records/AFS_W7_04_PT_VBN_VERDICT_RECORD.md` is for the superseded `4ca3faaa`. It must cite the pt_v03 run and its JUnit digest.
- **D-IN-1:** dossier l.11-12 still pin the old FCS `65f08e04` and G2 `bcb44529`.
  - Add after l.12: "Re-verified by AFS-W7-04 at M3 = FCS `026479a835588a281517cf302e390e6770b725bc`, G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`; see the verdict record."
  - At l.95, replace the OPEN sign-block text with a link to that record.
- **D-IN-2:** at dossier l.65-69, change "REQUIRED, OPEN (W7-04)" to "RATIFIED, scoped (AFS-W7-04 record)". At l.143, l.164 and l.174, cite OD-AF-26 R1 and R2 instead of "missing".
- **D-IN-3:** at dossier l.131, limit "only row 9 migrates" to the 15 rows of section 3.2. Older stores also run additive migrations, for example `intergrax/runtime/long_running/store.py:128-256`.

I found no T, C, D-OUT or O gaps. FRZ-RPL-01 to -04 remain OPEN in the acceptance matrix; this verdict does not promote them.

DONE: AFS-W7-04 VBN acceptance at M3 026479a8 is 7/7 PASS plus SQLite annex PASS (scoped by OD-AF-26); pt_v03 result taken from the brief, verdict record for this M3 still to be published
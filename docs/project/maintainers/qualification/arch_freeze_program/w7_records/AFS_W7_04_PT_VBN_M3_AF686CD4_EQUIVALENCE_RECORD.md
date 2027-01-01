# AFS-W7-04 PT-VBN at M3 af686cd4: 7/7 verdicts stand by equivalence

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-04; N5; section 1.8a rule 2).
Item: AFS-W7-03-P413. Date: 2026-12-29.

## Subject and source verdicts

- M3 = `af686cd497310f2133eae49caac86428a2a77546`. G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`.
- Source verdicts: 7/7 PASS given at `9d91c8120c` ([record](AFS_W7_04_PT_VBN_VERDICT_RECORD_9D91C812.md)) and held at `ef79ae447d20f71099aea0a045c25c93f777cbe8` by the PT-VBN auditor ([WP-C record, section PT-VBN](rows_m3_ef79ae44/WP_C_ROW_VERDICTS.md)). Their SHAs, artifacts and conclusions are unchanged.
- This record is the independent reviewer's equivalence confirmation from `ef79ae447d` to M3. It is not a new full audit of the seven artefacts.

## The inputs are not identical

`git diff --name-only ef79ae447d af686cd497 -- . ':!docs'` lists 84 files (tenant binding of tool handlers, host tenant gates, queue task index, their tests). Equivalence is therefore shown per input, and backed by runs on the M3 product tree.

## What is unchanged (`git diff ef79ae447d af686cd497`)

| Input | Result |
| --- | --- |
| `uv.lock`, `pyproject.toml` | unchanged |
| `tests/qualification/ebh_5`, `ebh_6`, `ebh_7`, `harness_01`, `ent_audit_x` (includes the inventory and register modules) | unchanged |
| `intergrax/platform/enterprise_audit`, `scripts/enterprise_audit` | unchanged |
| `EBH_5_*` and `EBH_6_*` documents read by those tests, `AFS_W5_10_VBN_DOSSIER_FINAL.md`, OD-AF-26 | unchanged |
| Third-party and `intergrax.integrations` imports, `lab`/`connect` calls, literal `provider`/`backend`/`vendor`/`slug` arguments in the 47 changed product Python files (`vendor_diff.log`) | two additions, none removed: `fastapi` in `host_tenant_refusal.py` (the web framework of the host layer, not a selectable backend) and `RelationalStoreExecutionAdapter` in `tools/providers/database/handlers.py` (an adapter over the `RelationalStore` contract, names no vendor) |
| SQLite | no changed line names a new SQLite connection or store; the changed lines matching `"celery"` are re-indented |

## Runs on the M3 product tree

| Ref | Run | Tested SHA | Result |
| --- | --- | --- | --- |
| R1 | ENT-AUDIT-X FULL, `52499075405` | M3 (exact) | 91/91 executed, 0 skipped, 0 findings; all 12 VBN checks exit 0; 31 domains: 25 QUALIFIED, 6 NA_WITH_EVIDENCE |
| R2 | `ci pt_v03`, `52268007694` | `6c0f71a0014a360bcf2464deeff20b237d054874` | `ebh_5` 248/0/0/0, `harness_01` 134/0/0/0 |

R2 binds by section 1.8a rule 2: `git diff --name-only 6c0f71a001 af686cd497 -- . ':!docs'` is empty, and no `EBH_*` document or the dossier differs between the two. Digests: `AFS_W7_04_AF686CD4_evidence/`.

## Verdicts at M3

| Section | Artefact | Verdict | Basis |
| --- | --- | --- | --- |
| 2.1 | Vendor/backend inventory | PASS, by equivalence | inventory module and documents unchanged; dependency comparison; R1 `ENT-A-VBN-01`, `VBN-INVENTORY-DRIFT` |
| 2.2 | Core hardcoding register | PASS, by equivalence | register unchanged; no new literal selection; R1 `VBN-CORE-HARDCODING`, `ENT-A-VBN-02` |
| 2.3 | Replaceability matrix | PASS, by equivalence | matrix unchanged; R1 `VBN-REPLACEABILITY-MATRIX` |
| 2.4 | Fixed substrate registry | PASS (scoped), by equivalence | registry and OD-AF-26 R1, R2, R5 unchanged |
| 2.5 | Reachability proofs | PASS, by equivalence | R1 `VBN-REACHABILITY` (86 passed); R2 |
| 2.6 | Behavioral qualification | PASS, by equivalence | R2 |
| 2.7 | Current-head rollup | PASS, by equivalence | R1 |

SQLite annex: PASS (scoped, OD-AF-26 R1, R4), by equivalence; R1 `VBN-SQLITE-EFFECTIVE` (12 passed).

**PT-VBN: 7/7 PASS stands at `af686cd497310f2133eae49caac86428a2a77546`.**

## Limits

- Kept from the source verdicts: the hardcoding PASS covers the register and its rulings, not the absence of unregistered silent fallbacks (OD-AF-26 R3); multi-process and multi-instance SQLite use is outside the claim; the cause of the L3-R8 cross-process error is not established.
  - Correction note (2027-01-01, AFS-W8-04-P472): the cite "OD-AF-26 R3" in the line above is too wide. R3 covers the `LLMProfile.lab()` fallback only (DF-055; [third L499 check](AFS_W7_22_L499_CHECK_THIRD_VERDICT_M3.md), row "R3 scope"). The wider limit is a declared residual by [OD-AF-119](../operator_decisions/OD-AF-119-W8-02-BUNDLE-INDEPENDENCE-AND-RESIDUALS-AF686CD4-2026-12-31.md) point 3. The verdicts of this record are unchanged.
- The local semantic wrapper matrix (`ENT_AUDIT_X_SEMANTIC`) was not run. No FREEZE-mode audit exists at M3 (see [the ECAP record](AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md), NOT ESTABLISHED). The seven-item acceptance text does not require it; the dependency on AFS-W7-03 is soft.
  - Correction note (2026-12-31, AFS-W7-22-P457): the statement "No FREEZE-mode audit exists at M3 (... NOT ESTABLISHED)" above is stale. The ECAP record, section dated 2026-12-30 (:59-76), records the FREEZE run `52692153793` at M3 and AFS-W7-03 acceptance MET. The verdicts of this record are unchanged.
- The dependency comparison covers imports, those two call names and those four keyword names; it does not prove the absence of every form of vendor coupling.
- Q2: the reviewer produced none of the audited artefacts and did not author the source verdicts. The source records name their auditor by role, not by a comparable identifier in every case, so distinctness from the other three audit results rests on the separate commissioning. The specification names no Operator recognition for this item.
- No row status, FRZ promotion, N5 acceptance, ENTRY or CLOSED is claimed.

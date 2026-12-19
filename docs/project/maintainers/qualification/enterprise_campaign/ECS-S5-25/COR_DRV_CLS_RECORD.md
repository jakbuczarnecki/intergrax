# ECS-S5-25 (WB11): COR, DRV and CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (block ECS-S5-15 .. ECS-S5-26, row ECS-S5-25).
Inputs: `DISPOSITION_RECORD.md` (DIS, producer rows are not rewritten), `V_AUD_INDEPENDENT_VERIFICATION.md` (AUD, `CONFIRMED_SCOPED`, bound to run revision `ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d`). `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py` and `../_s5_probe_lib.py` are not edited; their sha256 still equal `PREREGISTRATION.sha256`.

## 1. COR (correction)

### 1.1 Corrected defects (oracle defects, tests only)

| Defect | Where | Correction | Negative test (red first, then green) |
|---|---|---|---|
| A6-007 probe passed an empty manifest id set (vacuous: every product path is unmapped) | preregistered `probes.py:30-36` (not edited) | `tests/qualification/enterprise_campaign/s5_25/_corrected_probes.py::a6_007_corrected` takes the real manifest ids and raises `ValueError` on an empty set | `test_a6_007_empty_manifest_id_set_is_rejected`; plus `test_a6_007_real_manifest_ids_new_package_is_default_denied` (`intergrax/`, `agents/`: `REFUTED_DEFAULT_DENY`) and `test_a6_007_probe_discriminates_a_mapped_path` (a covered path is not unmapped) |
| A2-051 oracle matched known-red files by file name, so `REGISTER_PRESENT` was a false positive | preregistered `probes.py:161` (not edited) | `a2_051_corrected` returns `REGISTER_PRESENT_PENDING_AUD` only when a register text names `COMPAT-X-R2-P0-R2` | `test_a2_051_register_named_by_file_only_is_not_register_present`, `test_a2_051_real_tree_has_no_register_naming_r2_p0_r2` |

Red run before the fix (guard absent, `register_texts` non-empty used as the verdict): `uv run pytest tests/qualification/enterprise_campaign/s5_25 -q --tb=line` -> 3 failed, 4 passed (`DID NOT RAISE ValueError`; two `REGISTER_PRESENT_PENDING_AUD != RED_BASIS_UNRECORDED_GREEN_AT_REV`). After the fix: 7 passed. No product code is changed.

### 1.2 Disposition corrections (appended rows; producer rows unchanged)

| Finding | Producer label | Corrected disposition |
|---|---|---|
| A1-012 | `REFUTED_AT_REV` | `ACCEPTED_SCOPED_LIMITATION` (AUD `CONFIRMED_SCOPED`): the gate is green, but the finding is about breadth (R5 closure rests on one gate; `tests/qualification/compat_x` has 20 test files, PT25 ran 4). Accepting the limitation is Operator item D-2; not decided here. |
| A1-015 | `REFUTED_AT_REV` | `CONFIRMED_SCOPED`: an in-tree replay exists for P0 and the two P2/P3 gate files. The 438 count is not reproduced (PT25 P0 = 135 tests, `prod_q` collects 468). Blocker: an owner statement of which files made up 438, or a full-directory run (Operator-mode). Owner: PROD-Q stage owner. |
| A2-051 | `REGISTER_PRESENT_PENDING_AUD` | `RED_BASIS_UNRECORDED_GREEN_AT_REV`, `EXACT_BLOCKER`. No register document names `COMPAT-X-R2-P0-R2` (corrected oracle, section 1.1). Owner: QUAL-X (debt entry `EDER-F-0080`). Missing input: the original selection command and a per-failure mapping (fix, waiver or still-red) of the 47. The entry is NOT added to the known-red register here: that register belongs to ECS-S5-38 and PR #1516. |

### 1.3 Findings not corrected here (owner and exact blocker)

| Finding | Why no correction | Owner and missing input |
|---|---|---|
| A7-037 | whether reasoned markers need register rows is an owner decision; reasonless count is 0 | EBH-7 skip-register owner: decision plus a run-time skip inventory mapped to dispositions |
| A1-008 | the 12 roadmap-linked FRZ rows are not mapped to the 8 stage ids; the matrix uses family keys | ARCH-FREEZE acceptance-matrix owner: owner mapping |
| A7-003 | `DG-001`, `DG-002`, `OPEN-BP-01` are absent from the reconciliation; including or excluding them is an inventory judgement (evidence gap, not a product defect) | ARCH-FREEZE owner: closed-world inventory or evidence-backed exclusion |
| A7-007 | pins stale; re-derivation of the PROHIBITED and duplicate registers is not run here | EBH-6 hardcoding and DUP-X register owners: re-derivation at a current revision |
| A2-023 | independent replay supplied by AUD; closure-record audit and full P0 scope remain | PROD-Q stage owner (scope list); the Operator designates the independent reviewer if needed |
| A2-024 | `REFUTED` at `ce8b857c1` only; re-confirmed at the DRV head (section 3) | none open; limit: 2 platform skips |
| A6-007 | `REFUTED`, scoped to `intergrax/` and `agents/`; `applications/` maps to narrow ENT-A checks by design (documented residual) | none open |

## 2. Final disposition per finding

| Finding | Final disposition |
|---|---|
| EQOA-A6-007 | `REFUTED` (scope `intergrax/`, `agents/`); probe defect corrected with negative test |
| EQOA-A7-037 | `CONFIRMED_SCOPED`; exact blocker, EBH-7 skip-register owner |
| EQOA-A1-008 | `CONFIRMED_SCOPED`; exact blocker, ARCH-FREEZE matrix owner |
| EQOA-A1-012 | `CONFIRMED_SCOPED` / accepted scoped limitation, Operator D-2 |
| EQOA-A1-015 | `CONFIRMED_SCOPED`; blocker, PROD-Q stage owner |
| EQOA-A2-023 | `CONFIRMED_SCOPED`; replay supplied, closure-record audit open, PROD-Q owner |
| EQOA-A2-024 | `REFUTED` at `ce8b857c1` and re-confirmed green at the DRV head |
| EQOA-A2-051 | `CONFIRMED_SCOPED`, `EXACT_BLOCKER`, owner QUAL-X; oracle corrected |
| EQOA-A7-003 | `CONFIRMED`; exact blocker, ARCH-FREEZE owner |
| EQOA-A7-007 | `CONFIRMED_SCOPED`; exact blocker, EBH-6 / DUP-X owners |

## 3. DRV (re-run at current origin/development)

Revision `1e7aa7a1d28aee4dd02b807c844fcf30aa52d037`. Targeted, one `uv run pytest <file> -q --tb=line` per file, no xdist; logs under `.tmp/proof/ECS-S5-25/drv/`. Exit codes were captured per file.

| AUD DRV item | File | Exit | Result |
|---|---|---|---|
| 1 P0 | `test_prod_q_p0_current_head.py` | 0 | 7 passed |
| 1 P0 | `test_prod_q_p0_factory_ast_evidence.py` | 0 | 20 passed |
| 1 P0 | `test_prod_q_p0_fast.py` | 0 | 7 passed |
| 1 P0 | `test_prod_q_p0_integrity.py` | 0 | 35 passed, 2 skipped |
| 1 P0 | `test_prod_q_p0_r1_r1_r1_gate.py` | 0 | 4 passed |
| 1 P0 | `test_prod_q_p0_r1_r1_r1_r1_gate.py` | 0 | 19 passed |
| 1 P0 | `test_prod_q_p0_r1_r1_r1_r1_r1_gate.py` | 0 | 23 passed |
| 1 P0 | `test_prod_q_p0_r1_r1_r1_r1_r1_r1_gate.py` | 0 | 18 passed |
| 2 P23 | `test_prod_q_p2_r2_research_hosting_strict_reachability.py` | 0 | 9 passed |
| 2 P23 | `test_prod_q_r1_r7_q_p3_integration_gate.py` | 0 | 1 passed |
| 3 R2 | `test_compat_x_inventory_gates.py` | 0 | 35 passed |
| 3 R2 | `test_compat_x_persisted_r2_final_gates.py` | 0 | 14 passed |
| 4 R5 + seal store | `test_prod_q_r1_durable_seal_store.py` | 0 | 14 passed |
| 4 R5 | `test_compat_x_deprecation_r5_p0_gates.py` | 0 | 37 passed (994.98 s) |
| 4 R5 | `test_compat_x_deprecation_r5_shim_reconciliation_pure.py` | 0 | 5 passed |
| 5 DUP | `test_ebh_7_w4_gov_dup_gates.py` | 0 | 2 passed |
| 6 A6-007 | `test_wd_changed_since_default_deny.py` | 0 | 19 passed |
| COR | `tests/qualification/enterprise_campaign/s5_25` | 0 | 7 passed |

P0 total 133 passed, 2 skipped (matches the run revision; the skips are the Windows/POSIX process-group tests, not the inventory). P23 total 10, R2 total 49 (as at the run revision, with R2 files re-run after the `store.py` and `postgresql_task_checkpoint_store.py` drift).

Static probe (`probes.py`, exit 0, `.tmp/proof/ECS-S5-25/drv/static_results.json`, head `1e7aa7a1d`): A7-037 `CONFIRMED` (150 markers, 121 files, 118 outside the register, 0 reasonless); A1-008 `CONFIRMED_NOT_TRACEABLE` (0 of 8 stages); A7-003 `CONFIRMED_INVENTORY_GAP` (3 of 3 missing); A7-007 `CONFIRMED_PINS_STALE` (1262, 1257, 1257: unchanged, the 7 drift files were already in the pin deltas); A6-007 `REFUTED_DEFAULT_DENY` (vacuous, see 1.1; the corrected probe is the evidence); A2-051 `REGISTER_PRESENT` (false positive, see 1.1). The `a7_007` pin check was re-run; the product drift since the run is the 7 files named in AUD section 5 (`git diff --stat ce8b857c1 HEAD -- intergrax agents applications`: 7 files, +300/-16).

## 4. Eight-stage table

| Stage | Record | State |
|---|---|---|
| DES | `PREREGISTRATION.md`, `.sha256`, `probes.py` at `ce8b857c1` | done |
| EXE | `evidence/` | done |
| EVD | `EVIDENCE.md` | done |
| DIS | `DISPOSITION_RECORD.md` | done |
| AUD | `V_AUD_INDEPENDENT_VERIFICATION.md` (#1525) | done, `CONFIRMED_SCOPED` at `ce8b857c1` |
| COR | section 1 | done |
| DRV | section 3 | done |
| CLS | this record | done |

## 5. Acceptance statement

| Criterion | Result |
|---|---|
| All eight stages recorded | met (section 4) |
| Preregistration hash predates the run | met: the three hashes equal `PREREGISTRATION.sha256` (re-checked here); DES commit `ce8b857c1` precedes the run start by 40 s (AUD section 1); not notarised independently |
| Every routed finding has a disposition or an exact blocker | met (section 2) |
| Independent verdict bound to the run revision | met (`CONFIRMED_SCOPED` at `ce8b857c1`) |
| Negative tests for each corrected defect | met (A6-007 empty-id guard, A2-051 content oracle; red then green, section 1.1). No product defect was confirmed, so no product code changed |

Acceptance of ECS-S5-25 is met in the scoped sense of the AUD verdict. Limits: (a) 7 of the 10 findings keep owner blockers (A7-037, A1-008, A7-003, A7-007, A2-023, A2-051, A1-015); (b) A1-012 limitation is an Operator item (D-2); (c) the 47 COMPAT-X-R2-P0-R2 failures are not re-run and the entry is not added to the known-red register (ECS-S5-38 / PR #1516); (d) Windows run: 2 process-group tests skipped, POSIX not reproduced; (e) the full `prod_q` (468) and `compat_x` suites were not run (Operator-mode); (f) DRV is one run at one head, not notarised.

## 6. Files changed

`DISPOSITION_RECORD.md` (pending stage rows), this file, `tests/qualification/enterprise_campaign/s5_25/` (`__init__.py`, `_corrected_probes.py`, `test_ecs_s5_25_corrected_probes.py`).

# ECS-S5-26 (WB12) V-AUD independent verification

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15..26, ECS-S5-26 = WB12, stage AUD)
Findings: EQOA-A3-019, A4-039, A4-047, A5-010, A8-020, A2-031. The auditor did not produce the dossier.

## Overall verdict

**CONFIRMED_SCOPED**, bound to run revision `48aaf49c113a80c5b688aac13507859d0c13ed96`.

Proven: the producer's observations reproduce exactly (49 passed, 1 skipped; `static_results.json` byte-identical, sha256 `cbe86d79...`). Not proven: several producer dispositions claim more than the probes establish (A4-039 "defect", A8-020 "5 of 6 receipts without tenant", A2-031 "text drift", A4-047 "12 groups"). No finding is refuted outright; one preregistered heuristic (A8-020 receipt tenant) gives a false positive.

## 1. Preregistration and ordering

- `sha256sum -c PREREGISTRATION.sha256` (run in `enterprise_campaign/` at `48aaf49c1`): `ECS-S5-26/PREREGISTRATION.md`, `ECS-S5-26/probes.py`, `_s5_probe_lib.py` all OK. `PREREGISTRATION.md` sha256 = `a6a99dbaac6bac9e5cdb82af62d0e14a58216d84d47bc1d41f945d356f9366c0`, equal to the `.sha256` file.
- DES commit `48aaf49c1` committer time 2026-12-10T18:32:38Z. Recorded run: command 1 start 18:33:00Z, end 18:34:14Z; command 2 start 18:34:14Z, end 18:34:44Z; junit testsuite timestamp 19:33:03+01:00. The run starts 22 s after the DES commit and its HEAD equals the DES commit. Ordering holds. Limit: timestamps are author-controlled and the push time of the DES commit is not recorded, so it cannot be verified locally.
- Interrupted-EXE claim: not verifiable and not material. No file in the dossier mentions an interruption (`EVIDENCE.md` says only "the run is the one started after that push"). The reused evidence is complete: both preregistered commands (PT26, ST26) have a log, exit code 0, start and end time and a digest in `manifest.json`; the digests of cmd1.log, cmd2.log, junit.xml and static_results.json recompute to the manifest values; junit has 50 testcases (49 passed, 1 skipped, 0 failures, 0 errors) over all 8 preregistered files; `static_results.json` has one record for each of the 6 findings. Nothing is partial. Traceability gap: `manifest.json` has no recorded digest of its own.
- The disclosed deviation (origin/development moved; 6 files differ from the run tree) touches no probed surface.

## 2. Re-run at `48aaf49c1` (detached worktree `D:/Projekty/_wt/intergrax/aud-s5-26-rev`)

| Probe | Result | Recorded | Match |
|---|---|---|---|
| PT26 (8 files, one invocation, no `-n`, `-q --tb=line`) | exit 0, 49 passed, 1 skipped (187.75 s) | 49 passed, 1 skipped (69.25 s) | yes; the skip is `test_ent_a_ent_a_dup_01.py:13` (`ENT_AUDIT_X_SEMANTIC=1` required), reproduced |
| ST26 (`probes.py`) | exit 0; output sha256 `cbe86d792320fe7824de7306e6209fe1d03ac02e2905734b39dfc05962814c67` | same | byte-identical |

Neither side ran the DUP semantic matrix (Operator-mode flag), so DUP-X semantic freedom is unexamined, as the producer states.

## 3. Per-finding verdicts

| Finding | Producer disposition | Audit verdict | Proven (file:line) | Not proven; exact missing evidence |
|---|---|---|---|---|
| EQOA-A3-019 | CONFIRMED_EVIDENCE_GAP | CONFIRMED_SCOPED | 47 `FRZ-(EXE/GOV/CTL/REC/HRN)-nn` PASS rows in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`; 19 have `—` in the evidence-SHA column (e.g. FRZ-EXE-03, line 46); 28 have a bound SHA with product commits since it (e.g. FRZ-EXE-01 `e2d7a40b`, line 44). No row is both bound and current. | That any row is now wrong: commits since a SHA may not touch the row's surface. Missing: a per-row replay or revalidation at a current SHA for the 47 rows. The dossier names no blocker owner here. Needed: owner (ARCH-FREEZE evidence reconciliation, per the matrix OPEN-row tags) and input (replay at a pinned SHA). |
| EQOA-A4-039 | CONFIRMED_DEFECT + G-DEF blocker | CONFIRMED_SCOPED (downgrade: proven name collision, defect unproven) | `ProofReceipt` at `intergrax/contracts/execution_evidence/receipt.py:26` and `intergrax/proofs/receipts/contracts.py:30`; `ProofReceiptStore` at `intergrax/proofs/receipts/store.py:19` (class) and `applications/governed_contractor_application/host/stores.py:83` (a `Protocol`). The models share no fields (schemas `execution_evidence.proof_receipt.v1` vs `intergrax.proof_receipt.v1`). PRC: 6 passed. | `receipt.py:29-30` documents the two as deliberately distinct, and `stores.py:83-89` is a port over the execution-evidence receipt, not a second store implementation. No mis-import, shadowing or runtime confusion is shown, so "defect" is unproven. Missing: a caller-level collision proof, or the owner decision. The G-DEF blocker is correctly named: input = receipt-model owner decision; owner = Operator via execution-evidence / PROD-Q owners. |
| EQOA-A4-047 | CONFIRMED_EVIDENCE_GAP + G-DEC blocker | CONFIRMED_SCOPED | 15 git-tracked scenario-named `.py` modules under `intergrax/`, `scripts/`, `applications/`; no file matching `scenario[_-]?readiness` in `docs/project/architecture/`. | "12 groups" is an artifact of grouping by the first three path components (several groups are single files, e.g. `scripts/proof/scenario_lifecycle.py`); scenario-named modules are not shown to be competing contracts. The owner-document search is by file name only. `docs/project/architecture/` holds `E2E_SCENARIO_FRAMEWORK_AUDIT.md`, `ERL_QUAL_004_SCENARIO_QUALITY_GATE.md` and `SCENARIO_1_P0_B_D1_AUTHORITATIVE_DECISION_RESULT_EXPOSURE.md`, none read by the producer. Missing: a content read of those documents for an owner declaration and a list of the scenario-facing contract types. G-DEC blocker correctly named: input = scenario contract owner decision; owner = Operator / architecture owner. |
| EQOA-A5-010 | CONFIRMED_EVIDENCE_GAP + owner-judgement blocker | CONFIRMED_SCOPED | 168 product modules added since `a7d83925`; 3 public class names defined in an added module and elsewhere: `GraphEdge`, `GraphNode` (`intergrax/contracts/application_graph_topology.py` vs `intergrax/rag/graph/contracts/graph_store.py`), `PromotionStage` (`intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py` vs `intergrax/runtime/architecture/agent_promotion.py`). DUP gates: 27 passed. | A shared class name is not a duplicate mechanism; the probe compares names only. The semantic matrix was skipped. Missing: DUP-X owner judgement per candidate and a run of the semantic matrix (`ENT_AUDIT_X_SEMANTIC=1`, Operator-mode). Blocker names owner (DUP-X) and input (per-candidate judgement). |
| EQOA-A8-020 | CONFIRMED_EVIDENCE_GAP + G-DEC blocker | CONFIRMED_SCOPED (two of three sub-claims weaker than recorded) | Both LCI adapters take a trusted tenant parameter `bound_tenant_id`: `intergrax/compat/langchain/documents.py:193`, `intergrax/rag/document_loaders/compat/legacy_runtime_document.py:39` (that sub-claim is refuted). 0 mentions of `LANGCHAIN_INDEPENDENCE` or `LCI trusted` in the roadmap, FRZ matrix and FRZ checklist. | Of the 5 "receipt classes without a tenant field", only `CompressionReceipt` (`intergrax/runtime/token_optimization/receipts.py:52`) is a receipt record; the rest are `CompressionReceiptRef` (`contracts.py:316`), `ContextPackingReceiptMetadata` (`contracts.py:541`), a `StrEnum` (`receipts.py:34`) and a result type (`receipts.py:43`). `CompressionReceipt.attribution` is a `TokenOptimizationAttribution` with an optional `tenant_id` (`contracts.py:109`), so the direct-field AST check is a false positive; whether tenant must be required and enforced is the real, unexamined question. "Untracked" holds only for the three probed documents; `docs/project/capabilities/{architecture,plan}/LANGCHAIN_INDEPENDENCE*.md` exist and were not examined. Missing: the receipt identity / required-tenant decision (G-DEC) and a tracking check over the capabilities documents. Blocker names input (receipt identity decision) and owner (Operator / Token Optimization owner). |
| EQOA-A2-031 | CONFIRMED_DOC_DRIFT | CONFIRMED_SCOPED (text present; drift unproven) | `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` lines 542, 618, 679 still say "NPSC-4.2 allowlist FAIL remains excluded only from DUP-X scope" (dated 2026-10-29, an acceptance-time record). NPSC group: 16 passed. | The NPSC test file states its purpose as "NPSC-4.2 exclusion drift detection (does not modify NPSC allowlist)" (`test_dup_x_npsc_boundary_gates.py:3`): a green run shows the exclusion is unchanged, not that NPSC-4.2 now passes. "Gate green, text stale" is therefore not established. Missing: the current NPSC-4.2 allowlist result (the checker's own output) compared with the roadmap statement. No blocker needed; COR is a documentation record only after that comparison. |

Blocker check: A4-039, A4-047, A5-010 and A8-020 each name a missing input and an owner. A3-019 and A2-031 name no owner; the owner and input for A3-019 are stated above.

## 4. Drift check (run revision vs `origin/development` at `9279d2474`)

`git diff --stat 48aaf49c1 origin/development` over `intergrax agents applications tests scripts`, the roadmap, the FRZ matrix, the FRZ checklist and `docs/project/architecture`: 11 files, no added product modules.

- Product: `intergrax/providers/llm_guardrail/_factory.py`, `intergrax/runtime/long_running/{postgresql_task_checkpoint_store,scheduler,store,uncertain_reconciler,uncertain_store_support,wiring}.py`.
- Tests: `test_afs_w3_05_selector_fail_closed_matrix.py`, `test_global_settings_env_override.py`, `test_rw_recovery_started_marker.py`, `test_rw_recovery_uncertain_wiring.py`.
- Unchanged since the run: FRZ matrix, FRZ checklist, roadmap, `docs/project/architecture/` and every file named in the A4-039, A4-047, A8-020 and A2-031 observations.

### DRV re-run list

1. `tests/qualification/dup_x/test_dup_x_closed_world_integrity.py` and `tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py`: whole-tree scans; any changed product file can move them.
2. `ST26.a3_019`: the count of product commits since each bound SHA grows with every product commit (labels can only stay stale).
3. `ST26.a5_010`: class definitions in the changed product files may alter the collision set (the added-module count is unchanged).
4. Low risk, optional: the remaining PT26 files (`test_proof_receipts_contract.py`, `test_p6r_trace_alias_callers.py`, the NPSC files); the diff does not touch their targets.

Not required for DRV: `ST26.a4_039`, `a4_047`, `a8_020`, `a2_031` (inputs unchanged). Each re-run follows the preregistered commands, once, targeted, no `-n`.

## 5. Limits

Timestamps are author-controlled. The re-run used `uv run` in a fresh detached worktree. No product code, preregistration or producer record was changed except the AUD pointer row in `DISPOSITION_RECORD.md`.

# ECS-S5-26 (WB12): COR, DRV and CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-26 (WB12). Stages: COR, DRV, CLS (DES, EXE, EVD, DIS and AUD are recorded in the sibling files).
Inputs: `PREREGISTRATION.md` (sha256 `a6a99dbaac6bac9e5cdb82af62d0e14a58216d84d47bc1d41f945d356f9366c0`, unchanged), `DISPOSITION_RECORD.md` (producer rows, not edited), `V_AUD_INDEPENDENT_VERIFICATION.md` (CONFIRMED_SCOPED, bound to run revision `48aaf49c113a80c5b688aac13507859d0c13ed96`).
This record only appends. It makes no product change and decides no Operator question.

## 1. COR: corrections block

The producer rows in `DISPOSITION_RECORD.md` stay as written. Where an audit correction narrows a row, this block is the final wording.

| Finding | Producer row | Correction carried (audit section 3) | Final scope and wording |
|---|---|---|---|
| EQOA-A3-019 | `CONFIRMED_EVIDENCE_GAP`, no owner | Owner and input were missing. | 47 PASS rows in the FRZ acceptance matrix: 19 have no bound SHA, 28 have a bound SHA with product commits since it. No row is shown wrong; none is shown current. Evidence gap only. |
| EQOA-A4-039 | `CONFIRMED_DEFECT` + G-DEF blocker | Downgrade: a proven name collision, not a proven defect. `intergrax/contracts/execution_evidence/receipt.py:29-30` documents the two `ProofReceipt` models as distinct (schemas `execution_evidence.proof_receipt.v1` and `intergrax.proof_receipt.v1`); the second `ProofReceiptStore` (`applications/governed_contractor_application/host/stores.py:83`) is a `Protocol` port, not a second store implementation. `PRC`: 6 passed. | Name collision (G-DEF). No mis-import, shadowing or runtime confusion is shown. The word "defect" is withdrawn. |
| EQOA-A4-047 | `CONFIRMED_EVIDENCE_GAP` ("12 groups") + G-DEC blocker | "12 groups" is an artifact of grouping by the first three path components (several groups are single files). | 15 git-tracked scenario-named modules; no file named `*scenario*readiness*` in `docs/project/architecture/`. Scenario-named modules are not shown to be competing contracts. The three architecture documents the audit listed (`E2E_SCENARIO_FRAMEWORK_AUDIT.md`, `ERL_QUAL_004_SCENARIO_QUALITY_GATE.md`, `SCENARIO_1_P0_B_D1_AUTHORITATIVE_DECISION_RESULT_EXPOSURE.md`) were scanned in COR for ownership wording only (head and the word "owner"); none declares a scenario-contract owner. That is a keyword scan, not a full content read. |
| EQOA-A5-010 | `CONFIRMED_EVIDENCE_GAP` + owner-judgement blocker | A shared class name is not a duplicate mechanism; the probe compares names only; the DUP semantic matrix was skipped. | 168 product modules added since `a7d83925`; three candidate names (`GraphEdge`, `GraphNode`, `PromotionStage`) for DUP-X owner judgement. Candidates, not duplicates. |
| EQOA-A8-020 | `CONFIRMED_EVIDENCE_GAP` ("5 of 6 receipts without tenant") + G-DEC blocker | Mostly a false positive. Only `CompressionReceipt` (`intergrax/runtime/token_optimization/receipts.py:52`) is a receipt record, and its `attribution` (`TokenOptimizationAttribution`, `contracts.py:109`) carries an optional `tenant_id`. The other four listed classes are `CompressionReceiptRef`, `ContextPackingReceiptMetadata`, a `StrEnum` and a result type. The LCI trusted-tenant sub-claim is refuted (`bound_tenant_id` in both adapters: `intergrax/compat/langchain/documents.py:193`, `intergrax/rag/document_loaders/compat/legacy_runtime_document.py:39`). "Untracked" held only for the three probed documents; `docs/project/capabilities/plan/LANGCHAIN_INDEPENDENCE.md` and its architecture counterpart exist. | The tenant-field count is withdrawn. The LCI trusted-tenant part is implemented. Remaining open question: whether `tenant_id` must be required and enforced on `CompressionReceipt`, and whether the Protocol-v2 remediation item is tracked in the capabilities plan (existence of the plan was seen in COR; its content was not checked against that item). |
| EQOA-A2-031 | `CONFIRMED_DOC_DRIFT`, no owner | Stale text is not proven. `test_dup_x_npsc_boundary_gates.py:3` states its purpose as exclusion drift detection ("does not modify NPSC allowlist"). | `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` lines 542, 618, 679 say "global NPSC allowlist FAIL retained" (acceptance-time record, 2026-10-29, DUP-X scope exclusion only). A green NPSC group (16 passed) shows the exclusion is unchanged. It does not show that NPSC-4.2 now passes. The drift label is withdrawn. |

### 1b. Defects corrected in WB12

None. COR found no real defect: the only producer row labelled `CONFIRMED_DEFECT` (A4-039) is withdrawn to a name collision, and the other five are evidence gaps or open questions. No product or test change was made, so **no negative test is due**.

### 1c. Blockers: exact missing input and owner role

Operator-level decisions are named, not taken.

| Finding | Exact missing input | Owner role | Operator decision needed |
|---|---|---|---|
| A3-019 | A per-row replay or revalidation of the 47 PASS rows (FRZ-EXE/GOV/CTL/REC/HRN) at one pinned current SHA, with the evidence-SHA column filled for the 19 unbound rows. | ARCH-FREEZE evidence reconciliation owner (the owner tagged on the matrix OPEN rows). | No. |
| A4-039 (stays open, low severity) | Either a caller-level proof that one `ProofReceipt` or `ProofReceiptStore` name is confused with the other, or the receipt-model owner decision on whether the duplicate names stay. | Execution-evidence owner, with the PROD-Q owner. | Yes if the names are to be changed (reserved design decision). Not needed while the two models stay documented as distinct. |
| A4-047 | The scenario-contract owner declaration, and a list of the scenario-facing contract types (classes, not module names) that the owner governs. | Architecture owner for scenario contracts. | Yes (G-DEC): who is the owner. |
| A5-010 | Owner judgement (duplicate or distinct) for `GraphEdge`, `GraphNode`, `PromotionStage`, and a run of the DUP semantic matrix (`ENT_AUDIT_X_SEMANTIC=1`). | DUP-X owner. | The matrix run is Operator-mode (heavy-test flag set by the Operator). |
| A8-020 | Decision whether `tenant_id` is required on the Token Optimization receipt attribution, and a tracking check of the capabilities LANGCHAIN_INDEPENDENCE plan for the Protocol-v2 remediation item. | Token Optimization owner (tenant requirement); LCI plan owner (tracking). | Yes (G-DEC): receipt identity and required-tenant rule. |
| A2-031 | The current result of the global NPSC-4.2 allowlist test named in `DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md` (it recorded 26 passed, 1 failed), run at one pinned SHA and compared with roadmap lines 542, 618, 679. After that comparison, the lines are either left as the acceptance-time record or annotated. | DUP-X owner (NPSC exclusion record). | No. |

## 2. DRV: re-run at current `origin/development`

Revision: `3dcc92246b65297677a344e031f88b5c46322008` (worktree, branch from `origin/development`). Run window 2026-12-10T18:52Z to 18:55Z. Commands are the preregistered ones, once, one file per invocation, no `-n`; output paths moved to `.tmp/proof/ECS-S5-26/drv/` and copied to `evidence/drv/` (`SHA256SUMS`).

Diff of the run revision to this revision over product, test, roadmap and architecture paths: 11 files, no added product module, no change to the FRZ matrix, FRZ checklist, roadmap or `docs/project/architecture/`. Product: `intergrax/integrations/providers/llm_guardrail/_factory.py` and six files in `intergrax/runtime/long_running/` (`postgresql_task_checkpoint_store`, `scheduler`, `store`, `uncertain_reconciler`, `uncertain_store_support`, `wiring`). Tests: four files. These are the seven product files the audit named.

| DRV item | Command (preregistered form) | Result | Recorded at `48aaf49c1` | Change |
|---|---|---|---|---|
| `closed_world_integrity` | `uv run pytest tests/qualification/dup_x/test_dup_x_closed_world_integrity.py -q --tb=line --junitxml=...` | exit 0, 8 passed, 0 failed (119 s) | green in PT26 | none |
| `wave_b_authority_gates` | `uv run pytest tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py -q --tb=line --junitxml=...` | exit 0, 5 passed, 0 failed (1.9 s) | green in PT26 | none |
| `ST26.a3_019` | `uv run python .../ECS-S5-26/probes.py <out>.json` (whole probe; the item is its `EQOA-A3-019` record) | `CONFIRMED_STALE_OR_UNBOUND_ROW_EVIDENCE`: 47 PASS rows, 19 unbound, 28 behind the product head, 7 distinct bound SHAs | 47 / 19 / 28 | none (labels can only stay stale) |
| `ST26.a5_010` | same ST26 run, `EQOA-A5-010` record | `CONFIRMED_CANDIDATE_DUPLICATES`: 168 added modules, 3 colliding names (`GraphEdge`, `GraphNode`, `PromotionStage`, same file pairs) | 168 / 3 | none |

The same ST26 run also re-emitted the other four records unchanged in substance (A4-039 two definitions each, A4-047 15 modules, A8-020 `trusted_tenant_param_in_both` true, A2-031 three FAIL text lines). `static_results.json` differs from the run-revision file only in its `head` field.

Not re-run (audit: low risk, optional): the PRC, NPSC and `p6r` files; the diff does not touch their targets. No claim is made about them at this revision. The DUP semantic matrix was not run (Operator-mode).

DRV verdict: the four re-run items are unchanged; no regression.

## 3. CLS: final dispositions

| Finding | Final disposition | Links |
|---|---|---|
| EQOA-A3-019 | `OPEN_EVIDENCE_GAP`: blocker with owner and input (1c). | `DISPOSITION_RECORD.md`; AUD section 3; DRV row `ST26.a3_019`; `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` |
| EQOA-A4-039 | `NAME_COLLISION_NO_DEFECT_PROVEN`, open low severity with named input and owner (1c). | `intergrax/contracts/execution_evidence/receipt.py:26-30`; `intergrax/proofs/receipts/contracts.py:30`; `intergrax/proofs/receipts/store.py:19`; `applications/governed_contractor_application/host/stores.py:83`; AUD section 3 |
| EQOA-A4-047 | `OPEN_EVIDENCE_GAP`: blocker (G-DEC) with owner and input (1c). | AUD section 3; `docs/project/architecture/` (three documents above) |
| EQOA-A5-010 | `OPEN_CANDIDATES_FOR_OWNER`: three candidate names; blocker with owner and input (1c). | DRV rows `closed_world_integrity`, `wave_b_authority_gates`, `ST26.a5_010`; AUD section 4 |
| EQOA-A8-020 | `PARTIALLY_REFUTED`: LCI trusted tenant implemented; receipt tenant count withdrawn; open question and blocker (G-DEC) in 1c. | `intergrax/compat/langchain/documents.py:193`; `intergrax/runtime/token_optimization/receipts.py:52`; `contracts.py:109`; `docs/project/capabilities/plan/LANGCHAIN_INDEPENDENCE.md` |
| EQOA-A2-031 | `NOT_PROVEN_DRIFT`: roadmap text is an acceptance-time record; open input and owner in 1c; no defect. | `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` lines 542, 618, 679; `tests/qualification/dup_x/test_dup_x_npsc_boundary_gates.py:3`; `DUP_X_NPSC_4_2_DUPX_EXCLUSION_RECORD.md` |

Every routed finding has a disposition and, where it stays open, a named input and owner role.

### Eight-stage table

| Stage | Artifact | State |
|---|---|---|
| DES | `PREREGISTRATION.md`, `PREREGISTRATION.sha256`, `probes.py` (DES commit `48aaf49c1`) | done |
| EXE | `evidence/` (run at `48aaf49c1`, `manifest.json`) | done |
| EVD | `EVIDENCE.md` | done |
| DIS | `DISPOSITION_RECORD.md` | done (rows kept; narrowed by section 1) |
| AUD | `V_AUD_INDEPENDENT_VERIFICATION.md` | done, CONFIRMED_SCOPED at `48aaf49c1` |
| COR | section 1 | done; no defect corrected, no negative test due |
| DRV | section 2, `evidence/drv/` | done at `3dcc92246` |
| CLS | section 3 | done |

## 4. Acceptance statement

Against the spec acceptance for the instance:

- All eight stages are recorded (table above).
- The preregistration hash predates the run: `PREREGISTRATION.sha256` was fixed in the DES commit `48aaf49c1`; the audit re-checked it and the run start (22 s later). Limit stated by the audit: timestamps are author-controlled and the push time was not recorded. `PREREGISTRATION.md` is unchanged here.
- Every routed finding has a disposition. Open findings carry an exact blocker or open input with a named owner role.
- The independent verdict is bound to run revision `48aaf49c113a80c5b688aac13507859d0c13ed96`; DRV at `3dcc92246` adds an unchanged-result record and does not re-bind the verdict.
- Negative tests exist for each corrected defect: none is due, because no defect was corrected.

Acceptance of ECS-S5-26 (WB12): **met, scoped**. It covers the six findings as narrowed in section 1. It does not claim that the open items are resolved: A3-019, A4-047, A5-010, A8-020 and A2-031 stay open on their named inputs, and A4-039 stays open as a name collision. Operator decisions (A4-047 owner, A8-020 receipt identity, any A4-039 rename) are not taken here.

# ECS-S5-26 (WB12, cross-domain invariants): DES preregistration

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`, block ECS-S5-15 .. ECS-S5-26, row ECS-S5-26 (gap class G-DEF / G-DEC: two receipt models; scenario contract and receipt identity decisions).
Stage: DES (producer). Findings: EQOA-A3-019, A4-039, A4-047, A5-010, A8-020, A2-031 (definitions: `enterprise_quality_oversight/campaign_a/deliverables/ENTERPRISE_CAMPAIGN_B_C_HANDOFF.md`).
This file, `probes.py` and `../_s5_probe_lib.py` are fixed by `PREREGISTRATION.sha256`, committed and pushed before any probe of this instance runs. A change after that needs a dated amendment with a new hash; the first hash stays in history.

## Probes

Revision rule: probes run once at `origin/development` (fetched immediately before EXE), tree identical to it except documents under `docs/`.

- Pytest probe `PT26` (one invocation, no xdist; the five files of the earlier WB12 preregistration plus the NPSC-4.2 gate files):
  `uv run pytest tests/qualification/ent_audit_x/acceptance/test_ent_a_ent_a_dup_01.py tests/qualification/dup_x/test_dup_x_closed_world_integrity.py tests/qualification/dup_x/test_dup_x_wave_b_authority_gates.py tests/unit/proofs/receipts/test_proof_receipts_contract.py tests/qualification/pdc_x/p6_repair/test_p6r_trace_alias_callers.py tests/qualification/dup_x/test_dup_x_npsc_boundary_gates.py tests/qualification/dup_x/test_dup_x_mechanical_exit_gates.py tests/qualification/ebh_7/test_ebh_7_w3_npsc_gates.py -q --tb=line --junitxml=.tmp/proof/ECS-S5-26/run1/junit.xml`
- Static probe `ST26`: `uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-26/probes.py .tmp/proof/ECS-S5-26/run1/static_results.json` (read-only; one JSON record per static finding).

Test-file groups: `NPSC` = the three `*npsc*` / `test_dup_x_mechanical_exit_gates.py` files; `DUP` = the three `dup_x` / `ent_a_dup` files of the first three positions; `PRC` = `test_proof_receipts_contract.py`.

## Per finding: probe and oracle

| Finding | Probe | Oracle |
|---|---|---|
| EQOA-A3-019 PASS rows tied to certification-time SHAs, only a SCOPED replay | `ST26.a3_019` (rows `FRZ-EXE/GOV/CTL/REC/HRN-nn` with status PASS in the FRZ acceptance matrix: bound SHA present in the evidence-SHA column; product commits between that SHA and HEAD) | Any row without a bound SHA, or with product commits since its SHA: `CONFIRMED_STALE_OR_UNBOUND_ROW_EVIDENCE` (evidence gap; revalidation of those rows is an independent step, not performed here). Otherwise `REFUTED_ROWS_CURRENT`. |
| EQOA-A4-039 two unrelated ProofReceipt models, two ProofReceiptStore definitions | `ST26.a4_039` (AST class definitions named `ProofReceipt` and `ProofReceiptStore` across `intergrax/`, `agents/`, `applications/`) and `PT26` group `PRC` | More than one definition of either name: `CONFIRMED_NAME_COLLISION` (G-DEF; which model is the single owner is a reserved design decision: blocker, not taken here). One each: `REFUTED_SINGLE_DEFINITION_EACH`. A `PRC` failure: `REGRESSED_AT_REV`. |
| EQOA-A4-047 scenario-facing contracts have no single semantic owner | `ST26.a4_047` (git-tracked scenario-named python modules under `intergrax/`, `scripts/`, `applications/` grouped by three path components; architecture documents named `*scenario*readiness*`) | At least two groups and no owner document: `CONFIRMED_NO_OWNER_DOC`. Otherwise `OWNER_DOC_PRESENT_PENDING_AUD`. G-DEC: the scenario contract owner is an Operator/architecture decision (blocker, not taken here). |
| EQOA-A5-010 DUP-X duplicate-mechanism freedom not re-examined for new modules | `ST26.a5_010` (product modules added since pin `a7d83925`; public class names defined in an added module that also exist in another product file) and `PT26` group `DUP` | Collisions > 0: `CONFIRMED_CANDIDATE_DUPLICATES` (candidate list for the DUP-X owner; a green `DUP` run does not examine new modules). No collision and added modules > 0: `UNEXAMINED_NO_NAME_COLLISION`. No added modules: `REFUTED_NO_NEW_MODULES`. Pin unresolved: `PIN_UNRESOLVABLE`. A `DUP` failure: `REGRESSED_AT_REV`. |
| EQOA-A8-020 accepted Protocol-v2 remediation (LCI trusted tenant scope, Token Optimization receipt identity) planned only and untracked | `ST26.a8_020` (AST: parameters of `from_langchain_document` and `from_legacy_rag_hit`; tenant field on classes named `*Receipt*` under `intergrax/runtime/token_optimization`; mentions of LANGCHAIN_INDEPENDENCE in the roadmap, FRZ matrix and FRZ checklist) | Tenant parameter in both adapters, tenant field on every receipt class, and at least one tracking mention: `REFUTED_AT_REV`. Otherwise `CONFIRMED` with the failing part named. Receipt identity decisions beyond tenant attribution are G-DEC (blocker, not taken here). |
| EQOA-A2-031 NPSC-4.2 allowlist "FAIL retained" text vs refreshed gate | `PT26` group `NPSC` and `ST26.a2_031` (roadmap lines recording NPSC-4.2 as FAIL) | `NPSC` failure: `GATE_RED_AT_REV` (defect for COR). All pass and FAIL text lines > 0: `CONFIRMED_TEXT_DRIFT_GATE_GREEN` (the gate passes; the roadmap text is not superseded; COR = documentation record, independent). All pass and no FAIL text: `REFUTED_AT_REV`. |

Disposition vocabulary for DIS: `CONFIRMED_DEFECT`, `CONFIRMED_EVIDENCE_GAP`, `REFUTED_AT_REV`, `EXACT_BLOCKER` (names missing input, owner and the Operator decision where one is needed). Every disposition cites a manifest entry. AUD, COR, DRV and CLS are pending stubs.

# AFS-W7-08 R6 - semantic owner list (OWN-01, CTR-06)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-08)
Ruling: `operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md`, R6 (lines 46-49): option A, assign owners from the existing `ownership_manifest.json` (FINAL, 35+19 rows, 5 fixed substrates; REPLACEABLE_NOT_YET entries stay recorded) and add the missing three rows by a qualification record.

Status: PENDING REVIEW. This record promotes no FRZ row and changes no criterion. Ratification is the Operator merge; the independent check of the citations is a later reviewer task.

Manifest path used below: `docs/project/maintainers/qualification/arch_freeze_program/manifests/ownership_manifest.json` (`M:<line>`). The manifest is not regenerated (see Drift gate).

## 1. Manifest basis (cited, unchanged)

- 35 integration rows `M:4-38`, 19 literal records `M:41-59`, 5 fixed substrate decisions `M:63-67`, 16 vendor/platform records `M:74-89`; `meta.status` FINAL `M:70`.
- REPLACEABLE_NOT_YET stays recorded: `distributed.sqlite_kv` `M:74`, `memory.sqlite.conversational` `M:76`, `prodq.colocated_runtime_adapter_isinstance` `M:78`.
- Known gap quoted by the manifest `M:69`: no owner for Security/sandbox/data lifecycle and five execution-path domains without a stage. Out of scope of R6 (OWN family tasks), stays recorded.

## 2. One semantic owner per multi-owner domain (A8-005)

Finding: `EQOA-A8-005`, `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_a/findings/FINDINGS.jsonl:222` (scope MEMORY, AGENT_CONTRACTS_AND_ASSEMBLY, CONTEXT_ENGINEERING, ORCHESTRATION, NEXUS_EXECUTION_FLOW, SKILLS, PLATFORM_FOUNDATION); earlier doc patches `ECS-S3-05/ECS_S3_05_DISPOSITIONS.jsonl:85`.

The manifest carries vendor/backend and substrate concerns, not these documentation domains. Where it has a row, that row is cited; for the rest the owner is the single owner already recorded in the PDC ownership matrix (`docs/project/maintainers/qualification/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md`, `P:<line>`) and the owner document. Each domain gets exactly one semantic owner; the other documents are consumers and point to it.

| Domain | Single semantic owner | Others are | Citation |
| --- | --- | --- | --- |
| Memory | `memory/contracts/memory_control.MemoryControlPlane` (composition root `memory/default_memory_control_plane.py`); canonical architecture doc `MEMORY_ARCHITECTURE.md` | `MEMORY.md` is the hub pointer; conversational SQLite store is a REPLACEABLE_NOT_YET substrate under it | `P:17`; `docs/project/architecture/MEMORY.md:115-119`; `M:76` (semantic owner "Memory subsystem") |
| Agent lifecycle (identity, install/bind/activate/revoke) | `agent_distribution` services (identity: `contracts/agent_contract_meta.AgentContract`), composition root `AgentPlatformAdminService` | `AGENT_CONTRACTS_AND_ASSEMBLY.md` (contract and assembly rules), `runtime/registry/AgentRegistry` (runtime projection only) | `P:11-12` |
| Skill lifecycle | `skills/host_lifecycle.SkillHostLifecycleService` | agent distribution (consumes skills), `SKILLS.md` (describes) | `P:13`; `docs/project/architecture/SKILLS.md` section "Failure, recovery and lifecycle ownership" |
| Context assembly (planning, budget, compaction, degradation, hard window) | CE-02 owner table of `CONTEXT_ENGINEERING.md`; composition root `ContextCompiler` | UCL (`UNIFIED_CONTEXT_LIFECYCLE.md`) owns the durable context lifecycle, not assembly | `P:16`; `docs/project/architecture/CONTEXT_ENGINEERING.md:87,153-162`; context artifacts: `P:31` |
| Orchestration contracts | `intergrax/contracts/` `orchestration_*` / `host_orchestration_*`, owner document `ORCHESTRATION.md` | `NEXUS_EXECUTION_FLOW.md` (Nexus-side interpretation), `UNIFIED_EXECUTION_RUNTIME.md` (execution-side composition) | `docs/project/architecture/ORCHESTRATION.md:11-18` |
| `OrchestrationProfile` same-name pair | The contract slice in `intergrax/contracts/host_profile_slices.py` owns orchestration profile semantics; the class of the same name in `intergrax/applications/contracts/environment_profile/sub_profiles.py` belongs to the Tier-3 `ApplicationEnvironmentProfile` (hosting domain D4) and is not a second owner of the contract | each other | `ORCHESTRATION.md:11,17`; `P:22` |
| Nexus sub-runtime | `intergrax/runtime/nexus/` under `NEXUS_EXECUTION_FLOW.md`, a private sub-runtime of the Execution plane (not a peer domain) | consumers outside the package | `docs/project/architecture/NEXUS_EXECUTION_FLOW.md:9-11` |
| Tier model and layer rules | `docs/project/architecture/PLATFORM_FOUNDATION.md`, section "Dependency Direction (Strict)" (one authoritative statement, see R4 record) | `AGENTS.md` (excerpt), `LAYER_BOUNDARY_HARDENING.md`, `DEPENDENCY_OWNERSHIP.md` | `AFS_W7_08_R4_ALLOWLIST_REVIEW_RECORD.md` |

Doc-mention package lists (for example the 12 tier examples in PLATFORM_FOUNDATION) are not an ownership index (`FINDINGS.jsonl:222`, evidence E1 note); the owner is the row above, not a package mention.

## 3. The three missing rows (manifest-row form)

Added by this record, not by editing the manifest. Row fields follow the manifest vendor/platform records (`M:74-89`).

| concern_id | semantic_owner | composition / selection owner | extensibility | Basis |
| --- | --- | --- | --- | --- |
| `decision_system.domain` (A4-013) | Decision System domain package `intergrax/decision_system/` (qualification contracts, completion eligibility, evidence requirements) under `docs/project/architecture/DECISION_SYSTEM.md`; roadmap assignment: a named sub-domain of GOV-X2, CTRL-X CX-05 and EBH-5 / EBH-7 (assignment only, no new stage or FRZ family) | `production_decision_system_integration()` (`DECISION_SYSTEM.md:828`); finalization persistence stays the existing row `runtime.execution.decision_finalization` (`M:84`, "Decision System finalization persistence", composition "Decision orchestration composition") | INTERNAL | `intergrax/decision_system/__init__.py:4-7`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:406`; `M:84` |
| `platform.vendor_backend_replaceability` (A4-046) | Roadmap section 3.0.8 "Vendor / Backend Neutrality & Cross-Layer Replaceability" is the semantic owner of the requirement; the evidence owner is `VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md`; the per-concern owner and classification are the ownership manifest rows themselves (`extensibility_classification`) | composition/selection per concern as already recorded in each manifest row (`M:4-38`, `M:41-59`, `M:74-89`); drift control ENT-AUDIT-X `VBN-INVENTORY-DRIFT` | not applicable (cross-cutting) | `docs/project/technical/DOCUMENTATION_MAP.md:35` (owner chain row); roadmap `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:66`; `ECS_S3_06_DECISIONS.jsonl` row `EQOA-A4-046` |
| `evidence.proof_receipt_names` (A4-039) | Two distinct models, one owner each by module path: `intergrax/contracts/execution_evidence/receipt.py` `ProofReceipt` (portable attested export, schema `execution_evidence.proof_receipt.v1`, evidence plane `P:30`) and `intergrax/proofs/receipts/contracts.py` `ProofReceipt` (DocumentStore persistence, schema `intergrax.proof_receipt.v1`); the name is always qualified by module | evidence plane composition `runtime/execution/run_artifact_bundle_composition.py` (`P:30`); `ProofReceiptStore` in `applications/governed_contractor_application/host/stores.py:83` is a Protocol port, not a second store | INTERNAL | `intergrax/contracts/execution_evidence/receipt.py:26-31`; `ECS-S5-26/COR_DRV_CLS_RECORD.md:14` (name collision, not a defect) |

Assumption stated for the reviewer: R6 does not name the third row. It is taken from the OWN-01 delta in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:287` (A8-005, A4-011, A4-013, A4-039 duplicate ProofReceipt names, artifact taxonomy). A4-011 is closed by R4 and the artifact taxonomy owner (PDC-D8-R001) is already recorded as PASS per P7 (`PDC_DOMAIN_REQUIREMENTS_MATRIX.md:173`), so A4-039 is the remaining unowned item. If the Operator meant another row, only this third row changes.

## 4. Drift gate

`uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` result is recorded in the pull request. The manifest is regenerated only if that gate fails; it was not edited here.

## 5. Not claimed

- No FRZ row (OWN-01, CTR-06) changes status; independent PASS at the freeze SHA is separate.
- No qualification status, pin, ladder rung or Operator decision register row is set.

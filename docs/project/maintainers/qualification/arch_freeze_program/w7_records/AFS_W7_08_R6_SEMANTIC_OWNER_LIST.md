# AFS-W7-08 R6 - semantic owner list (OWN-01, CTR-06)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-08)
Ruling: `operator_decisions/OD-AF-28-W7-RULINGS-VARIANT-A-2026-12-19.md`, R6 (lines 46-49): option A, assign owners from the existing `ownership_manifest.json` (FINAL, 35+19 rows, 5 fixed substrates; REPLACEABLE_NOT_YET entries stay recorded) and add the missing three rows by a qualification record.

Status: PENDING REVIEW. This record promotes no FRZ row and changes no criterion. Ratification is the Operator merge; the independent check of the citations is a later reviewer task.

Manifest path used below: `docs/project/maintainers/qualification/arch_freeze_program/manifests/ownership_manifest.json` (`M:<line>`). The manifest is not regenerated (see Drift gate).

## 1. Manifest basis (cited, unchanged)

- 35 integration rows `M:4-38`, 19 literal records `M:41-59`, 5 fixed substrate decisions `M:63-67`, 16 vendor/platform records `M:74-89`; `meta.status` FINAL `M:70`.
- REPLACEABLE_NOT_YET stays recorded: `distributed.sqlite_kv` `M:74`, `memory.sqlite.conversational` `M:76`, `prodq.colocated_runtime_adapter_isinstance` `M:78`.
- Known gap quoted by the manifest `M:69`: no owner for Security/sandbox/data lifecycle and five execution-path domains without a stage. The manifest text only quotes an old matrix row (`ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, row FRZ-FRZ-07); it is not regenerated.
- Superseded 2026-12-21 (kept as history): "Out of scope of R6 (OWN family tasks), stays recorded." The existing owner of each quoted gap is recorded in section 3A below.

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

## 3. Explicit owner rows for A4-013 and A4-046 (with section 2 for A8-005: the three added rows)

Added by this record, not by editing the manifest. Row fields follow the manifest vendor/platform records (`M:74-89`).

| concern_id | semantic_owner | composition / selection owner | extensibility | Basis |
| --- | --- | --- | --- | --- |
| `decision_system.domain` (A4-013) | Decision System domain package `intergrax/decision_system/` (qualification contracts, completion eligibility, evidence requirements) under `docs/project/architecture/DECISION_SYSTEM.md`; roadmap assignment: a named sub-domain of GOV-X2, CTRL-X CX-05 and EBH-5 / EBH-7 (assignment only, no new stage or FRZ family) | `production_decision_system_integration()` (`DECISION_SYSTEM.md:828`); finalization persistence stays the existing row `runtime.execution.decision_finalization` (`M:84`, "Decision System finalization persistence", composition "Decision orchestration composition") | INTERNAL | `intergrax/decision_system/__init__.py:4-7`; `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:406`; `M:84` |
| `platform.vendor_backend_replaceability` (A4-046) | Roadmap section 3.0.8 "Vendor / Backend Neutrality & Cross-Layer Replaceability" is the semantic owner of the requirement; the evidence owner is `VENDOR_BACKEND_NEUTRALITY_AND_REPLACEABILITY_EVIDENCE.md`; the per-concern owner and classification are the ownership manifest rows themselves (`extensibility_classification`) | composition/selection per concern as already recorded in each manifest row (`M:4-38`, `M:41-59`, `M:74-89`); drift control ENT-AUDIT-X `VBN-INVENTORY-DRIFT` | not applicable (cross-cutting) | `docs/project/technical/DOCUMENTATION_MAP.md:35` (owner chain row); roadmap `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:66`; `ECS_S3_06_DECISIONS.jsonl` row `EQOA-A4-046` |

Quote of the R6 question (ruling line 47): "who is the single semantic owner for each multi-owner domain from A8-005, the Decision System (A4-013) and vendor replaceability (A4-046)?". The "missing three rows" of the ruling are therefore exactly: (1) the multi-owner domains of A8-005 (section 2, one owner row per domain, the manifest having no row for them), (2) the Decision System A4-013 (row `decision_system.domain`), (3) vendor replaceability A4-046 (row `platform.vendor_backend_replaceability`). No other row is added; A4-039 is not part of R6.

## 3A. Closing owner per quoted gap (added 2026-12-21, at `026479a835588a281517cf302e390e6770b725bc`)

The gap quoted at `M:69` names Security/sandbox/data lifecycle and five execution-path domains (finding `EQOA-A8-004`, `FINDINGS.jsonl:221`: REASONING_AND_COGNITION, MODALITY, CODE_CRAFT, ORCHESTRATION, NEXUS_EXECUTION_FLOW). Each already has an owner in a repository document; this section only names it. No owner is newly assigned, no stage or FRZ family is added, and the manifest is not edited. Paths are under `docs/project/`.

| Concern | Existing owner (cited) | What the citation shows |
| --- | --- | --- |
| Security, sandbox, egress | `architecture/SECURITY_ARCHITECTURE.md:16-27` (section 2 "Owner chain") | One owner document per security concern; the physical sandbox and egress row points to ADR_AW_7C; credentials to INTEGRATIONS |
| Data lifecycle, artifacts | PDC domain D8: `maintainers/qualification/platform_domain_completeness/PDC_OWNERSHIP_MATRIX.md:29-34` (row 31 context artifacts); roadmap `maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:1962` (`PDC-D8` ARTIFACT-LIFECYCLE) | Owner per artifact kind (business, execution evidence, context, temporary tool output) |
| Data lifecycle, memory | `memory/contracts/memory_control.MemoryControlPlane`: `architecture/MEMORY.md:115-119` (semantic owner and composition root); lifecycle sentence at `architecture/MEMORY.md:76,102` | Memory lifecycle (consolidation, retention, forget/TTL) is defined in the hub and owned by the control plane |
| Hosts without an artifact store | `maintainers/qualification/AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md:67-89` | Responsibility statement for the strict-production hosts; "D-04 stays open" (the retention period is a value decision, not an ownership question, and is not closed here) |
| NEXUS_EXECUTION_FLOW, ORCHESTRATION, REASONING_AND_COGNITION | Execution plane: owner mapping notes at `architecture/NEXUS_EXECUTION_FLOW.md:9`, `architecture/ORCHESTRATION.md:11`, `architecture/REASONING_AND_COGNITION.md:7` | Each is a sub-domain of the Execution plane with closure owners (FRZ-EXE-01..07, `GOV-X2`, `HARNESS-FINAL`, `EBH-4`) |
| MODALITY, CODE_CRAFT | `maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md:407`: MODALITY to D3; CODE_CRAFT to FRZ-SEC-05 / D6 | Operator assignment DP-56 (`eqo_a_remediation/OPERATOR_DECISIONS_EQOA_REMEDIATION.md`, as cited by `eder_triage/EDER_TRIAGE_OPERATOR_LIST.md:168`) |

Not claimed: this section changes no row status (OWN-01, FRZ-FRZ-07 stay as the acceptance matrix records them; an independent audit judges them), and it does not decide the data-retention period.

## 4. Drift gate

`uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` result is recorded in the pull request. The manifest is regenerated only if that gate fails; it was not edited here.

## 5. Not claimed

- No FRZ row (OWN-01, CTR-06) changes status; independent PASS at the freeze SHA is separate.
- No qualification status, pin, ladder rung or Operator decision register row is set.

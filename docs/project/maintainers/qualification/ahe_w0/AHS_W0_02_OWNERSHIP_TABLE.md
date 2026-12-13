# AHS-W0-02: ownership table for the external dependencies of AHE

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-02; contract C-DEC; evidence V-DEC; H3, H4, H14).

## Status of this document

This is a proposal for the named owners. It records **no** owner acceptance and **no** refusal; every acceptance field reads `PENDING (reserved, H14)`. Owner acceptances and refusals are decisions of the owners (and the Operator where RM section 14.2 reserves them); this file only names what they decide. It changes no register, specification or status.

- Binding: `origin/development` = `d977435723d787569f4cf8fb4230946a907b0a7f`. Code citations are at that SHA. The companion `AHS_W0_02_ADAS_CODE_OBSERVATION.md` (same directory) covers the 83 ADAS obligations at the same SHA.
- Sources: RM = `plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` section 6 (responsibility boundaries), section 10 (product dependencies), section 14.2 (reserved decisions); REG = `plans/satellites/AHE_EXECUTION_REGISTER.md` sections 3, 4, 6; TR = `plans/satellites/AHE_REQUIREMENTS_TRACEABILITY.md` (section 7.4 for OQ and LG rows); W7Q = `qualification/ahe_w7/W7_DECISION_PACKAGE_D1_D8.md` section 3 and the consumer table.
- Owner naming: the repository documents owners as roles (RM section 6, REG section 6), not as persons. The "proposed named owner" column is that documented role. No individual is named anywhere in the sources read; naming the person for each role is the Operator's act and is not made here.
- Path prefixes: `P` = `intergrax/runtime/adaptive/agent_design_search`.

## Ownership table

| # | Dependency | Proposed named owner (documented role, source) | Deliverable | Public port | Feeds | Acceptance record |
|---|---|---|---|---|---|---|
| 1 | Root execution composition (R-11) | "Experimentation and Execution" (RM section 6: execution authority, root execution composition); REG section 6 "Execution"; RM section 14.2 "Execution owner" | Real root execution composition that runs baseline and candidate arms through the canonical runner with admission, sandbox and per-run budget, binding the effective configuration to the execution identity (spec AHS-XP-01) | ADAS-side consumer protocol exists: `P/experiment_bridge.py:63 AdasRootExecutionPort` (`:73 AdasScenarioDispatchingPort`). Owner-side port: **not yet existing**. Nearest host code, a different interface: `intergrax/runtime/execution/harness_task_execution_port.py:56`, runner `intergrax/runtime/task/unified_task_runner.py` (W7Q section 3) | AHS-XP-01 (then W7 measurement runs) | PENDING (reserved, H14) |
| 2 | Aggregate accounting and price source | "Execution and cost governance" (RM section 6: resource budgets and consumption accounting; AHE adds no budget authority); REG section 6 "Execution and cost governance" | Owner-provided aggregate accounting port, price source, per-arm reservation and reconciliation inside the existing budget authority; ADAS-local accounting replaced or demoted to a cache (spec AHS-XP-02) | ADAS-side: `P/experiment_budget.py:85 AdasAggregateAccountingPort`, guard `:114 AdasExperimentBudgetGuard`; `P/search_controller.py:147 AdasBudgetAccountingPort`; ADAS-local durable implementation `P/sqlite_aggregate_accounting.py:76 SQLiteAdasAggregateAccounting`. Owner-side port and price source: **not yet existing** (REG section 6: price source and Execution authority missing) | AHS-XP-02 | PENDING (reserved, H14) |
| 3 | Trusted experience persistence and retrieval | "Memory and Context Engineering" (RM section 6: trusted experience storage and retrieval); REG section 6 "Memory"; RM section 14.2 "Memory owner and Operator" | Memory-owned port for publication and scoped retrieval of experience records with the RM section 7.4 fields; trust, freshness, retention, legal hold and deletion handled by Memory; publication authorization; ADAS keeps references only (spec AHS-XP-03; OQ-20, LG-11) | ADAS-side: `P/search_controller.py:189 AdasExperiencePublisher`, `P/experience_contracts.py:120 ExperienceAuthorityPort` (default `:128 DenyingExperienceAuthority`), `P/experience_memory.py:100 AdasExperienceMemory`, LAB store `P/sqlite_experience_store.py:67` (classified `non_authoritative_projection`, `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py:2157`, over `intergrax/memory/procedural_memory_service.py`). Memory-owned trusted publication port: **not yet existing** | AHS-XP-03 (then AHS-W4-01, AHS-W4-02) | PENDING (reserved, H14) |
| 4 | AHI-PROMOTION-AUTHORITY-INTEGRITY | "AHI" (RM section 6 "AHI"; RM section 7.6: obligations owned by AHI; REG section 6 status `ACCEPTED / PLANNED`) | Obligation implemented in AHI-owned code (`intergrax/runtime/adaptive/adaptation_executor.py`, `governance_pipeline.py` and their stores): one scope-bound decision, apply enforces passed gates and lineage, required human decision fails closed (spec AHS-XP-04; LG-12) | ADAS-facing consumer: `P/promotion_contracts.py:139 PromotionAuthorityPort` (default `:151 DenyingPromotionAuthority`). AHI-side obligation implementation: **not yet existing** (REG section 6 `PLANNED`) | AHS-XP-04 (consumed by AHS-W6-01) | PENDING (reserved, H14) |
| 5 | AHI-EVIDENCE-QUALIFICATION-INTEGRITY | "AHI" (same sources as row 4) | Stage-aware evidence completeness with a per-stage mandatory evidence list (shadow, canary, production); missing mandatory evidence never passes (spec AHS-XP-05) | ADAS-side consumer: `P/promotion_contracts.py:145 PromotionEvidencePort` (default `:156 NoPromotionEvidence`), `P/promotion_evidence.py:48 load_promotable_bundle`, `:95 require_complete_attestations`, owner adapters `P/promotion_owner_adapters.py:47,51,58`. AHI-owned stage-aware check and list: **not yet existing** | AHS-XP-05 (consumed by AHS-W6-02) | PENDING (reserved, H14) |
| 6 | AHI-ACTIVATION-CONSISTENCY-INTEGRITY | "AHI" (same sources as row 4) | Recoverable transactional activation and rollback: operation identity, expected and new version, idempotency, reconciliation, compare-and-set or fencing (spec AHS-XP-06; also needs AHS-XP-04) | ADAS-side consumer: `P/promotion_bridge.py:109 AgentCandidatePromotionBridge` moving the pointer through the AHI profile mutation store compare-and-set (`:388 _pointer`), journal `P/promotion_journal.py:20 PromotionOperationJournal`. AHI-owned transactional activation: **not yet existing** | AHS-XP-06 | PENDING (reserved, H14) |
| 7 | Governance durable approval adapter | "Governance" (RM section 6: admission, approval, promotion authority, rollback with AHI; REG section 6 "Governance") | Governance-owned durable approval store and lookup port; separate approvals for shadow, canary, production; timeout behaviour; a caller-supplied approval reference grants no authority (spec AHS-XP-07) | ADAS-side: `P/promotion_approvals.py:25 PromotionApprovalRecordPort`, ADAS-local `:33 SQLitePromotionApprovalStore` (not Governance-owned). Governance-owned adapter: **not yet existing** | AHS-XP-07 (consumed by AHS-W6-01) | PENDING (reserved, H14) |
| 8 | Governance promotion authority | "Governance" (RM section 6; REG section 6 "Production approval adapter and promotion authority"; RM section 14.2: disposition by "AHI and Governance owners, Operator") | A production authority that answers `PromotionAuthorityPort` for ADAS requests; production activation stays prohibited until the owners decide (RM section 14.2) | `P/promotion_contracts.py:139 PromotionAuthorityPort`; default `DenyingPromotionAuthority` grants nothing (`tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py::test_default_ports_grant_nothing`). Production authority: **not yet existing** | AHS-XP-04, AHS-XP-07 (consumed by AHS-W6-01) | PENDING (reserved, H14) |
| 9 | Consumer program: Intergrax Intelligence | "Intergrax Intelligence" (RM section 6: goal-level coordination, its consumer wiring and program acceptance; W7Q: II-W7-01..06) | Intelligence-owned consumer integration through the versioned contracts and acceptance of the program packages (spec AHS-W8-02; OQ-26, LG-14) | AHE-side contracts (grant nothing): `P/consumer_contracts.py:75 IntelligencePackage`, `:101 IntelligenceEvidenceMap`; `P/intelligence_evidence.py:135 map_intelligence_evidence`. Consumer wiring: **not yet existing** (W7Q: no module outside the ADAS package imports these contracts) | AHS-W8-02 | PENDING (reserved, H14) |
| 10 | Consumer program: Scenario Factory | "Scenario Factory and scenario owners" (RM section 6: scenario business requirements and consumption; no private adaptive harness) | Scenario templates for search and experience use produced through public contracts, accepted by the owner (spec AHS-W8-03; OQ-26, LG-14) | AHE-side: `P/consumer_contracts.py:33 ScenarioDesignRequest`, `:45 ScenarioDesignAdvice`; `P/scenario_design.py:43 advise_scenario_design`. Consumer wiring: **not yet existing** (W7Q: only skills and prompts exist) | AHS-W8-03 | PENDING (reserved, H14) |
| 11 | Consumer program: reference business scenario | "Scenario Factory and scenario owners" (RM section 6); the individual scenario owner for the chosen business scenario is **not named in the sources** | One reference business scenario that measures end-to-end adaptive benefit and runs the lifecycle from search to an authorized promotion proposal in LAB (spec AHS-W8-04) | AHE-side tooling: `scripts/qualification/ahe_w8/reference_scenario.py`, `scripts/qualification/ahe_w8/w7_reference.py` (synthetic; `closes_intelligence_packages: false` per W7Q). Consumer-owned scenario: **not yet existing** | AHS-W8-04 | PENDING (reserved, H14) |

Cross-references: spec section 2 stage XP rows list AHS-W0-02 as the entry for AHS-XP-01..07 and states that a refusal by an external owner blocks every dependent task (section on blocking; H14).

## Exact decisions each owner must make

Each decision is binary (accept or refuse with consequence) unless stated. A refusal records its consequence: the dependent tasks listed under "Feeds" block and the blocking task escalates (spec: external-owner refusal rule); no ADAS-side substitute is built (X-4).

**Execution owner (rows 1, 2).**
1. Accept or refuse owning a root execution composition port that runs a task through the canonical runner with admission, sandbox and per-run budget and binds the effective configuration to the execution identity (row 1; LG-16 requires an Execution-owner ticket; W7D-6 is the R-11 deliverable before W7).
2. Accept or refuse the proposed port shape: whether ADAS consumes `AdasRootExecutionPort` unchanged or the owner publishes a different interface and ADAS adapts to it.
3. Accept or refuse the disposition of the Execution-owned red tests that REG and W1Q record (named in spec AHS-XP-01 scope).
4. Cost governance: accept or refuse to provide the aggregate accounting port and a price source, and state whether `SQLiteAdasAggregateAccounting` is replaced or kept as a cache of owner records (row 2; budget ledger changes need their owner, OQ-13).

**Memory owner and Operator (row 3).**
1. Accept or refuse owning the trusted publication and scoped retrieval port for experience (OQ-20, LG-11).
2. Decide who may publish experience, in which scope, and the trust, freshness, retention, legal-hold and deletion rules.
3. Decide whether the ADAS LAB store leaves the production path or stays as a LAB-only reference index.
4. Decide W7D-7: whether LAB experience use in W7 is authorized (Memory owner and Operator consent).

**AHI owner (rows 4, 5, 6).**
1. Accept or refuse implementing each of the three obligations in AHI-owned code (LG-12), each with its own acceptance.
2. For row 5, deliver the per-stage mandatory evidence list (shadow, canary, production) that the ADAS promotion bridge consumes.
3. For row 6, decide the operation identity and compare-and-set or fencing scheme; row 6 also depends on row 4.
4. State which shared-path changes in AHI-owned mechanisms are authorized (LG-12).

**Governance owner (rows 7, 8).**
1. Accept or refuse owning a durable approval store and lookup port with separate shadow, canary and production approvals and a timeout rule.
2. Decide whether `SQLitePromotionApprovalStore` becomes a client of that store or is removed from the production path.
3. Accept or refuse providing a production promotion authority behind `PromotionAuthorityPort`; any production activation stays prohibited until AHI and Governance owners and the Operator decide it (RM section 14.2).

**Consumer program owners (rows 9, 10, 11), LG-14 and OQ-26.**
1. Intelligence owner: accept or refuse wiring the consumer contracts and accepting packages II-W7-01..06 for the program (consumers write consumer code).
2. Scenario Factory owner: accept or refuse producing adaptive-harness scenarios through the public contracts.
3. Name the owner of the reference business scenario and accept or refuse running it in LAB with no production effect.
4. Each consumer owner states which AHE evidence class they accept (LAB, measured under an approved protocol) given W7Q.

**Operator (naming and reserved decisions).**
1. Name the individual or team behind each role above (the repository documents roles only).
2. Record each acceptance or refusal as a V-DEC record; none exists at this SHA (REG section 6 lists all rows as open dependencies).
3. RM section 14.2 items reserved to the Operator that touch these rows: root execution composition (Execution owner), Memory persistence and trusted publication, AHI integrity obligations and any production activation, consumer wiring and acceptance.

## What this file does not do

- It does not record an acceptance, a refusal or an owner's name for any role.
- It does not change any qualification status, register row or specification text (H14, H15).
- It does not start any dependent task: a dependency states what the product needs and authorizes nothing (RM section 10).

# Adaptive Harness Evolution — Implementation Roadmap

**Revision:** 1.3
**Status:** ARCHITECT-DEFINED / OWNER_BOUNDARIES_ACCEPTED_UNDER_OD-AHE-02 / W0_CLOSED
**Architecture reference:** [ADAPTIVE_HARNESS_EVOLUTION.md](../../../architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md)

Execution register and implementation work breakdown remain in this document.

---

## Program status

| Item | Status |
|---|---|
| Closed waves | 1 |
| Formally closed packages | 3 |
| W1 executable authorization | W1-B01-P (OD-AHE-03) and the T-IGX-093-D scope for AHE-W1-02 – AHE-W1-05, LAB (OD-AHE-08), effective after canonical authorization and successful preflight; W2 and later not authorized by this entry; formal W1 acceptance **PENDING** |

**Cross-program coordination:** Explicit. AHE roadmap dependencies do not themselves authorize changes to other programs.

## Operator decision register

| ID | Date | Status | Record |
|---|---|---|---|
| OD-AHE-01 | 2026-11-27 | APPROVED | I approve the full scope of the presented operator decision, including the limited historical waiver **F-AHE-01**. Approved scope: (1) AHE architecture revision **1.3**; (2) AHE roadmap revision **1.3**; (3) independent qualification **AHE-W0-IQ-01** within documentation-only scope; (4) historical waiver of **F-AHE-01** for exactly three specified commits; (5) preservation of Git history without rewrite; (6) ADAS remains the canonical runtime implementation owner; (7) existing repository governance and publication rules remain applicable; (8) authorization to prepare **W1-B01** after settlement of remaining G0 requirements. Does not authorize product-code implementation, production authority, external program-owner acceptance replacement, or G6/IIAC certification. |
| OD-AHE-02 | 2026-11-27 | APPROVED | As operator and authorized owner of the stated domains, I approve the full presented scope of responsibility boundaries, preparation of exact future canonical ADAS register updates, and formal W0 settlement. Authorizes preparation of exact future ADAS register updates only; does not approve a product implementation ticket. |
| OD-AHE-02 ownership boundaries | 2026-11-27 | RECORDED | See architecture §5.18 and **OD-AHE-02 ownership boundary table** below. Acceptance authority: Operator within declared ownership authority only. |



## OD-AHE-08 implementation authorization (T-IGX-093-D)

**APPROVED** by the Operator; repository recording time 2026-11-28T20:31:40+01:00. Exact ticket: **T-IGX-093-D**. Approved plan digest: `2cd224c44f489b04a8232b8955b08b80fdde239125efa955af4685ce4982135c`.

1. **AHE-G1** execution authorization is extended to the exact T-IGX-093-D scope under OD-AHE-08.
2. Authorization becomes effective after canonical registration and successful preflight.
3. **AHE-W1-02** through **AHE-W1-05** are authorized for implementation and LAB qualification.
4. Formal **W1-B01** acceptance is no longer a prerequisite for implementing **W1-B02** and **W1-B03** on the specifically authorized integration candidate.
5. Formal **W1-B01** acceptance remains mandatory before W1 closure.
6. **W1-B01-D** final acceptance remains gated.
7. Combined **B01–B03** publication through PR **#815** is authorized.
8. The canonical one-phase or narrowly scoped sub-phase per PR rule is subject to this specific Operator-approved combined-candidate exception.
9. This exception is limited to PR **#815** and the exact approved T-IGX-093-D scope.
10. ADAS retains canonical runtime ownership.
11. No global publication-rule relaxation is authorized.
12. No external-owner program modification is authorized.
13. No direct product push bypassing PR **#815** is authorized.
14. Mandatory CI, independent certification, formal acceptance and final integration remain required.
15. Production activation, promotion and trusted memory publication remain prohibited.
16. W2 and subsequent waves remain unauthorized.

**ADAS_DELIVERY_RECONCILIATION:** `W1_COMBINED_CANDIDATE_AUTHORIZED_UNDER_OD-AHE-08 / FORMAL_ACCEPTANCE_PENDING`

**F-AHE-05 disposition (scoped):** combined-candidate exception for PR **#815** only; global one-phase rule unchanged elsewhere.

**F-AHE-08 disposition (scoped):** paired-publication **execution authorization** extended for combined W1-B01–B03 integration candidate under OD-AHE-08 only; **formal F-AHE-08 paired-publication reconciliation is not closed** — mandatory publication gates, independent acceptance, and historical integration accounting remain open. Documentation publication authorization for **W1-B01-D** was recovered under **OD-AHE-W1-CLOSURE-01**; that recovery does **not** settle F-AHE-08.

Do not mark B01, B02, B03 or W1 CLOSED.

## OD-AHE-03 implementation approval

**APPROVED** by the Operator; repository recording time 2026-11-27T15:44:43+01:00. Exact ticket: T-IGX-093-A. Approved plan digest: b4231abab9cf00ae44e72319d22a2d8f7ba0e3b5f1e62ceb86dfb3c07048f980. Paired-publication exception limited to this ticket and its seven product and four documentation paths. Architect acceptance of AHE-G1 is scoped to W1-B01-P and effective only when the required canonical publication record exists and publisher preflight passes. W1-B01-D requires a later authorization after product integration. W1-B02 and later execution remain unauthorized. No production promotion or bypass.

## OD-AHE-02 ownership boundary table

| Domain | Acceptance |
|---|---|
| AHI / ADAS | AHE delivers existing canonical ADAS obligations without competing implementation |
| Integrax Intelligence | Retains consumer wiring, roadmap and program-level acceptance |
| Scenario Factory | Consumes accepted capabilities through existing platform interfaces |
| ARCH-FREEZE | No scope expansion and no additional freeze gates |
| Execution | Retains canonical execution authority |
| Evaluation | Retains canonical evaluation authority |
| Memory | Retains trusted experience authority |
| Governance | Retains admission, approval and promotion authority |

## Independent documentation qualification — AHE-W0-IQ-01

| Item | Record |
|---|---|
| Audited SHA | `1d0181051fa034b5f45101755002e48f5dc35715` |
| Audited architecture revision | 1.3 |
| Audited roadmap revision | 1.3 |
| Scope | Architecture and roadmap documentation only |
| Independent auditor final verdict (preserved) | `CONDITIONAL_ARCHITECTURE_QUALIFIED / PROGRAM_G0_NOT_CLOSABLE` |
| Operator disposition (separate) | `INDEPENDENT_DOCUMENTATION_QUALIFICATION_ACCEPTED_SCOPED_UNDER_OD-AHE-01` |

| Dimension | Verdict |
|---|---|
| Architecture qualification | PASS_SCOPED |
| Roadmap qualification | PASS_SCOPED |
| Canonical ADAS compatibility | PASS_ARCHITECTURE_ONLY |
| Reuse qualification | PASS |
| Cross-program boundaries | PASS_ARCHITECT_DEFINED |
| W1 implementation boundary | PASS_DEFINITION |
| Enterprise safety | PASS_INVARIANTS_ON_PAPER |
| Historical publication governance | FAIL_WITH_OPERATOR_WAIVER |
| Executable behavioral qualification | NOT_EXECUTED |
| G6 certification | NOT_CLAIMED |
| IIAC certification | NOT_CLAIMED |

## Historical publication waiver — F-AHE-01

| Item | Record |
|---|---|
| Finding | F-AHE-01 |
| Disposition | HISTORICAL_NONCOMPLIANCE_ACCEPTED_BY_OPERATOR |
| Waiver authority | OD-AHE-01 |
| Historical publication compliance (waived commits) | FAIL (not retroactively relabeled compliant) |
| Corrective publication evidence SHA | `1d0181051fa034b5f45101755002e48f5dc35715` |
| Corrective commit metadata | PASS |
| Waiver exhausted | Yes — exactly three commits; no future-commit exception |

| Historical commit | Historical publication compliance |
|---|---|
| `a4ff0130dbaf054bfdaeb8522644c2f8b39d28ac` | FAIL |
| `ae93859a5e9574b8402f681cb322c1d86be8f772` | FAIL |
| `8a4f962e25bd72ab0c183d0d25437f93a8c001d6` | FAIL |

No history rewrite authorized. Future commits, PR text, AI attribution, mandatory gates and publication procedures remain fully applicable.

## Historical commit metadata — authorization registration (not F-AHE-01 waiver scope)

| Item | Record |
|---|---|
| Commit | `96079e5459e19fe7160735f1ceae82c579372bb3` |
| Purpose | Register `.cursor/publication/AHE-W1-B01-D.json` under **OD-AHE-W1-CLOSURE-01** |
| Finding | Prohibited AI-tool trailer `Co-authored-by: Cursor <cursoragent@cursor.com>` in commit metadata |
| Status | **HISTORICAL_METADATA_NONCOMPLIANCE / DISPOSITION_PENDING** |
| Operator disposition | **Not waived** — preserve history; do not infer invalidation of the Operator decision recorded in that commit |
| Corrective rule | No new AI attribution in future commits or PR text |

## Non-blocking independent audit observations

| Observation | Disposition |
|---|---|
| Missing AHE reference from the AHI hub | Deferred — outside authorized write set for AHE-W0-SETTLEMENT-01 |
| Reuse baseline versus current documentation SHA | Exact-SHA evidence discipline required |
| Canonical ADAS publication reconciliation | W1-B01 exception approved under OD-AHE-03; scoped combined-candidate exception for PR #815 under OD-AHE-08; other phases pending (**F-AHE-05**) |

## ADAS traceability matrix

| AHE scope | ADAS source scope |
|---|---|
| AHE-W0 | Existing AHI-ADAS-00 documentation foundation |
| AHE-W1-01 | AHI-ADAS-10 |
| AHE-W1-02 | Selected AHI-ADAS-40 strategy and objective obligations |
| AHE-W1-03 | Selected AHI-ADAS-20 and AHI-ADAS-30 execution obligations |
| AHE-W1-04 | Selected AHI-ADAS-30 and AHI-ADAS-40 selection obligations |
| AHE-W1-05 | Integrated W1 behavioral qualification |
| AHE-W2 | AHI-ADAS-20 and AHI-ADAS-40 extensions |
| AHE-W3 | AHI-ADAS-30 extensions |
| AHE-W4 | AHI-ADAS-10, 30, 40, 50 and 90 extensions |
| AHE-W5 | AHI-ADAS-30 and AHI-ADAS-40 resource extensions |
| AHE-W6 | AHI-ADAS-50, 70 and 90 |
| AHE-W7 | Cross-phase behavioral qualification |
| AHE-W8 | Consumer integration and final acceptance |

Clarifications:

- Mapping is obligation-level traceability.
- Mapping does not automatically complete a referenced ADAS phase.
- AHI-ADAS-60 optional Tier-2 agents are not mandatory AHE scope.
- AHI-ADAS-80 optional Tier-3 application is not mandatory AHE scope.
- Unimplemented obligations remain explicitly tracked.
- The existing ADAS plan remains authoritative for its original obligations.

## W1 execution boundary

The first executable wave shall implement a minimal configuration-only search loop:

1. Resolve accepted objective and baseline.
2. Admit a bounded search.
3. Execute baseline through canonical runtime.
4. Generate one configuration candidate.
5. Validate its identity, scope, configuration delta and authority.
6. Execute candidate through canonical runtime.
7. Compare actual results using existing Evaluation mechanisms.
8. Select candidate, retain baseline or abstain.
9. Archive candidate lineage and evidence references.

Constraints:

- W1 must use an existing admitted execution path.
- W1 shall initially use a deterministic candidate strategy to qualify orchestration and evidence behavior.
- Model-driven proposal generation and multiple candidate composition shall be introduced under the relevant subsequent authorized scope.
- The deterministic W1 qualification does not prove general intelligent adaptation.
- No production promotion.
- No trusted cross-task experience publication.
- No external business effects.
- No new independent execution or governance authority.

## Dependency and gate register

| Gate | Requirement | Status |
|---|---|---|
| AHE-G0 | Architecture and roadmap acceptance; operator settlement; independent documentation qualification; historical publication waiver | ACCEPTED_WITH_HISTORICAL_WAIVER |
| AHE-G1 | Exact W1 implementation contract, approved ticket and scope authorization | ACCEPTED_SCOPED / EFFECTIVE_AFTER_AUTHORIZATION_AND_PREFLIGHT (W1-B01-P; OD-AHE-08 extension to T-IGX-093-D) — evidence closes only at formal W1 acceptance |
| AHE-G2 | Executable bounded LAB adaptive loop | PLANNED |
| AHE-G3 | Propose–Probe–Compose and selection qualification | PLANNED |
| AHE-G4 | Trusted experience and resource optimization qualification | PLANNED |
| AHE-G5 | Enterprise governed evolution qualification | PLANNED |
| AHE-G6 | Independent behavioral qualification | PLANNED |
| AHE-G7 | Consumer adoption and final independent acceptance | PLANNED |

These are AHE program milestone names, not substitutes for DevOS G0–G6, IIAC, FRZ or existing admission controls.

### AHE-G0 subconditions

| Subcondition | Status |
|---|---|
| Architecture acceptance | PASS |
| Roadmap acceptance | PASS |
| Independent documentation qualification | ACCEPTED_SCOPED |
| Operator acceptance | APPROVED |
| Historical publication finding F-AHE-01 | WAIVED |
| External owner acceptance | OWNER_BOUNDARIES_ACCEPTED_UNDER_OD-AHE-02 |
| Settlement publication | VERIFIED (AHE-W0-SETTLEMENT-01 @ `550b258bf8d524d907b7720da41ecac64a6bb1a5`) |

### AHE-G1 outstanding requirements (as recorded before OD-AHE-03)

- Architect-issued exact W1-B01 executable contract.
- Explicit canonical schema compatibility decisions.
- Authorized ADAS publication procedure.
- Exact canonical plan update scope.
- Valid DevOS ticket.
- Required Operator approval.
- Applicable repository governance checks.

W1 execution requires AHE-G0, AHE-G1 and all applicable existing governance authorizations.

No roadmap row or gate may be declared accepted solely by the implementer.

## Execution register

| Package | Implementation | Review / acceptance | Notes |
|---|---|---|---|
| AHE-W0-01 | CLOSED | Architecture acceptance: ACCEPTED_SCOPED; Independent documentation qualification: ACCEPTED_SCOPED; Historical publication finding F-AHE-01: WAIVED_UNDER_OD-AHE-01 | Commit: `a4ff0130dbaf054bfdaeb8522644c2f8b39d28ac` (historical publication compliance FAIL; not retroactively relabeled). |
| AHE-W0-02 | CLOSED | Architecture acceptance: ACCEPTED_SCOPED; Independent documentation qualification: ACCEPTED_SCOPED; Historical publication finding F-AHE-01: WAIVED_UNDER_OD-AHE-01; Cross-program boundaries: OWNER_BOUNDARIES_ACCEPTED_UNDER_OD-AHE-02 | Commit: `ae93859a5e9574b8402f681cb322c1d86be8f772` (historical publication compliance FAIL; not retroactively relabeled). |
| AHE-W0-03 | CLOSED | Architecture acceptance: ACCEPTED_SCOPED; Corrective compatibility status: ACCEPTED_SCOPED; Independent documentation qualification: ACCEPTED_SCOPED; Historical publication finding F-AHE-01: WAIVED_UNDER_OD-AHE-01 | Commit: `8a4f962e25bd72ab0c183d0d25437f93a8c001d6`. Corrective operation **AHE-W0-03-C01** (not a new roadmap package): corrective publication SHA `1d0181051fa034b5f45101755002e48f5dc35715`; corrective commit metadata PASS. |
| AHE-W1-01 (W1-B01) | PRODUCT_INTEGRATED / DOCUMENTATION_RECEIPT `AUTHORIZATION-RECOVERY-18` / **NOT_CLOSED** | Canonical ticket: `governance/tickets/T-IGX-093-A.md`; canonical plan: `governance/tickets/plans/PLAN_T-IGX-093-A.md` | Roadmap package **AHE-W1-01**; see roadmap W1-B01 implementation status. |
| AHE-W1-02 – AHE-W1-05 | AUTHORIZED (OD-AHE-08) / PRODUCT_INTEGRATED / acceptance **PENDING** | Executable scope: T-IGX-093-D, LAB only | — |
| W2–W8 | PLANNED_SCOPE / EXECUTION_NOT_AUTHORIZED | NOT_AUTHORIZED by this table | — |
| AHE-G0 | ACCEPTED_WITH_HISTORICAL_WAIVER | W0 closed under OD-AHE-02 | — |
| AHE-G1 | ACCEPTED_SCOPED / EFFECTIVE_AFTER_AUTHORIZATION_AND_PREFLIGHT | OD-AHE-03 (W1-B01-P); evidence closes only at formal W1 acceptance; OD-AHE-08 extends scoped execution to T-IGX-093-D W1-B02–B03 on integration candidate PR #815 | — |

**Closed waves:** 1 (W0). **Formally closed packages:** 3 (AHE-W0-01, AHE-W0-02, AHE-W0-03). **W0:** CLOSED.

## Process findings register

| ID | Finding | Disposition |
|---|---|---|
| F-AHE-01 | Repeated prohibited AI-tool attribution and violation of publication stop condition. | HISTORICAL_NONCOMPLIANCE_ACCEPTED_BY_OPERATOR (OD-AHE-01; three commits only; historical publication FAIL preserved) |
| F-AHE-02 | W0-03 execution register reconciliation. | RESOLVED |
| F-AHE-03 | Canonical ADAS contract compatibility. | RESOLVED_ARCHITECTURE_ONLY |
| F-AHE-04 | Candidate lifecycle vocabulary compatibility. | RESOLVED |
| F-AHE-05 | Canonical delivery and acceptance reconciliation. | W1-B01_EXCEPTION_APPROVED; SCOPED_COMBINED_CANDIDATE_EXCEPTION (PR #815, OD-AHE-08); global one-phase rule unchanged; OTHER_PHASES_PENDING |
| F-AHE-06 | Configuration-only versus scaffold materialization boundary. | RESOLVED_ARCHITECTURE_ONLY |
| F-AHE-07 | Restore historical W0-01 process finding. | RESOLVED |
| F-AHE-08 | Mixed product and documentation candidate write set incompatible with existing single-kind candidate publisher (`scripts/cursor/igx_publish_candidate.py`, `scripts/cursor/igx_integrator.py`; reviewed base `e2b7a67a89bc9726c5bb1fa446cbc255a32ff74a`). | PAIRED_PUBLICATION_EXCEPTION_APPROVED (OD-AHE-03 / OD-AHE-08) / **W1-B01-D DOCUMENTATION_AUTHORIZATION_RECOVERED** (OD-AHE-W1-CLOSURE-01) / **FORMAL_RECONCILIATION NOT_CLOSED** |


---

## W0 — Architecture and canonical baseline

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W0-01 | Architecture and roadmap | Both architect-defined documents published; independent review pending |
| AHE-W0-02 | Canonical ownership and baseline reconciliation | Exact-SHA reuse mapping and cross-program boundary acceptance |
| AHE-W0-03 | W1 implementation contract | Concrete authorized write set, dependencies, tests and acceptance criteria |

**W0 settlement (AHE-W0-SETTLEMENT-01):** independent publication verification recorded; architect verdict **AHE-G0 ACCEPTED_WITH_HISTORICAL_WAIVER**; **W0: CLOSED**; packages **AHE-W0-01**, **AHE-W0-02**, **AHE-W0-03**: **CLOSED**.

**W0 exit:** W0 settlement completed under **AHE-W0-SETTLEMENT-01**; architecture and roadmap revision **1.3** accepted scoped; cross-program boundaries **OWNER_BOUNDARIES_ACCEPTED_UNDER_OD-AHE-02**; **AHE-G0: ACCEPTED_WITH_HISTORICAL_WAIVER**; **W0: CLOSED**.

---

## W1 — Minimum Adaptive Loop

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W1-01 | Existing ADAS candidate contracts and archive foundation | Candidate identity, lineage, scope and immutable configuration references |
| AHE-W1-02 | Baseline and candidate proposal | One bounded candidate produced against an immutable baseline |
| AHE-W1-03 | Experimentation and Execution integration | Baseline and candidate executed through canonical authority |
| AHE-W1-04 | Comparative evaluation and selection | Evidence-backed candidate or baseline selection |
| AHE-W1-05 | End-to-end adaptive loop qualification | Real executable LAB task with positive and negative cases |

**W1 exit:** a complete executable baseline–propose–probe–select loop without production effects.

## W1 implementation contract

These batches define planned scope. W1-B01-P has Operator-approved scope under OD-AHE-03, effective only after canonical publication authorization and successful preflight. Exception: **OD-AHE-08** authorizes the exact T-IGX-093-D scope (AHE-W1-02 through AHE-W1-05, LAB) once effective; planned write sets still grant no authority. All other execution remains unauthorized until applicable gates and scope-specific authorizations are satisfied.

### W1-B01 — Candidate contracts and archive

**Implementation status:** PRODUCT_INTEGRATED / DOCUMENTATION_RECEIPT `AUTHORIZATION-RECOVERY-18` / **NOT_CLOSED**

**Canonical DevOS ticket:** [`T-IGX-093-A`](../../../../../governance/tickets/T-IGX-093-A.md)

**Canonical implementation plan:** [`PLAN_T-IGX-093-A`](../../../../../governance/tickets/plans/PLAN_T-IGX-093-A.md) (`plan_approved`; OD-AHE-03)

**Publication units (within roadmap package AHE-W1-01; not additional roadmap packages):**

| Unit | Wave ID | Kind | Branch (proposed) | Status |
|---|---|---|---|---|
| W1-B01-P (seven-file qualification) | AHE-W1-B01-P | product | `feat/ahe-w1-b01-p` | **INDEPENDENT_SEVEN_FILE_QUALIFICATION** @ `88b85392559783666c97878d6b620de7dc66517f` (tree `95047e21166073d1023db334d7b5768087e291f7`) — **not** formal W1-B01 package acceptance |
| W1-B01-P (historical development integration) | AHE-W1-B01-P | product | `development` | **HISTORICAL_INTEGRATION_EVENT** @ `d20a3eac1616115878421b658006b0d9433dd035` (coordination **T-IGX-093-B**, draft PR **#814**) — paired-publication / mandatory gates **open** |
| W1-B01-D | AHE-W1-B01-D | docs | `feat/ahe-w1-b01-d` | **PUBLICATION_AUTHORIZED** (`OD-AHE-W1-CLOSURE-01`; record registration on `origin/development` `96079e5459e19fe7160735f1ceae82c579372bb3`, metadata noncompliance **DISPOSITION_PENDING**) / candidate receipt **NOT_CLOSED** |

**Paired publication procedure:** Approved under **OD-AHE-03** as a ticket-specific exception under **F-AHE-08**; the canonical ADAS rule remains unchanged for other tickets. **W1-B02** and **W1-B03** execution on the authorized integration candidate is permitted under **OD-AHE-08**; formal **W1-B01** acceptance remains mandatory before W1 closure (see OD-AHE-08 authorization). Product integration does not by itself close **W1-B01**.

**Roadmap package:** AHE-W1-01

**Canonical obligation coverage:** AHI-ADAS-10.1 through AHI-ADAS-10.14, subject to exact obligation-level acceptance and explicit residual tracking.

**W1-B01 canonical obligation inventory (configuration-only LAB delivered; independent acceptance PENDING):**

| ID | W1-B01 responsibility | Runtime / protocol anchor | Primary tests | LAB scope | Evidence @ qualified SHA | Residuals (B01) | Independent acceptance |
|---|---|---|---|---|---|---|---|
| AHI-ADAS-10.1 | Package skeleton, headers, no import side effects | `intergrax/runtime/adaptive/agent_design_search/` package | `test_q16_import_side_effects_isolated`, `test_c06_eight_adas_contract_field_inventories` | Configuration-only LAB | Seven-file manifest @ `88b85392559783666c97878d6b620de7dc66517f` | — | **PENDING** |
| AHI-ADAS-10.2 | Operational envelope and provenance | `AdasOperationalEnvelope` | `test_q01_04_envelope_*`, `test_q12_utc_offset_equivalence_on_timestamp` | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.3 | Objective contract | `AgentDesignObjective` | `test_q02_*`, `test_invalid_scope_and_aggregate_limit_contradiction` | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.4 | Search-run lifecycle | `AgentDesignSearchRun` | `test_q03_06_*`, `test_search_run_terminal_rules_and_unknown_costs` | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.5 | Candidate draft (configuration-only) | `AgentCandidateDraft` | `test_draft_w1_absent_scaffold_fields`, `test_q02_08_*` | **Delivered:** typed draft + LAB-only restriction | Same | **Not delivered:** scaffold materialization, executable agent artifacts (**AHI-ADAS-20+**) | **PENDING** |
| AHI-ADAS-10.6 | Immutable candidate record + status vocabulary | `AgentCandidateRecord`, `AgentCandidateStatus`, `validate_w1_candidate_record_state` | `test_q01_all_candidate_status_values`, `test_evidence_digest_and_rejected_after_evaluation_preservation` | Configuration-only LAB | Same | **Not delivered:** promotion / shadow / canary lifecycle execution (**AHI-ADAS-70+**) | **PENDING** |
| AHI-ADAS-10.7 | Evaluation result contract | `AgentCandidateEvaluationResult` | `test_evaluation_unknown_metrics_and_passed_requires_evidence` | Configuration-only LAB | Same | Offline evaluation runner not in B01 (**AHI-ADAS-30**) | **PENDING** |
| AHI-ADAS-10.8 | Sealed evidence bundle | `AgentCandidateEvidenceBundle`, `compute_evidence_bundle_digest`, `verify_evidence_bundle_digest` | `test_q10_*`, `test_q12_evidence_digest_key_order_invariant` | **Delivered:** sealed bundle + digest semantics in LAB | Same | **Not delivered:** promotion-grade evidence assembly / export (**AHI-ADAS-70+**) | **PENDING** |
| AHI-ADAS-10.9 | Archive protocol | `AgentDesignArchive` (`archive.py`) | `test_archive.py` (protocol semantics) | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.10 | In-memory archive | `InMemoryAgentDesignArchive` | `test_archive.py` (append-only, tenant isolation) | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.11 | SQLite archive (explicit path) | `SQLiteAgentDesignArchive.__init__(db_path: Path)` — caller supplies path; **no fixed LAB directory enforced** | `test_sqlite_persistence_and_reopen`, `test_sqlite_*` (`tmp_path` fixtures) | **Delivered:** restart durability for caller-chosen path | Same | **Not delivered:** enterprise / production persistence integration (**AHE-W4+**) | **PENDING** |
| AHI-ADAS-10.12 | Lineage queries | `get_child_candidates`, `get_parent_candidate`, `get_candidate_history` | `test_sqlite_parent_child_lineage_survives_reopen`, lineage tests in `test_archive.py` | **Delivered:** parent/child history in LAB stores | Same | **Not delivered:** promotion / later lifecycle query surfaces (**AHI-ADAS-70+**) | **PENDING** |
| AHI-ADAS-10.13 | Package exports | `intergrax/runtime/adaptive/agent_design_search/__init__.py` `__all__` | import surface covered in contract/archive tests | Configuration-only LAB | Same | — | **PENDING** |
| AHI-ADAS-10.14 | Unit verification | three focused modules under `tests/unit/runtime/adaptive/agent_design_search/` | `test_contracts.py`, `test_archive.py`, `test_sqlite_archive.py` | Configuration-only LAB | See **scoped unit verification** below | Adjacent adaptive regression families not re-run in this docs receipt | **PENDING** |


**W1-B01-P evidence bindings (verified identities):**

| Field | SHA / reference |
|-------|-----------------|
| Qualified product commit (W1-B01-P) | `88b85392559783666c97878d6b620de7dc66517f` |
| Qualified tree | `95047e21166073d1023db334d7b5768087e291f7` |
| Development integration merge | `d20a3eac1616115878421b658006b0d9433dd035` |
| Prior verified development baseline (pre-recovery) | `bc744454e7d6c702f7ba0289452cb1fbc48a2122` |
| W1-B01-D authorized publication `base_sha` | `67199b2e03fbab00770889c73e5c188712314d3e` |
| W1-B01-D authorization registration (development) | `96079e5459e19fe7160735f1ceae82c579372bb3` · **OD-AHE-W1-CLOSURE-01** (2026-12-01T12:00:07+01:00, observed) |
| Prior documentation receipt commit (preserved) | `2896433d3c6f06d7b519b194ee822098ddfcafd0` |
| Coordination batch | `T-IGX-093-B` / `BATCH-ENT-AHE-W1-B01-CROSS-01` / draft PR #814 |
| DevOS resume context | `OD-DEVOS-DELIVERY-RESUME-01` @ `fd114a9f4b14a93c8dbc5f17e1ed7a5da7d5150a` |

**Seven-file blob manifest (qualified product):**

| Path | Blob @ `88b85392559783666c97878d6b620de7dc66517f` |
|------|------|
| `intergrax/runtime/adaptive/agent_design_search/__init__.py` | `ccc58118dc6dd97a2eb2ad99732f76261013128b` |
| `intergrax/runtime/adaptive/agent_design_search/archive.py` | `44985a7c5be25b7ded6ebb788778a3c50c94b5e6` |
| `intergrax/runtime/adaptive/agent_design_search/contracts.py` | `3f8ae5316e9599e13d835a0a2d9d2576255d21f1` |
| `intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py` | `cc3167e0b9e947164a467e71193e2eb786e76463` |
| `tests/unit/runtime/adaptive/agent_design_search/test_archive.py` | `2abf1379b55149410df606910046c5280b501538` |
| `tests/unit/runtime/adaptive/agent_design_search/test_contracts.py` | `99368eccb43f9ae24460a4a9d66c79004031321b` |
| `tests/unit/runtime/adaptive/agent_design_search/test_sqlite_archive.py` | `ead25ed2440ec6f1a89f41d9462d8889a406736a` |


**Scoped unit verification (W1-B01-P tests only, reused product evidence):**

| Field | Value |
|---|---|
| Command | `uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/test_contracts.py tests/unit/runtime/adaptive/agent_design_search/test_archive.py tests/unit/runtime/adaptive/agent_design_search/test_sqlite_archive.py` |
| Tested product SHA | `88b85392559783666c97878d6b620de7dc66517f` (seven-file manifest) |
| Reported result | **359 passed** (per coordination batch **T-IGX-093-B** / integration PR **#814** qualification narrative) |
| Evidence class | **REPORTED / NOT_INDEPENDENTLY_VERIFIED** — no persisted stdout artifact bound in this documentation receipt |
| This batch (W1-B01-D) | Documentation-only; **not re-run** here |

```text
359 passed @ 88b85392559783666c97878d6b620de7dc66517f — REPORTED / NOT_INDEPENDENTLY_VERIFIED
```

**Explicit gate residuals (not waived):**

- **F-AHE-08 paired-publication reconciliation (not formally settled):** documentation authorization `.cursor/publication/AHE-W1-B01-D.json` was registered under **OD-AHE-W1-CLOSURE-01** @ `96079e5459e19fe7160735f1ceae82c579372bb3` (commit metadata **HISTORICAL_METADATA_NONCOMPLIANCE / DISPOSITION_PENDING**); **F-AHE-08 remains open**; formal W1-B01 package acceptance remains **NOT_CLOSED**.
- **Historical integration accounting:** product path integrated @ `d20a3eac1616115878421b658006b0d9433dd035`; full paired-publication settlement and independent review remain open.
- **Independent acceptance:** G6 / IIAC / formal W1-B01 closure — **PENDING** (implementer does not PASS).
- **CI / EQO batch-14 class residuals** (IIAC, EVOL-X, NumPy consistency) remain explicit per `OD-DEVOS-DELIVERY-RESUME-01`; not grounds to skip mandatory controls.

**Configuration-only LAB residuals (product scope unchanged):**

- No production promotion, routing, or tenant-wide retention enforcement.
- No scaffold materialization, static gate execution, search controller, or promotion lifecycle (W1-B02+).
- SQLite persistence requires an explicit `db_path` argument; documentation may cite `build/adaptive_harness/agent_design_search/` as canonical LAB intent only — the implementation does not enforce that directory. Enterprise production persistence remains out of W1-B01 scope.
- Archive query semantics for promotion/later lifecycle states remain deferred to later phases.

Do not infer **CLOSED**, **G6 PASS**, or **IIAC PASS** from this documentation receipt.

Explicit residual tracking is required for canonical capabilities outside W1, including:

- Executable agent scaffold artifacts.
- Promotion-related evidence.
- Later lifecycle states.
- Archive query behavior associated with later lifecycle states.
- Enterprise retention and production integration.

Do not mark any of these obligations complete through documentation alone.

W1-B01 product contract is pinned at the qualified seven-file manifest above; formal package acceptance remains gated on documentation integration, publication record, and independent review.


**Proposed runtime write set:**

- `intergrax/runtime/adaptive/agent_design_search/__init__.py`
- `intergrax/runtime/adaptive/agent_design_search/contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/archive.py`
- `intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py`

**Proposed test write set:**

- `tests/unit/runtime/adaptive/agent_design_search/test_contracts.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_archive.py`
- `tests/unit/runtime/adaptive/agent_design_search/test_sqlite_archive.py`

The existing AHE documentation pair may be updated for evidence and status only when explicitly authorized by the executable batch.

**Required acceptance:**

- Typed contract validation.
- Immutable configuration identity.
- Scope binding.
- Deterministic evidence digests.
- Candidate lineage.
- Valid lifecycle transitions.
- Duplicate identity handling.
- In-memory and SQLite semantic parity.
- Cross-tenant and cross-workspace rejection.
- Restart durability.
- No execution or promotion side effects on package import.

**Mandatory planned tests:**

`uv run --no-sync pytest -q tests/unit/runtime/adaptive/agent_design_search/`

`uv run --no-sync pytest -q tests/unit/runtime/adaptive/`

Run the focused tests first. The adjacent invocation may exclude already executed focused tests to avoid unnecessary duplication.

Run compilation, applicable lint, typing and mandatory governance gates.

No modifications to existing runtime owners in this batch.

**W1-B02/B03 runtime note:** Under **OD-AHE-08**, B02/B03 product paths are already integrated on `development` (combined candidate PR **#815**). Accounting detail: the PR **#815** head (`e8fac6e593`) held only four W1-B01 product files; `4cb2ce92d`, `eaa998906`, `db194a97a` and `de8a8f9e5` entered `development` through merge `d20a3eac1`. Gate-coverage accounting for those commits remains open. This roadmap section describes **AHE-W1-02–W1-05 obligations and acceptance**; do **not** infer that B02/B03 capabilities are globally unimplemented in W1.

**Corrective operations register (File Exchange, `coordination/adaptive-harness-evolution/`):**

| Operation | State |
|-----------|-------|
| AHE-0001 | Report published |
| AHE-0002 | Report published: **PARTIAL** (REPORTED) |
| AHE-0003 | No report; superseded by AHE-0004 |
| AHE-0004 | Integrated via PR **#865** (fix `36b4b2f18`, merge `94096e270`); implementer Phase B 1573 passed, 7 skipped, 0 failed (REPORTED); no report in the operation directory at that merge; independent replay **IN PROGRESS** |

### W1-B02 — Integrated adaptive search

**Roadmap packages:**

- AHE-W1-02.
- AHE-W1-03.
- AHE-W1-04.

**Proposed runtime write set:**

- `intergrax/runtime/adaptive/agent_design_search/static_gate.py`
- `intergrax/runtime/adaptive/agent_design_search/search_policy.py`
- `intergrax/runtime/adaptive/agent_design_search/strategies.py`
- `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py`
- `intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`

Updates to W1-B01 contracts and exports require explicitly authorized additive scope.

**Proposed focused tests:**

- `test_static_gate.py`
- `test_search_policy.py`
- `test_strategies.py`
- `test_candidate_evaluator.py`
- `test_experiment_bridge.py`
- `test_search_controller.py`

All located under:

`tests/unit/runtime/adaptive/agent_design_search/`

**Required adjacent regression families:**

- Existing adaptive runtime tests.
- Existing ExperimentSession and experiment persistence tests.
- Existing Evaluation unit and integration tests.
- Existing execution budget enforcement tests.

The exact executable batch contract will pin selected commands and applicable dependencies after W1-B01 acceptance. OD-AHE-08 item 4 removed that prerequisite for implementing the specifically authorized integration candidate; formal W1-B01 acceptance remains mandatory before W1 closure.

### W1-B03 — Behavioral qualification

**Roadmap package:** AHE-W1-05

**Proposed behavioral witness:**

`tests/integration/runtime/adaptive/agent_design_search/test_minimum_adaptive_loop.py`

**Required behavior:**

All positive and negative witnesses defined in Architecture §5.30.

Tests must execute actual canonical LAB behavior rather than compare fabricated results.

**Required evidence:**

- Execution SHA.
- Exact effective baseline and candidate configurations.
- Objective and dataset digests.
- Canonical root execution identities.
- Evaluation results.
- Resource and isolation evidence.
- Selected outcome.
- Restart persistence result.
- Focused and adjacent regression results.

W1 exit requires independently accepted behavioral evidence.

### Canonical ADAS publication boundary

The existing canonical ADAS plan prescribes one phase or narrowly scoped sub-phase per PR and corresponding canonical plan updates.

**F-AHE-08:** `MIXED_PRODUCT_DOCUMENTATION_WRITE_SET_INCOMPATIBLE_WITH_EXISTING_CANDIDATE_PUBLISHER` — disposition **PAIRED_PUBLICATION_EXCEPTION_APPROVED / W1-B01-D DOCUMENTATION_AUTHORIZATION_RECOVERED / FORMAL_RECONCILIATION NOT_CLOSED** (see `governance/tickets/plans/PLAN_T-IGX-093-A.md`).

AHE implementation batches represent engineering coordination units. They do not automatically override canonical ADAS publication units.

Roadmap W1-B02 (integrated under OD-AHE-08) spans obligations associated with AHI-ADAS-20, AHI-ADAS-30 and AHI-ADAS-40.

Its executable authorization must explicitly reconcile the engineering batch with applicable canonical publication and acceptance boundaries.

Final publication targets development through the repository-authorized procedure.

Direct-push authorization must not be inferred from this roadmap.

The exact executable write set must identify any authorized canonical ADAS register updates.

Protected cross-program documents must not be modified without explicit authorization.

`ADAS_DELIVERY_RECONCILIATION: W1_COMBINED_CANDIDATE_AUTHORIZED_UNDER_OD-AHE-08 / FORMAL_ACCEPTANCE_PENDING`



### W1 authorization boundary

These planned write sets are not present execution authority. Exception: **OD-AHE-08** authorizes the exact T-IGX-093-D scope (AHE-W1-02 through AHE-W1-05, LAB) once effective; formal W1 acceptance remains **PENDING**.

W1-B01, W1-B02 and W1-B03 each require an architect-issued executable contract and applicable repository approval.

No product-path batch may begin without a valid ticket and required approval.

Do not reserve a competing ticket ID or fabricate an Approved line.

W1 remains unauthorized until AHE-G0, AHE-G1 and applicable existing governance requirements are satisfied.


Reuse applicable AHI-ADAS-10 through AHI-ADAS-40 obligations rather than duplicate their ownership (see [ADAPTIVE_HARNESS_INTELLIGENCE plan](../ADAPTIVE_HARNESS_INTELLIGENCE.md)).

---

## W2 — Propose–Probe–Compose

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W2-01 | Invariant/domain refinement | Separate change scopes and leakage prevention |
| AHE-W2-02 | Multiple bounded candidates | Distinct validated configuration alternatives |
| AHE-W2-03 | Sequential and parallel search | Comparable isolated trials within aggregate budgets |
| AHE-W2-04 | Candidate composition | Conflict rejection and immutable composite lineage |
| AHE-W2-05 | Composite verification | Re-evaluation of combined configuration before selection |

**W2 exit:** independently verified Propose–Probe–Compose behavior.

---

## W3 — Evaluation and candidate selection

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W3-01 | Multi-criteria evaluation | Deterministic, safety, business, quality and cost criteria |
| AHE-W3-02 | Blinded comparison | Candidate identity mapping and origin-blind assessment |
| AHE-W3-03 | Open-ended task assessment | Rubric-based advisory evaluation with independent evidence |
| AHE-W3-04 | Selection robustness | Order-bias, insufficient-evidence and fallback tests |

**W3 exit:** selection cannot override mandatory failures and supports explicit abstention.

---

## W4 — Experience and continual improvement

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W4-01 | Experience identity and evidence references | Scoped provenance, lineage and outcome binding |
| AHE-W4-02 | Existing persistence integration | Restart-safe retention and retrieval in the qualified scope |
| AHE-W4-03 | Experience applicability and ranking | Relevant retrieval with freshness and scope controls |
| AHE-W4-04 | Continual proposal improvement | Prior verified experience influences new proposals |
| AHE-W4-05 | Knowledge quality controls | Poisoning, stale knowledge, counterexamples and deletion tests |

**W4 exit:** measurable and safe experience reuse across distinct tasks.

---

## W5 — Adaptive resource optimization

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W5-01 | Experiment budget integration | Hard aggregate execution, token, cost and time limits |
| AHE-W5-02 | Bounded adaptive experimentation | Additional experiments justified by expected value |
| AHE-W5-03 | Early stopping | Deterministic termination at defined limits |
| AHE-W5-04 | Model and tool optimization | Evidence-backed recommendations within admitted capabilities |
| AHE-W5-05 | Economic evaluation | Cost per verified successful task measured |

**W5 exit:** bounded resource-aware adaptation, with no independent budget authority.

---

## W6 — Enterprise governed evolution

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W6-01 | Promotion authority integration | Exact candidate, version, scope and approval binding |
| AHE-W6-02 | Mandatory evidence completeness | Missing mandatory evidence fails closed |
| AHE-W6-03 | Shadow/canary integration | Qualified controlled evaluation without duplicate effects |
| AHE-W6-04 | Activation consistency | Existing CAS, fencing, idempotency and recovery semantics |
| AHE-W6-05 | Rollback and restart qualification | Recovery preserves authority and configuration lineage |
| AHE-W6-06 | Enterprise isolation and trust qualification | Tenant, permission, poisoning and adversarial negative tests |

**W6 exit:** independent acceptance of the qualified enterprise adaptation scope.

Do not interpret W6 as permission to begin security implementation late. Relevant controls are mandatory throughout W1–W5.

---

## W7 — Behavioral qualification

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W7-01 | Frozen benchmark protocol | Tasks, datasets, model settings, budgets and criteria pinned |
| AHE-W7-02 | Baseline and budget-matched control | Comparable baseline and repeated-baseline evidence |
| AHE-W7-03 | Adaptive benchmark | Measured adaptive task performance |
| AHE-W7-04 | Adaptive plus experience benchmark | Measured incremental experience benefit |
| AHE-W7-05 | Independent holdout and safety validation | No evaluation contamination; negative safety evidence |
| AHE-W7-06 | Business value and qualification dossier | Full quality, cost, latency, success and intervention analysis |

**W7 exit:** evidence-backed assessment of actual harness improvement, including negative findings and limitations.

Use an initial pilot proposal of **60 tasks across six task classes**. Final sample size and numerical acceptance thresholds require an architect-approved frozen benchmark protocol before execution.

---

## W8 — Consumer and product adoption

| ID | Deliverable | Acceptance |
|---|---|---|
| AHE-W8-01 | Consumer contract qualification | Stable contracts within canonical ownership |
| AHE-W8-02 | Intelligence integration | Authorized consumer wiring and traceable W7 evidence mapping |
| AHE-W8-03 | Scenario Factory integration | Authorized scenario design consumption without duplicate harness |
| AHE-W8-04 | Reference business scenario | End-to-end measured adaptive benefit |
| AHE-W8-05 | Final independent audit | Exact-SHA evidence-backed final acceptance |

**W8 exit:** qualified consumer adoption within existing production admission boundaries.

---

## Roadmap execution rules

The following rules govern all AHE implementation batches:

- Sequential architect-controlled implementation batches.
- Vertical-slice-first delivery.
- Batch-first and risk-based validation.
- Existing ADAS phase IDs and canonical ownership retained.
- No parallel duplicate implementation of mapped Intelligence packages.
- No subsequent wave execution without its explicit authorization.
- No ARCH-FREEZE scope expansion.
- No protected cross-program changes without owner authorization.
- Tenant isolation audit for each executable batch.
- Exact-SHA implementation and qualification evidence.
- Independent acceptance before closure.
- Commit and publication according to current repository governance.

---

## Definition of done

Every executable package must eventually provide:

- Functional implementation evidence.
- Existing owner reuse evidence.
- Exact changed-file inventory.
- Positive and relevant negative tests.
- Adjacent regression results.
- Tenant isolation verdict.
- Governance compliance evidence.
- Commit SHA.
- Remote publication evidence.
- Independent acceptance status.

No package becomes **CLOSED** merely because the implementation agent reports PASS.

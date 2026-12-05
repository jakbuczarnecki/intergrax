# SFX W3 task cards

**DRAFT — NOT IMPLEMENTATION_AUTHORIZED (GATE-SFX-ENTRY not met)**

Ticket-ready cards for SFX wave W3: R1 SFX-P5-01..07 plus R2-W3-01..05. These cards are not an authorization. Implementation needs ARCH-FREEZE CLOSED, GATE-SFX-ENTRY and a per-card ticket `governance/tickets/T-IGX-<NN>-<L>.md` (commit trailer `Ref:`).

## 0. Conventions

- **Reference only.** WBS prose is not copied. Canonical rows:
  - R1 = `docs/project/maintainers/qualification/scenario_factory_x/SFX_WBS.md` (P5 rows `:65-71`; path legend `:14-24`). Same rows: `governance/tickets/plans/SFX-MASTER-PLAN.md:671-677`.
  - R2 = `docs/project/maintainers/qualification/scenario_factory_x/r2/SFX_R2_WBS_DAG_AMENDMENT.md` (W3 rows `:54-58`).
  - Readiness = `r2/SFX_R2_IMPLEMENTATION_READINESS_MATRIX.md` (W3 rows `:48-52`; REQ-R2-002..006 `:26-30`).
  - Short names: `SFX_WBS`, `R2_AMEND`, `R2_READY`, `MASTER`. Doc root `SFX_DOCS` = `docs/project/maintainers/qualification/scenario_factory_x/`.
- **Write set (all cards):** `agents/scenario_factory/` (Tier-2), `applications/scenario_studio_application/` (Tier-3), plus tests.
  - Test layout follows the repo convention `tests/unit/agents/<pkg>/` and `tests/unit/applications/<pkg>/`:
    - Tier-2: `tests/unit/agents/scenario_factory/`.
    - Tier-3: `tests/unit/applications/scenario_studio_application/`.
  - Anything outside this set is called out per card as "requires explicit ticket write-set approval".
- **Tier boundaries (AGENTS.md):** `intergrax/` never imports `agents/` or `applications/`; `agents/` never imports `applications/`; `applications/` may import `agents/` and `intergrax/`. Guard: `test_tier_dependency_boundaries` (SFX-P5-01) and `tests/unit/agents/test_agents_tier_hygiene.py`.
- **Gate binding (every card):** GATE-SFX-ENTRY (`MASTER:771`; R2_AMEND rows `:54-58`; R2_READY `:48-52`). Evidence: `.tmp/proof/sfx/<card-id>/<run>/`.
- **Reuse rule (every card):** no second engine, registry, persistence or authz. New code is adapters or contracts over the owners listed in `MASTER:394-409` (§7.5) and the reuse inventory (`MASTER:227-249`, SFX-CAP-08/15/30).
- **Schemas:** published ones live in `SFX_DOCS/design/schemas/sfx.*.v1.schema.json`. R2 ones are in `SFX_DOCS/design/schemas/proposed/` (6 files, CON-R2-01..06; ids in `r2/SFX_R2_CONTRACT_CATALOG.md:7-12`).
  - CON-01..07 map to problem_statement, discovery_record, specification, capability_resolution_report, blueprint, integration_setup_plan, test_plan (`r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md:7-14`).
  - CON-08 = engineering_handoff_request (`:16`); CON-16 = qualification_record (`:18`).
  - CON-09..15 and CON-17 follow the P5-03 file order (`SFX_WBS:67`): reporting(09,10), catalog(11), session(12), lifecycle(13), approval(14), job(15), admission(17). This numbering is inferred. It must be resolved against the contract catalog before the P5-03 and R2-W3-03 tickets are cut (open item OI-1).
- **Parity (R1 and R2):** PC-1..PC-6 per `SFX_DOCS/design/SFX_CANONICALIZATION.md:57-62`.
- **Dependency labels:** "canonical" = the DEPENDENCIES column of the cited R1/R2 row. "Added" = a dependency this card set adds for conflict avoidance or a shared write set. Added dependencies do not contradict the canonical rows; they tighten them (section 3).

## 1. Card index and DAG

| Card | Scope | Lane | Depends on | Risk |
|---|---|---|---|---|
| SFX-P5-01 | Tier-2 package skeleton | L0 | GATE | L |
| SFX-P5-02 | CON-01..07 contracts | A | P5-01 | M |
| SFX-P5-03 | CON-08..17 contracts | B | P5-01 | M |
| SFX-P5-06 | Tier-3 host | E | P5-01 | M |
| R2-W3-01 | Measurable goals in CON-01/03 | A | P5-02 (added, D1) | M |
| R2-W3-02 | SourceIntakeManifest (schema only) | A2 | R2-W3-01 | M |
| R2-W3-03 | AutonomyEnvelope adapters | C | R2-W3-01; P5-03 (added, D6) | H |
| SFX-P5-04 | Canonicalizer, schema export, drift test | J1 (join) | P5-02, P5-03; R2-W3-01 (added, D2) | M |
| SFX-P5-05 | Persistence adapters over CW/Session/LR | D | P5-04 | H |
| R2-W3-04 | Iteration/eval/compare views | D2 | R2-W3-01; P5-05 (added, D4) | M |
| SFX-P5-07 | Service layer and CLI v0 | J2 (join) | P5-04, P5-06 | M |
| R2-W3-05 | Mission API op catalog (L0/L1) | J3 (join) | R2-W3-03; P5-07 (added, D7) | M |

```text
P5-01 -+-> P5-02 -> R2-W3-01 -+-> R2-W3-02
       |                      +-> R2-W3-03 (also needs P5-03) -----------> R2-W3-05
       +-> P5-03 ------------+                                               ^
       +-> P5-06 ---------------------------------------> P5-07 ------------+
P5-02, P5-03, R2-W3-01 -> P5-04 -> P5-05 -> R2-W3-04
P5-04, P5-06 -> P5-07
```

Parallel lanes:
- After P5-01: P5-02 ∥ P5-03 ∥ P5-06.
- After R2-W3-01: R2-W3-02 ∥ R2-W3-03 ∥ (P5-04, once P5-03 is also done).
- After P5-05: R2-W3-04 ∥ P5-07 (P5-07 needs only P5-04 and P5-06).
- The DAG is acyclic. Critical path: P5-01 → P5-02 → R2-W3-01 → P5-04 → P5-05 → R2-W3-04.

## 2. Cards

### SFX-P5-01 — Tier-2 package skeleton
- **Rows:** `SFX_WBS:65`.
- **Write set:** `agents/scenario_factory/{__init__.py,pyproject.toml,README.md}`, generated via `intergrax.scaffold new-agent`. Test file: `tests/unit/agents/scenario_factory/test_package_boundaries.py`.
- **Consumes:** tier rules in AGENTS.md; ADR-SFX-002 (`MASTER:499`, workspace and package location).
- **Reuses:** the existing scaffold CLI (`intergrax.scaffold`). No hand-rolled package layout.
- **Tests:** `test_tier_dependency_boundaries`; `tests/unit/agents/test_agents_tier_hygiene.py`; `tests/unit/agents/test_no_pseudo_shared_packages.py`.
- **Acceptance:** boundaries green; the package imports nothing from `applications/`; the `SFX_WBS:65` acceptance is met.
- **Deps / lane:** GATE; L0 (blocks every other card).

### SFX-P5-02 — Contracts CON-01..07
- **Rows:** `SFX_WBS:66`.
- **Write set:** `agents/scenario_factory/contracts/{problem,discovery,specification,resolution,blueprint,integration,testing}.py`. Tests: `tests/unit/agents/scenario_factory/contracts/`.
- **Consumes:** the seven `sfx.*.v1.schema.json` files for CON-01..07 (`SFX_DOCS/design/schemas/`), and `r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md:7-14`.
- **Reuses:** the project contract style (dataclass/pydantic as in existing `agents/` contracts). No private validation framework.
- **Tests:** round-trip per contract; invalid-input rejection with `sfx.error` code and JSON Pointer.
- **Acceptance:** 100% schema round-trip (`SFX_WBS:66`). Contract surface stays open for R2-W3-01 extension fields.
- **Deps / lane:** P5-01; lane A (∥ P5-03, P5-06).

### SFX-P5-03 — Contracts CON-08..17
- **Rows:** `SFX_WBS:67`.
- **Write set:** `agents/scenario_factory/contracts/{handoff,reporting,catalog,session,lifecycle,approval,job,qualification,admission}.py`. Tests: `tests/unit/agents/scenario_factory/contracts/`.
- **Consumes:** the schemas for engineering_handoff_request, run_report, value_report, catalog_entry, session_state, lifecycle_record, approval_ref, job_record, qualification_record, admission_dossier (`SFX_DOCS/design/schemas/`). Engineering handoff semantics: GATE-SEF-CONSUME stays external (`r2/SFX_R2_LIFECYCLE_STAGE_SPEC.md:16`).
- **Reuses:** same as P5-02. The job record only references SEF `EngineeringExecutionRecord` (`MASTER:404`); it does not duplicate it.
- **Tests:** same as P5-02. Admission dossier is not an admission decision (INV-01, REQ-R2-016 context, `R2_READY:40`).
- **Acceptance:** 100% schema round-trip.
- **Deps / lane:** P5-01; lane B (∥ P5-02).

### SFX-P5-06 — Tier-3 host
- **Rows:** `SFX_WBS:70`.
- **Write set:** `applications/scenario_studio_application/{host/factory.py,serving/fastapi_router.py,manifest.py,package.json,pyproject.toml}`. Tests: `tests/unit/applications/scenario_studio_application/`.
- **Outside the stated write set (requires explicit ticket write-set approval):** root `pyproject.toml` (workspace member), `.gitignore` (`node_modules/`), `web/` package-discovery exclusion.
- **Consumes:** ADR-SFX-002 (`MASTER:499`, `applications/<slug>_scenario/` location); P5-01 package.
- **Reuses:** `new-application` scaffold, the LAB profile, `check_application_package`, existing application host patterns (e.g. `applications/local_workspace_application/`). No new serving stack.
- **Tests:** host build; `check_application_package`; host boots in LAB; tier boundaries (applications may import agents).
- **Acceptance:** host boots LAB (`SFX_WBS:70`); `web/` excluded from package discovery.
- **Deps / lane:** P5-01; lane E (∥ P5-02/03).

### R2-W3-01 — Measurable goals in CON-01/03
- **Rows:** `R2_AMEND:54`; `R2_READY:48`; REQ-R2-004 `R2_READY:28`.
- **Write set:** `agents/scenario_factory/contracts/{problem,specification}.py` (amends P5-02 output; same files). Tests: `tests/unit/agents/scenario_factory/contracts/test_measurable_goals.py`.
- **Consumes:** CON-01/03 schemas; R2 contract catalog (`r2/SFX_R2_CONTRACT_CATALOG.md`); validator golden-test requirement in `R2_READY:28`.
- **Reuses:** P5-02 contract base and validation path. No second validator.
- **Tests:** round-trip with goal/acceptance fields; validator golden cases (missing or unmeasurable goal → blocking `sfx.error`).
- **Acceptance:** round-trip green; evidence `.tmp/proof/sfx/R2-W3-01/`.
- **Deps / lane:** canonical = GATE-SFX-ENTRY only (`R2_AMEND:54`); added P5-02 for conflict avoidance (shared write set), see D1. Lane A.

### R2-W3-02 — SourceIntakeManifest (schema only)
- **Rows:** `R2_AMEND:55`; `R2_READY:49`; REQ-R2-005 `R2_READY:29`.
- **Write set:** `agents/scenario_factory/contracts/` (PROPOSED module `source_intake.py`) and schema export entry (via P5-04 tooling once available). Tests: `tests/unit/agents/scenario_factory/contracts/test_source_intake.py`.
- **Consumes:** `SFX_DOCS/design/schemas/proposed/sfx.source_intake_manifest.v1.schema.json` (CON-R2-03).
- **Reuses:** P5-02 contract base. Provenance refs use `runtime/nexus/artifacts/contracts/artifact_ref.py` (SFX-CAP-15, `MASTER:234`). No new provenance store.
- **Tests:** schema validity; provenance and tenant tests (REQ-R2-005); secrets rejected in the manifest (R2 risk).
- **Acceptance:** schema valid; no secret material in manifest fields.
- **Deps / lane:** R2-W3-01 (canonical); lane A2. The W4 consumers (R2-W4-01, SFX-P6 and P7-03) stay out of W3 (see D3).

### R2-W3-03 — AutonomyEnvelope adapters
- **Rows:** `R2_AMEND:56`; `R2_READY:50`; REQ-R2-003 `R2_READY:27`.
- **Write set:** `agents/scenario_factory/mission/envelope.py` (PROPOSED path, anchored to `contracts/lifecycle.py` and `contracts/approval.py`). Tests: `tests/unit/agents/scenario_factory/mission/test_autonomy_envelope.py`.
- **Consumes:** `SFX_DOCS/design/schemas/proposed/sfx.autonomy_envelope.v1.schema.json` (CON-R2-02); `sfx.scenario_lifecycle_record` and `sfx.scenario_approval_ref` (the CON-13 binding; OI-1).
- **Reuses:** `CollaborativeDecisionBindingRepository` (`intergrax/collaborative_work/repository.py:1414`) and `HumanDecisionPersistence` (`intergrax/runtime/human/persistence_contract.py:16`) for grants (`MASTER:227`, CAP-08). Tenant and authorization via the `tenant_security` plane (`MASTER:836`). No second authz or approval store.
- **Tests:** grant deny/expire/revoke; fail-closed budgets; executive-authority negative (record does not itself approve); tenant-crossover deny.
- **Acceptance:** fail-closed budgets; no executive authority in the adapter (R2 risk).
- **Deps / lane:** R2-W3-01 (canonical); added P5-03 (D6, contracts it binds to). Lane C. Risk H: escalate if a new authorization concept would be needed (`/igx-autonomy`).

### SFX-P5-04 — Canonicalizer, schema export, drift test
- **Rows:** `SFX_WBS:68`.
- **Write set:** `agents/scenario_factory/{canonical.py,schemas/*.schema.json}`. Tests: `tests/unit/agents/scenario_factory/{test_schema_drift.py,test_canonical.py}`.
- **Consumes:** `SFX_DOCS/design/SFX_CANONICALIZATION.md` (rules CF-1..CF-11 `:18-24`, determinism scope `:43`, vectors `:68`; RFC 8785 JCS at CF-3); all contracts from P5-02/03 and R2-W3-01.
- **Reuses:** the Collaborative Work content digest (sha256, `ArtifactContentStore`, SFX-CAP-30, `MASTER:249`), so the canonical digest equals the stored content digest (`MASTER:401`). Prefer an existing JCS-capable library if one is already in dependencies; otherwise a minimal in-package implementation, no new vendor (core env freeze).
- **Tests:** canonical vectors; schema drift (exported schemas match the published design schemas); PC-1 basis.
- **Acceptance:** deterministic digests (`SFX_WBS:68`).
- **Deps / lane:** P5-02, P5-03 (canonical, `SFX_WBS:68`); added R2-W3-01 (D2, shared write set). Join J1.

### SFX-P5-05 — Persistence adapters over CW, Session and LR
- **Rows:** `SFX_WBS:69`; REQ-R2-002 `R2_READY:26` (shared with R2-W3-04).
- **Write set:** `agents/scenario_factory/persistence/{work_items,artifacts,lifecycle,decisions,jobs}.py`. Tests: `tests/unit/agents/scenario_factory/persistence/`.
- **Consumes:** `MASTER:394-409` (§7.5 mapping); schemas for lifecycle_record, session_state, job_record; canonical digest from P5-04.
- **Reuses:**
  - Collaborative Work: `WorkItem`, `WorkArtifact`/`WorkArtifactVersion` (repository `:1284`, `:1311`), `ArtifactPublicationRepository` `:1338` (CAS), `ArtifactContentStore` (`content_storage.py:102`, class definition).
  - `SessionManager`/`SessionStorage`; long-running `TaskCheckpoint`; evidence plane (`MASTER:405`).
  - No new store and no new state engine (`MASTER:409`).
- **Tests:** in-memory and SQLite backends; append-only; `publish_version` CAS conflict; tenant-crossover deny; lifecycle FSM transitions are new versions (`MASTER:402`).
- **Acceptance:** append-only, CAS and tenant isolation (`SFX_WBS:69`).
- **Deps / lane:** P5-04 (canonical); lane D. Risk H: CW requalification is REQUALIFICATION_REQUIRED (`MASTER:409`, SFX-P1-03).

### R2-W3-04 — Iteration/eval/compare views
- **Rows:** `R2_AMEND:57`; `R2_READY:51`; REQ-R2-002 `R2_READY:26`, REQ-R2-006 `R2_READY:30`.
- **Write set:** `agents/scenario_factory/persistence/views.py` (PROPOSED path, anchored in P5-05 `persistence/`). Tests: `tests/unit/agents/scenario_factory/persistence/test_mission_views.py`.
- **Consumes:** proposed schemas CON-R2-04 candidate_iteration, CON-R2-05 evaluation_verdict, CON-R2-06 candidate_comparison (`SFX_DOCS/design/schemas/proposed/`).
- **Reuses:** P5-05 adapters only (views and projections over the same `WorkArtifactVersion` rows). No second store (R2 risk).
- **Tests:** CAS; replay (append-only lineage); tenant-crossover deny.
- **Acceptance:** append-only; identical replay yields identical views.
- **Deps / lane:** R2-W3-01 (canonical); added P5-05 (D4: one store, shared write area). Lane D2.

### SFX-P5-07 — Service layer and CLI v0
- **Rows:** `SFX_WBS:71`.
- **Write set:** `agents/scenario_factory/service/*.py`, `applications/scenario_studio_application/cli/__main__.py`. Tests: `tests/unit/agents/scenario_factory/service/`, `tests/unit/applications/scenario_studio_application/test_cli_v0.py`.
- **Consumes:** P5-04 canonicalizer; PC-2 (`SFX_DOCS/design/SFX_CANONICALIZATION.md:62`); `SFX_DOCS/SFX_UX_DESIGN.md:315`.
- **Reuses:** one Tier-2 service function set that all doors call (the CLI parses transport only).
- **Tests:** CLI validate/show/canonicalize; PC-2 identical `sfx.error` code and JSON Pointer; offline (L0/L1), no network.
- **Acceptance:** PC-2 for the CLI (`SFX_WBS:71`).
- **Deps / lane:** P5-04 and P5-06 (canonical); join J2.

### R2-W3-05 — Mission API op catalog (L0/L1 only)
- **Rows:** `R2_AMEND:58`; `R2_READY:52`; REQ-R2-010 `R2_READY:34`.
- **Write set:** `applications/scenario_studio_application/serving/mission_ops.py` (PROPOSED path). Service side: `agents/scenario_factory/service/mission_ops.py` (PROPOSED). Tests: `tests/unit/applications/scenario_studio_application/test_mission_ops_parity.py`.
- **Consumes:** mission_record (CON-R2-01) and autonomy_envelope (CON-R2-02) schemas; `r2/SFX_R2_UX_MISSION_EXTENSION.md:27` (parity); PC-1..6 (`SFX_CANONICALIZATION.md:57-62`).
- **Reuses:** P5-07 service layer. Auth and tenant via `tenant_security`. No new API framework beyond the P5-06 host router.
- **Tests:** PC drift subset; op-catalog digests stable (canonical digest of the catalog); no L2 path reachable from the offline CLI.
- **Acceptance:** parity subset green; digests stable (`R2_AMEND:58`).
- **Deps / lane:** canonical = R2-W3-03 only (`R2_AMEND:58`; `R2_READY:52`). P5-07 is added as a coordinator tightening: the R2 trace column names SFX-P5-07 but the DEPENDENCIES column does not (D7). Join J3. L2 and mission dashboard are out of W3 (R2-W5-04 and R2-W5-07 stay W5); see D5.

## 3. Added dependencies and scope notes (relative to the canonical DAG)

D1, D2, D4, D6 and D7 are added dependencies (conflict avoidance / shared write set). They tighten the canonical DEPENDENCIES columns and do not contradict them. For example, the canonical dependency of R2-W3-01 is GATE-SFX-ENTRY only (`R2_AMEND:54`); the "∥" there is a parallelism hint, which D1 narrows. D3 and D5 are scope limits.

| ID | Canonical | Card DAG | Rationale |
|---|---|---|---|
| D1 | R2-W3-01 deps GATE-SFX-ENTRY only (`R2_AMEND:54`) | added: after SFX-P5-02 | Conflict avoidance / shared write set: it amends the CON-01/03 files that P5-02 creates (R2 trace `SFX-P5-02`). |
| D2 | P5-04 deps P5-02/03 (`SFX_WBS:68`) | added: also R2-W3-01 | Shared write set: schema export and digest vectors would otherwise be computed twice and the drift test would break. |
| D3 | R2-W3-02 traced to SFX-P6 and P7-03 (W4) | scope: schema-only in W3 | Consumers stay W4 (R2-W4-01/03). Avoids pulling W4 scope. |
| D4 | R2-W3-04 deps R2-W3-01 (`R2_AMEND:57`) | added: also P5-05 | Conflict avoidance: views must sit on the P5-05 adapters (one store, shared write area). |
| D5 | R2-W3-05 traced to SFX-P10-01 | scope: W3 limited to L0/L1 | P10 is a later wave; L2 and the web UI are not W3. |
| D6 | R2-W3-03 deps R2-W3-01 (`R2_AMEND:56`) | added: also P5-03 | Shared write area: the lifecycle/approval contracts it binds to (CON-13, OI-1) live in P5-03. |
| D7 | R2-W3-05 deps R2-W3-03 only (`R2_AMEND:58`; `R2_READY:52`) | added: also P5-07 | Coordinator tightening. The P5-07 link appears only in the R2 trace column (`R2_AMEND:58`). The op catalog builds on the P5-07 service layer and CLI, so the same files and service functions are shared. |

## 4. Excluded from these cards

- **SFX-P4-B01** (`scripts/governance/sync_agent_env.py`, `tests/unit/governance/test_agent_env_sync.py`) and **SFX-P4-B02** (`governance/agent-control-plane/role_registry.yaml`, `tests/unit/governance/test_agent_role_routing.py`): in `MASTER:669-670` as W3 rows, but their write sets are outside OD-SFX-04 and outside Tier-2/Tier-3. Separate ticket and approval (`SFX_WBS:24`). They do not block the cards above (P4-B02 deps P4-B01 only).
- W4+ consumers of the W3 contracts (R2-W4-01..07, SFX-P6..P9) and the whole REBIND-W3 step (`MASTER:663`: ECAP delta audit and an independent reviewer session). Run these as a separate ticket after the cards close.

## 5. Open items

- **OI-1:** CON-09..15 and CON-17 numbering is inferred from file order. It must be resolved against the contract catalog before the tickets for P5-03 and R2-W3-03 are cut (the "CON-13" binding).
- **OI-2:** root `pyproject.toml` and `.gitignore` edits (P5-06) need explicit ticket write-set approval.
- **OI-3:** the PROPOSED module paths for R2-W3-02/03/04/05 are not fixed in R2; confirm at the ticket step. They must stay inside the write set above.
- **OI-4:** GATE-SFX-ENTRY preconditions: ARCH-FREEZE CLOSED; ADR-SFX-001..006 Accepted; OD-SFX-05/09/14 signed; inventory re-pinned; GEN set sealed (`MASTER:771`). None is checked here.

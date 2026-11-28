# II-W0-06 — Dependency Adoption Proposal (consolidated preparation)

**Status:** `PROPOSED_PENDING_OPERATOR_AND_AFFECTED_OWNER_ACCEPTANCE`  
**Batch:** `II-W0-C-CONSOLIDATED-FOUNDATION-AND-ADOPTION-CONTRACT-01`
**Harness:** Cursor · Composer · execution-only documentary preparation
**Published preparation binding:** `9e4a306868ed905a5c167ebd71c7c0f8dfdd72` (orchestrator-published; local object resolution not verified at execution time)
**Prior proposal blob (pre-correction):** `3ae33c21eaf38598141ca5bd0944aa172fa7e252`
**Canonical Intelligence master plan blob:** `ce7d248cd43fe2dace182fb6eedf7cdc65b82622`
**Effective authority:** None — this file is a proposal only. It does **not** adopt II-W0-06, amend protected normative sources, open gates, or authorize W1 execution.

**W0-B preservation:** Ticket T-IGX-079-E lifecycle remains `in_progress`. D2/D4/D5 qualification evidence, R2 conditional integration records, and external-domain acceptance residuals are preserved unchanged. W0-B qualification is **not** re-run. R2 annex Git blob `6faef69ebcf52425c07bce6e1ea0275ea7784f6e` matches orchestrator-verified blob; authority-bound normalized digest `3cbe9efab492e966ea6a6ed137a13bba26c79fb54f555c215612e03b831eda4d` (Operator `OD-II-W0-B-R2-QUALIFICATION-01`) remains checkpoint-bound. W0-C preparation is **not** authorized through W0-B ticket execution authority. R2 is **not** modified by this batch.

---

## 1. Proposed global roadmap dependency model

### 1.1 New stage registration (proposal)

| Field | Proposed value |
| --- | --- |
| Stage ID | `INTELLIGENCE-X` |
| Placement | Post-`ARCH-FREEZE` mandatory Intelligence capability program |
| Binding | Subject to approved Foundation acceptance binding per INTELLIGENCE-X master plan §4.1 and strategy `SCOPED_FOUNDATION_ACCEPTANCE` (§6) |
| ARCH-FREEZE predecessors | **Preserve** all existing mandatory `ARCH-FREEZE` predecessors; **do not** add `INTELLIGENCE-X` as a predecessor of `ARCH-FREEZE` |
| Quantifier exclusions (proposal) | Explicitly **exclude** `INTELLIGENCE-X` from the general mandatory-predecessor quantifier of `ARCH-FREEZE` and from the general mandatory-predecessor quantifier of `SCENARIO-GATE` |
| Other predecessors | **Preserve every** existing predecessor except the explicit new-stage exclusion above; **no** unrelated predecessor removal by implication |
| Path B / PROD-Q | **Preserve** existing Path B live qualification restrictions and PROD-Q live-slice exceptions |

### 1.2 Intelligence program gates (reference — unchanged semantics in master plan)

`GATE-II-ENTRY`, `GATE-II-ARCH`, `GATE-II-CORE`, `GATE-II-ADAPTIVE`, `GATE-II-ENTERPRISE`, `GATE-INTELLIGENCE-CONSUME` — **NOT_REACHED** by this proposal.

---

## 2. Proposed SFX dependency overlay

| Rule | Proposal |
| --- | --- |
| `GATE-SFX-ENTRY` | **Preserve** existing predicates (`ARCH-FREEZE` CLOSED; ADR-SFX-001..006; OD-SFX-05/09/14; inventory re-pin; GEN set sealed) |
| Pre-freeze P0–P4 | **Preserve** documentation, design, proposal-only exceptions; **Preserve** HO-2 human submit |
| SEF consumption | **Preserve** existing SEF consumption requirements for `GATE-SFX-FULL` |
| **New (proposal)** | **`SFX-P5+` requires existing `GATE-SFX-ENTRY` predicates and `GATE-INTELLIGENCE-CONSUME`** (additive) |
| R1 / R2 approval records | **Do not modify** historical decisions |
| SFX product / production boundaries | **Preserved** |

---

## 3. Proposed SEF dependency overlay

| Rule | Proposal |
| --- | --- |
| OD-SEF-02 Option 3 | **Preserved** — SEF-X ∥ SCENARIO-READINESS-X after ARCH-FREEZE |
| Independent SEF engineering | **No** Intelligence-adoption prerequisite; **no** graph edge from scoped Intelligence consumption into independent SEF engineering |
| `GATE-SEF-FULL` / `GATE-SEF-CONSUME` | **Preserve** existing predicates |
| **Proposed condition** | Scoped consumption of shared Intelligence capabilities requires **`GATE-INTELLIGENCE-CONSUME`**. Independent SEF engineering does **not**. |

---

## 4. SCENARIO-READINESS-X preservation

- **Preserve** existing eligibility and acceptance conditions.  
- **Do not** add `INTELLIGENCE-X`, SFX completion, or independent SEF completion as a new READINESS predecessor.  
- **Do not** redefine production admission or Path B live gates.
- **Proposed clarification (II-FIND-12, pending acceptance):** `SCENARIO-READINESS-X` remains a required post-freeze predecessor in the authoritative global predecessor set; this proposal does **not** assert it is the **only** global prerequisite.

---

## 5. Orchestrator-verified source bindings (@ preparation contract)

| Source path | Verified blob | Drift |
| --- | --- | --- |
| `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` | `804a0c64b42e748ff4e878245985c06e85323f21` | none |
| `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` | `ce7d248cd43fe2dace182fb6eedf7cdc65b82622` | none |
| `governance/tickets/plans/SFX-MASTER-PLAN.md` | `41650185164180480763dd58dad20da3a9c71624` | none |
| `governance/tickets/plans/ASF-SEF-MASTER-PLAN.md` | `2bb03394ad2f0974db24d297898a0fa0e46b4d36` | none |
| `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md` | `cdca8296fab82f2e2a313e18373f919821495ddd` | none |
| `docs/project/maintainers/qualification/arch_freeze_program/RM499_ENTRY_MAP.md` | `cfff60abd317562c705ad8c1b75a9cecc64ef741` | none |
| `docs/project/maintainers/qualification/arch_freeze_program/MEP-AF2_v2.1.md` | `4a58e89a5325e04d504ed0375b54aa90debef24b` | recorded (no orchestrator pin in contract) |
| `docs/project/maintainers/qualification/arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md` | `ba3b58163342b11313dcfb85be286cdb3dc3f134` | recorded (no orchestrator pin in contract) |

**SOURCE_DRIFT:** `none` on orchestrator-pinned paths.

---

## 6. Foundation acceptance binding preparation (§4.1 finite inventory)

### 6.0 Proposed strategy: `SCOPED_FOUNDATION_ACCEPTANCE`

| Attribute | Value |
| --- | --- |
| Status | `PROPOSED_PENDING_COMPETENT_AUTHORITY` |
| Mandatory AF scope | **Preserve** every mandatory architecture-scoped ARCH-FREEZE predicate; **no** selective RM499 removal; **preserve** Path B live exceptions |
| Predicate classes | Distinguish mandatory architecture criteria, aggregate/composite predicates, restatements, live-only exceptions, historical vs accepted current evidence |
| Duplication | **No** new independent qualification for duplicated criteria; **no** removal of original obligations |
| EQO | Distinguish mandatory inherited AF obligations, Intelligence-relevant EQO obligations, and EQO campaign obligations not independently required for Intelligence entry; **no** automatic global EQO closure or exclusion |

### 6.0.1 Three distinct foundation states (F-W0C-01)

| State | Meaning | Satisfied by this proposal? |
| --- | --- | --- |
| **S1 — Foundation binding definition approved** | Owner-approved **definition** of mandatory Foundation scope (§4.1) | **No** — approval is II-W0-06 deliverable |
| **S2 — Actual mandatory Foundation evidence accepted** | `ARCH-FREEZE` closure + authorized acceptance of every bound criterion | **No** — prerequisite of `GATE-II-ENTRY`; not required for II-W0-06 documentary closure |
| **S3 — GATE-II-ENTRY eligibility** | S2 + compatible baseline and execution authority | **No** — gates `NOT_REACHED` |

**Separation rule:** S1 fixes the predicate, not satisfaction. Documentary II-W0-06 closure may complete at S1 without S2/S3.

### 6.1 Evidence schema (field contract)

Fields per row: Criterion ID; canonical definition reference (or `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR`); source SHA/blob; accountable owner (`PENDING` unless bound); required verdict; existing recorded verdict; evidence locator; exact evidence SHA or `PENDING`; scope limitation; authority record; proposed Intelligence applicability (`PENDING_ORCHESTRATOR_SCOPE_DECISION` default).

### 6.2 RM499 mandatory criterion IDs (46 rows)

Mechanical enumeration from canonical `RM499_ENTRY_MAP.md` @ `cfff60abd317562c705ad8c1b75a9cecc64ef741`. Shared schema overlay: source blob `cfff60abd317562c705ad8c1b75a9cecc64ef741`; owners/verdicts/evidence SHA `PENDING` unless noted in map status (planning record — **not** certification).

| ID | Map status | Closing node(s) (from map) | Evidence locator (map citation) | Scope limitation |
| --- | --- | --- | --- | --- |
| RM499-P1 | OPEN | composite via M18–M24 | roadmap stage labels @332c5217c | — |
| RM499-P2 | OPEN | T-B7-TEN-REVAL; PT-Q07; PT-Q04; T-AF2-RW-TENANT | checklist FRZ-TEN @332c5217c | — |
| RM499-M01 | OPEN | PT-D09; section 3/5 nodes | roadmap ledger @332c5217c | — |
| RM499-M02 | OPEN | T-B7-PROMOTE-*; PT-D10; T-AF2-REQUAL-HIST-PASS | checklist 225 rows @332c5217c | Path B live-scoped OPEN allowed |
| RM499-M03 | OPEN | PT-D02; PT-R01–R03; EDER; T-B7-PROMOTE-DEBT | FRZ-DEBT @332c5217c | — |
| RM499-M04 | OPEN | T-AF2-REQUAL-HIST-PASS; PT-Q12; PT-Q13 | FRZ-HRN; HARNESS-FINAL | — |
| RM499-M05 | OPEN | T-AF2-REQUAL-HIST-PASS; PT-Q12; PT-Q13 | HARNESS_TOP_TIER_GAP_AUDIT | — |
| RM499-M06 | OPEN | PT-WA; PT-G01; PT-S06; T-AF2-RED-CLASSES | KNOWN_RED_REGISTER; diagnostics | — |
| RM499-M07 | OPEN | PT-D01; PT-D05–D12; T-B7-PROMOTE-DOC | MEP-AF2 section D | — |
| RM499-M08 | OPEN | T-AF2-MANIFESTS; PT-G02; T-B7-PROMOTE-CTR | FIND-AF2-20 | — |
| RM499-M09 | OPEN | PT-Q04; T-B7-CMP-REVAL; PT-Q12 | checklist FRZ-CMP | — |
| RM499-M10.1 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | EBH_5 / ROADMAP_REPLAY_X 2.1 | — |
| RM499-M10.2 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.2 artefacts | — |
| RM499-M10.3 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.3 artefacts | — |
| RM499-M10.4 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.4 artefacts | — |
| RM499-M10.5 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.5 artefacts | — |
| RM499-M10.6 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.6 artefacts | — |
| RM499-M10.7 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.7 artefacts | — |
| RM499-M10.A | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | EBH_5_SQLITE_ANNEX | — |
| RM499-M11 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN; PT-Q05 | S1 diagnostic | — |
| RM499-M12 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN; T-B7-PROMOTE-RPL | FRZ-RPL | — |
| RM499-M13 | OPEN | PT-D03; PT-D09; PT-AUD-DOC | roadmap SKILL-X L487 | — |
| RM499-M14 | OPEN | PT-Q08; PT-D03; PT-D09 | roadmap TOOL-LIFE-X L488 | — |
| RM499-M15 | OPEN | PT-Q09; T-AF2-VBN-DOSSIER | roadmap DIST-SCALE-X L489 | — |
| RM499-M16 | EVIDENCED | PT-Q05 | roadmap DUP-X L492 | — |
| RM499-M17 | OPEN | PT-Q04; PT-Q05; PT-PB; PT-Q11 | ROADMAP-REPLAY-X counters | — |
| RM499-M18 | OPEN | PT-Q11; PT-D09–D11 | EBH-7 L494 | — |
| RM499-M19 | EVIDENCED | T-AF2-REQUAL-HIST-PASS | EVOL-X L495 | — |
| RM499-M20 | OPEN | PT-Q04; PT-Q05; PT-PB | diagnostic counters | — |
| RM499-M21 | OPEN | PT-Q04; PT-Q05; PT-PB | replay blockers | — |
| RM499-M22 | EVIDENCED | — | ENT-AUDIT-X handoff | — |
| RM499-M23 | EVIDENCED | T-AF2-RW-TENANT; PT-Q07 | MCP-SERVER-X handoff | — |
| RM499-M24 | EVIDENCED | T-AF2-RW-* residuals | PDC handoff | — |
| RM499-M25a | OPEN | PT-Q13; T-B7-ECAP-2C | enterprise audit @ FREEZE SHA | — |
| RM499-M25b | OPEN | PT-Q13; T-B7-ECAP-2C | (same) | — |
| RM499-M25c | OPEN | PT-Q13; T-B7-ECAP-2C | (same) | — |
| RM499-M25d | OPEN | PT-Q13; T-B7-ECAP-2C | (same) | — |
| RM499-M25e | OPEN | PT-Q13; T-B7-ECAP-2C | (same) | — |
| RM499-M25f | OPEN | PT-Q13; T-B7-ECAP-2C | (same) | — |
| RM499-M26 | OPEN | T-AF2-ENT-BASELINE-* | OD_ENT_01.json | — |
| RM499-M27 | OPEN | T-B7-PROMOTE-SEC/REL/PRD; PT-Q07 | FRZ-SEC/REL/PRD/TEN | — |
| RM499-M28 | OPEN | T-AF2-MANIFESTS | FIND-AF2-20 | — |
| RM499-M29 | OPEN | T-AF2-RED-CLASSES; PT-Q03; PT-Q12–Q13 | regression dispatch | — |
| RM499-M30 | OPEN | PT-D02; PT-R01–R03; T-B7-PROMOTE-DEBT | EDER | — |
| RM499-M31 | OPEN | T-B7-PFP-ACTIVATE; T-B7-PFP-VERIFY | post-freeze policy | — |
| RM499-PB1 | OPEN | same as M01/M02 | Path B dimension A restatement | Path B live exception preserved |

### 6.3 EQO C01–C25 inventory (@ `cdca8296fab82f2e2a313e18373f919821495ddd`)

| ID | Canonical definition reference | Existing recorded verdict | Evidence locator | Exact evidence SHA | Proposed Intelligence applicability |
| --- | --- | --- | --- | --- | --- |
| C01 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | 240 IDs enumerated; disposition incomplete | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C02 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | WB01–07,09–12 W3_CLS @ wave-5 | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C03 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | WB05 EXE @ 28c27cb | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C04 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | C-04 replay BLOCKED @ TRAIN_PIN | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C05 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | E-02 report @ DOC_PIN | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C06 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | 225 FRZ; 109 OPEN | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C07 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_MET | 2 open BLOCKER severity | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C08 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | WB02 tenant pytest @ TRAIN_PIN | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C09 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_MET | FCS/M3 not reached | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C10 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_MET | Train delta not fully replayed | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C11 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | Dossier A pinned | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C12 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | PASS_SCOPED documented | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C13 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_VERIFIED | — | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C14 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | KR-01..28 classified | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C15 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_VERIFIED | — | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C16 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_VERIFIED | Green replay missing; PR #680 lineage | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C17 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_VERIFIED | — | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C18 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | Owners proposed not confirmed | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C19 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | IIAC_POLICY_ACTIVATION IN_FORCE | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C20 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | Reproducibility partial | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C21 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | W2 train verify partial | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C22 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_VERIFIED | — | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C23 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | PARTIALLY_MET | WBS ↔ train tickets | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C24 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_MET | Program closure blocked | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |
| C25 | `NORMATIVE_DEFINITION_REQUIRED_FROM_ORCHESTRATOR` | NOT_MET | Terminal criterion not met | PENDING | PENDING_ORCHESTRATOR_SCOPE_DECISION |

Do **not** infer criterion meaning from status summaries alone. Source SHA `cdca8296fab82f2e2a313e18373f919821495ddd`; accountable owner and authority record `PENDING` for all rows.

---

## 7. Cross-program reconciliation records

### 7.1 II-FIND-11 (SFX R2 canonical overlay ticket)

| Field | Value |
| --- | --- |
| Ticket | `governance/tickets/T-IGX-070-C.md` — **not modified** |
| Lifecycle | `plan_pending` |
| Recorded plan digest | `5b15f41e141c81c2de980d8e4312f3d3039c483a0a1c316e0e7c491a5928f19f` |
| G2 delegation expected digest | `7c039ad2c00db38b6a1e0ac8f0feca204cfd39c4805efc584c4aaa92752e9925` per `DELEGATION-SFX-R2-070-C-PLAN-APPROVAL.md` |
| Signed OD-SFX-R2 record | preserved |
| Historical G2 publication | `f33501780a62ae82a718834b6521adc856ec9bfb` |

**Disposition:** Preserve signed decisions and historical records; **do not** restore approval from another commit without explicit authority; **do not** modify T-IGX-070-C in this batch.

### 7.2 II-FIND-12 (READINESS vs global quantifier)

| Authority | Statement |
| --- | --- |
| Global roadmap §2.0.3 / L503 `SCENARIO-GATE` | Multiple mandatory predecessors including `SCENARIO-READINESS-X`, `ROADMAP-REPLAY-X`, `DIST-SCALE-X`, `ENT-AUDIT-X`, … — not ARCH-FREEZE alone |
| `SFX_WAVE6_ENTRY_DECISION_PACKET.md` §4 item 4 | READINESS fast-start described as **sole mandatory predecessor of `SCENARIO-GATE`** upon ARCH-FREEZE CLOSED (parallel with SEF-W1 and SFX-W3) |

**Disposition:** `PENDING_GLOBAL_ROADMAP_AND_SFX_OWNER_RECONCILIATION`. **Preserve** the complete existing global predecessor set. **Proposed clarification:** treat `SCENARIO-READINESS-X` as a **required** post-freeze predecessor **without** asserting it is the **only** global prerequisite. No unrelated predecessor removal.

---

## 8. Proposed Intelligence-specific dependency graph

### 8.1 Strategic subgraph (cross-program consumption)

```mermaid
flowchart TD
  AFC[ARCH-FREEZE closure] --> S2[S2: mandatory Foundation evidence accepted]
  S1[S1: approved Foundation binding definition] --> S1A[Acceptance against bound finite §4.1 criteria]
  S1A --> GIE[GATE-II-ENTRY eligibility]
  S2 --> GIE
  AFC --> S2
  GIE --> W1[Executable W1]
  W0D[W0 completion + execution authority] --> W1
  W0D --> GIA[GATE-II-ARCH eligibility]
  W1 --> GIA
  ENV[Qualified environment] --> W2[Executable W2]
  GIA --> W2
  W9P[W9-01..07 + AC-01..13 + AC-14 independent + authorized gate decision] --> GIC[GATE-INTELLIGENCE-CONSUME record]
  GIC --> W908[II-W9-08 + AC-14 record completion]
  W908 --> EXITW9[EXIT-W9]
  GSX[GATE-SFX-ENTRY + existing SFX predicates] --> SP5[SFX-P5+ eligibility]
  GIC --> SP5
  GIC --> SEFCON[Scoped SEF Intelligence consumption]
  SEFIND[Independent SEF engineering]
```

**F-W0C-02:** No edge from scoped Intelligence consumption or `GATE-INTELLIGENCE-CONSUME` into `Independent SEF engineering`.

### 8.2 Canonical W1–W9 wave chain (master plan §5.2)

W0→W1 (`GATE-II-ENTRY`); W1→W2 (`GATE-II-ARCH` + qualified environment); W2→W3; W3→W4; W2–W4→`GATE-II-CORE`; W5→W6→W7→`GATE-II-ADAPTIVE`; W8→`GATE-II-ENTERPRISE`; W9 consumer closure per §8.3.

**Structural critical path (§6.2):** `II-W0-01 → … → II-W0-06 → II-W1-01 → … → II-W9-07 → II-W9-08`.

### 8.3 Consumer-gate eligibility (master plan §5.1 — F-W0C-03)

1. II-W9-01..07 complete. 2. II-AC-01..13 accepted. 3. II-AC-14 independent component accepted. 4. Authorized consumer-gate decision. 5. Gate **record** completes II-AC-14 and II-W9-08. 6. EXIT-W9 afterward. **`GATE-INTELLIGENCE-CONSUME` is not a prerequisite of II-W9-08.** W0-06 documentary closure does **not** require actual gate satisfaction.

### 8.4 Cycle check

**No Intelligence-specific cycle detected** under §6.0.1 and §8.3. Cross-program DAG acceptance pending II-FIND-11/12.

---

## 9. Consolidated authority packet (decision preparation — not approval)

### 9.0 Mandatory authority sequence (normative order)

1. Source recovery (EQO canonical definitions, SFX historical approval evidence, existing EC accounting).
2. Exact Foundation and EQO scope definition (S1 manifest, per-row C01–C25 applicability).
3. Affected-owner acceptance (AF/EQO, SFX, SEF, roadmap, reconciliation owners).
4. Exact plan and Operator approval (`PLAN_T-IGX-079-F` digest-bound).
5. Authorized implementation of documentary amendments only (no executable W1).
6. Candidate-bound qualification on the implemented candidate SHA.
7. Independent pre-publication review where required (not formal G6).
8. Canonical `quality_gate` and authorized publication.
9. Authorized `ready_for_audit` handoff.
10. Formal independent G6 on the published candidate.
11. Operator closure and execution-register reconciliation.

Pre-implementation plan review (rows 1–4 and 7) is distinct from formal G6 (step 10). No G6 verdict before an implemented, qualified candidate exists.

### 9.1 Decision preparation matrix (acyclic predecessors)

| # | Topic | Requested decision | Competent authority | Existing approval | Permitted scope | Non-grants | Depends on |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | W0-B EVOL-X A8 | A8 disposition for W0-B evidence | EVOL-X owner | PENDING | Record only | No II-W0-06 adoption | — |
| 2 | W0-B TEN-IDENTITY/FINAL | Tenant owner acceptance | TENANT-X owners | PENDING | Owner verdict | Operator ≠ domain owner | — |
| 3 | W0-B ENT-A-PRD-01 | Production-gate disposition | ENT-AUDIT-X owner | PENDING | Tool bundle resolution | No production admission | — |
| 4 | W0-C source recovery | Bind canonical EQO C01–C25 sources and SFX reconciliation inputs | EQO + governance | PENDING | Evidence record | No applicability invention | — |
| 5 | W0-C Foundation scope | Approve `SCOPED_FOUNDATION_ACCEPTANCE` manifest | Operator + AF/EQO owners | PENDING | S1 predicate | Not S2/S3 | 4 |
| 6 | W0-C EQO applicability | Per-row C01–C25 inclusion | EQO + Operator | PENDING | Row table | No assume-all/none | 5 |
| 7 | W0-C global roadmap | Register INTELLIGENCE-X stage | Roadmap authority | PENDING | Normative edit later | No unrelated removal | 5,6 |
| 8 | W0-C SFX overlay | P5+ consume gate additive rule | SFX owner | PENDING (R1/R2 kept) | Plan overlay | No SFX impl | 7 |
| 9 | W0-C SEF overlay | Scoped consume vs independent eng. | SEF owner | PENDING | Plan overlay | No SEF→II edge | 7 |
| 10 | II-FIND-11 | Reconcile T-IGX-070-C digests | SFX + governance | OD signed; ticket pending | Reconciliation | No backdate | 8 |
| 11 | II-FIND-12 | READINESS vs quantifier | Roadmap + SFX | PENDING | Predecessor set | Not sole-predecessor claim | 7 |
| 12 | Plan approval | Approve `PLAN_T-IGX-079-F` digest | Operator | PENDING | Preparation batch | Not executable until approved | 5–11 |
| 13 | Documentary implementation | Authorized normative amendments | Implementer + owners | PENDING | Plan write-set | No product code | 12 |
| 14 | Candidate qualification | Candidate-bound checks | Tester | PENDING | Q-plan contract | No self-certification | 13 |
| 15 | Pre-publication review | Independent documentary review | Reviewer | PENDING | Scoped verdict | Not formal G6 | 14 |
| 16 | Publication gate | `quality_gate` + push | Implementer | PENDING | Authorized paths | No force-push | 15 |
| 17 | Audit handoff | `ready_for_audit` authorization | Operator | PENDING | Handoff record | Implementer no PASS | 16 |
| 18 | Formal G6 | Independent G6 on II-W0-06 | Auditor + Operator | PENDING | Verdict | Before candidate: forbidden | 17 |
| 19 | Operator closure | Ticket/package closure | Operator | PENDING | Closure record | No W1 open | 18 |

---

## 10. Consolidated documentary validation

| Check | Result |
| --- | --- |
| F-W0C-01 predicate/satisfaction separation | PASS |
| F-W0C-02 no Intelligence→independent SEF edge | PASS |
| F-W0C-03 consumer-gate anti-cycle | PASS |
| Graph cycle (Intelligence subgraph) | PASS |
| G6 sequence (§9.0; G6 after qualified candidate) | PASS |
| Historical approval / normative source / product code | **UNCHANGED** |
| Orchestrator bindings §5 | PASS |

---

## 11. Terminal preparation state

`W0_C_CONSOLIDATED_ADOPTION_CONTRACT_PREPARED_PENDING_EXACT_SCOPE_AND_AUTHORITY`

**Residual authority:** §9 matrix. **Next eligible action:** authority decisions and authorized overlays — **not** in this batch.

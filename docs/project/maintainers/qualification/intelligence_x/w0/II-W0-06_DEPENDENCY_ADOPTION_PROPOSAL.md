# II-W0-06 — Dependency Adoption Proposal (consolidated preparation)

**Status:** `PROPOSED_PENDING_OPERATOR_AND_AFFECTED_OWNER_ACCEPTANCE`  
**Batch:** `II-W0-C-CONSOLIDATED-DEPENDENCY-PREPARATION-01`  
**Harness:** Cursor · Composer · execution-only documentary preparation  
**Checkpoint basis:** `b1768eaddb01627f84f09592449e39cec386b717` (ancestor of `development` HEAD verified 2026-11-28)  
**Effective authority:** None — this file is a proposal only. It does **not** adopt II-W0-06, amend protected normative sources, open gates, or authorize W1 execution.

**W0-B preservation:** Ticket T-IGX-079-E lifecycle remains `in_progress`. D2/D4/D5 qualification evidence, R2 conditional integration records, and external-domain acceptance residuals are preserved unchanged. W0-B qualification is **not** re-run. R2 annex Git blob `6faef69ebcf52425c07bce6e1ea0275ea7784f6e` matches orchestrator-verified blob; authority-bound normalized digest `3cbe9efab492e966ea6a6ed137a13bba26c79fb54f555c215612e03b831eda4d` (Operator `OD-II-W0-B-R2-QUALIFICATION-01`) remains checkpoint-bound. A previously reported live file digest `146c2fef577fcb180dba3de54bfd57abaaf66fde874501c261140aa587c95355` does **not** match the independently verified remote artifact identity; R2 effective qualification authority stays checkpoint-bound, not annex-drift-bound. R2 is **not** modified by this batch.

---

## 1. Proposed global roadmap dependency model

### 1.1 New stage registration (proposal)

| Field | Proposed value |
| --- | --- |
| Stage ID | `INTELLIGENCE-X` |
| Placement | Post-`ARCH-FREEZE` mandatory Intelligence capability program |
| Binding | Subject to approved Foundation acceptance binding per INTELLIGENCE-X master plan §4.1 (finite criteria manifest — §4 below) |
| ARCH-FREEZE predecessors | **Preserve** all existing mandatory `ARCH-FREEZE` predecessors; **do not** add `INTELLIGENCE-X` as a predecessor of `ARCH-FREEZE` |
| Quantifier exclusions (proposal) | Explicitly **exclude** `INTELLIGENCE-X` from the general mandatory-predecessor quantifier of `ARCH-FREEZE` and from the general mandatory-predecessor quantifier of `SCENARIO-GATE` |
| Other predecessors | **No change by implication** to any other stage predecessor set |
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
| **New (proposal)** | `SFX-P5+` requires **`GATE-INTELLIGENCE-CONSUME`** **in addition to** all applicable existing entry predicates |
| R1 / R2 approval records | **Do not modify** |
| SFX implementation | **Not authorized** by this proposal |

---

## 3. Proposed SEF dependency overlay

| Rule | Proposal |
| --- | --- |
| OD-SEF-02 Option 3 | **Preserved** — SEF-X ∥ SCENARIO-READINESS-X after ARCH-FREEZE |
| Independent SEF engineering | **Preserved** — no Intelligence completion dependency on independent SEF work |
| `GATE-SEF-FULL` / `GATE-SEF-CONSUME` | **Preserve** existing predicates |
| Intelligence consumer gate | Applies **only** to shared Intelligence adoption (scoped SEF consumption of Intelligence artifacts), not to independent SEF certification path |

---

## 4. SCENARIO-READINESS-X preservation

- **Preserve** existing eligibility and acceptance conditions.  
- **Do not** add `INTELLIGENCE-X`, SFX completion, or independent SEF completion as a new READINESS predecessor.  
- **Do not** redefine production admission or Path B live gates.

---

## 5. Orchestrator-verified source bindings (@ `development` HEAD preparation)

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

Mechanical enumeration from canonical `RM499_ENTRY_MAP.md` @ `cfff60abd317562c705ad8c1b75a9cecc64ef741` (base roadmap pin inside map: `332c5217c390202a911ad5592e88a8f366845587`). Map status vocabulary: `OPEN` / `EVIDENCED` (planning record — **not** certification). No historical PASS is automatically accepted as current evidence for Intelligence Foundation binding.

### 6.1 RM499 mandatory criterion IDs (46 rows)

| ID | Map status | Closing node(s) (from map) | Evidence locator (map citation) |
| --- | --- | --- | --- |
| RM499-P1 | OPEN | composite via M18–M24 | roadmap stage labels @332c5217c |
| RM499-P2 | OPEN | T-B7-TEN-REVAL; PT-Q07; PT-Q04; T-AF2-RW-TENANT | checklist FRZ-TEN @332c5217c |
| RM499-M01 | OPEN | PT-D09; section 3/5 nodes | roadmap ledger @332c5217c |
| RM499-M02 | OPEN | T-B7-PROMOTE-*; PT-D10; T-AF2-REQUAL-HIST-PASS | checklist 225 rows @332c5217c |
| RM499-M03 | OPEN | PT-D02; PT-R01–R03; EDER; T-B7-PROMOTE-DEBT | FRZ-DEBT @332c5217c |
| RM499-M04 | OPEN | T-AF2-REQUAL-HIST-PASS; PT-Q12; PT-Q13 | FRZ-HRN; HARNESS-FINAL |
| RM499-M05 | OPEN | T-AF2-REQUAL-HIST-PASS; PT-Q12; PT-Q13 | HARNESS_TOP_TIER_GAP_AUDIT |
| RM499-M06 | OPEN | PT-WA; PT-G01; PT-S06; T-AF2-RED-CLASSES | KNOWN_RED_REGISTER; diagnostics |
| RM499-M07 | OPEN | PT-D01; PT-D05–D12; T-B7-PROMOTE-DOC | MEP-AF2 section D |
| RM499-M08 | OPEN | T-AF2-MANIFESTS; PT-G02; T-B7-PROMOTE-CTR | FIND-AF2-20 |
| RM499-M09 | OPEN | PT-Q04; T-B7-CMP-REVAL; PT-Q12 | checklist FRZ-CMP |
| RM499-M10.1 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | EBH_5 / ROADMAP_REPLAY_X 2.1 |
| RM499-M10.2 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.2 artefacts |
| RM499-M10.3 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.3 artefacts |
| RM499-M10.4 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.4 artefacts |
| RM499-M10.5 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.5 artefacts |
| RM499-M10.6 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.6 artefacts |
| RM499-M10.7 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | 2.7 artefacts |
| RM499-M10.A | OPEN | T-AF2-VBN-DOSSIER; PT-VBN | EBH_5_SQLITE_ANNEX |
| RM499-M11 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN; PT-Q05 | S1 diagnostic |
| RM499-M12 | OPEN | T-AF2-VBN-DOSSIER; PT-VBN; T-B7-PROMOTE-RPL | FRZ-RPL |
| RM499-M13 | OPEN | PT-D03; PT-D09; PT-AUD-DOC | roadmap SKILL-X L487 |
| RM499-M14 | OPEN | PT-Q08; PT-D03; PT-D09 | roadmap TOOL-LIFE-X L488 |
| RM499-M15 | OPEN | PT-Q09; T-AF2-VBN-DOSSIER | roadmap DIST-SCALE-X L489 |
| RM499-M16 | EVIDENCED | PT-Q05 | roadmap DUP-X L492 |
| RM499-M17 | OPEN | PT-Q04; PT-Q05; PT-PB; PT-Q11 | ROADMAP-REPLAY-X counters |
| RM499-M18 | OPEN | PT-Q11; PT-D09–D11 | EBH-7 L494 |
| RM499-M19 | EVIDENCED | T-AF2-REQUAL-HIST-PASS | EVOL-X L495 |
| RM499-M20 | OPEN | PT-Q04; PT-Q05; PT-PB | diagnostic counters |
| RM499-M21 | OPEN | PT-Q04; PT-Q05; PT-PB | replay blockers |
| RM499-M22 | EVIDENCED | — | ENT-AUDIT-X handoff |
| RM499-M23 | EVIDENCED | T-AF2-RW-TENANT; PT-Q07 | MCP-SERVER-X handoff |
| RM499-M24 | EVIDENCED | T-AF2-RW-* residuals | PDC handoff |
| RM499-M25a | OPEN | PT-Q13; T-B7-ECAP-2C | enterprise audit @ FREEZE SHA |
| RM499-M25b | OPEN | PT-Q13; T-B7-ECAP-2C | (same) |
| RM499-M25c | OPEN | PT-Q13; T-B7-ECAP-2C | (same) |
| RM499-M25d | OPEN | PT-Q13; T-B7-ECAP-2C | (same) |
| RM499-M25e | OPEN | PT-Q13; T-B7-ECAP-2C | (same) |
| RM499-M25f | OPEN | PT-Q13; T-B7-ECAP-2C | (same) |
| RM499-M26 | OPEN | T-AF2-ENT-BASELINE-* | OD_ENT_01.json |
| RM499-M27 | OPEN | T-B7-PROMOTE-SEC/REL/PRD; PT-Q07 | FRZ-SEC/REL/PRD/TEN |
| RM499-M28 | OPEN | T-AF2-MANIFESTS | FIND-AF2-20 |
| RM499-M29 | OPEN | T-AF2-RED-CLASSES; PT-Q03; PT-Q12–Q13 | regression dispatch |
| RM499-M30 | OPEN | PT-D02; PT-R01–R03; T-B7-PROMOTE-DEBT | EDER |
| RM499-M31 | OPEN | T-B7-PFP-ACTIVATE; T-B7-PFP-VERIFY | post-freeze policy |
| RM499-PB1 | OPEN | same as M01/M02 | Path B dimension A restatement |

**Intelligence Foundation scope decision:** Which RM499 rows become mandatory Intelligence prerequisites is **deferred** — binding approval fixes the predicate, not satisfaction (master plan §4.1).

### 6.2 EQO C01–C25 inventory (@ `cdca8296fab82f2e2a313e18373f919821495ddd`)

| ID | Recorded verdict | Evidence locator |
| --- | --- | --- |
| C01 | PARTIALLY_MET | 240 IDs enumerated; disposition incomplete |
| C02 | PARTIALLY_MET | WB01–07,09–12 W3_CLS @ wave-5 |
| C03 | PARTIALLY_MET | WB05 EXE @ 28c27cb |
| C04 | PARTIALLY_MET | C-04 replay BLOCKED @ TRAIN_PIN |
| C05 | PARTIALLY_MET | E-02 report @ DOC_PIN |
| C06 | PARTIALLY_MET | 225 FRZ; 109 OPEN |
| C07 | NOT_MET | 2 open BLOCKER severity |
| C08 | PARTIALLY_MET | WB02 tenant pytest @ TRAIN_PIN |
| C09 | NOT_MET | FCS/M3 not reached |
| C10 | NOT_MET | Train delta not fully replayed |
| C11 | PARTIALLY_MET | Dossier A pinned |
| C12 | PARTIALLY_MET | PASS_SCOPED documented |
| C13 | NOT_VERIFIED | — |
| C14 | PARTIALLY_MET | KR-01..28 classified |
| C15 | NOT_VERIFIED | — |
| C16 | NOT_VERIFIED | Green replay missing; PR #680 lineage |
| C17 | NOT_VERIFIED | — |
| C18 | PARTIALLY_MET | Owners proposed not confirmed |
| C19 | PARTIALLY_MET | IIAC_POLICY_ACTIVATION IN_FORCE |
| C20 | PARTIALLY_MET | Reproducibility partial |
| C21 | PARTIALLY_MET | W2 train verify partial |
| C22 | NOT_VERIFIED | — |
| C23 | PARTIALLY_MET | WBS ↔ train tickets |
| C24 | NOT_MET | Program closure blocked |
| C25 | NOT_MET | Terminal criterion not met |

**EQO inclusion in Intelligence Foundation binding:** `PENDING_ORCHESTRATOR_SCOPE_DECISION` for **each** of C01–C25 (no assume-all / assume-none).

---

## 7. Cross-program reconciliation records

### 7.1 II-FIND-11 (SFX R2 canonical overlay ticket)

| Field | Value |
| --- | --- |
| Ticket | `governance/tickets/T-IGX-070-C.md` @ blob `5bcbbb85ef424b25182d08969412b3ee3e619ecc` |
| Lifecycle | `plan_pending` |
| Recorded plan digest | `5b15f41e141c81c2de980d8e4312f3d3039c483a0a1c316e0e7c491a5928f19f` |
| G2 delegation expected digest | `7c039ad2c00db38b6a1e0ac8f0feca204cfd39c4805efc584c4aaa92752e9925` per `DELEGATION-SFX-R2-070-C-PLAN-APPROVAL.md` |
| Signed OD-SFX-R2 record blob | `7f6022b36445d55647eeaabc398cac9216398e4d` |
| Historical G2 publication referenced | `f33501780a62ae82a718834b6521adc856ec9bfb` |

**Inconsistency:** Ticket remains `plan_pending` without Operator `Approved:` line while delegation names a different approved digest than the ticket records; signed OD references historical G2 publication not reconciled to current ticket lifecycle. **Disposition:** Preserve signed decisions; **do not** restore or manufacture approval without separate SFX authority.

### 7.2 II-FIND-12 (READINESS vs global quantifier)

| Authority | Statement |
| --- | --- |
| Global roadmap §2.0.3 / L503 `SCENARIO-GATE` | Multiple mandatory predecessors including `SCENARIO-READINESS-X`, `ROADMAP-REPLAY-X`, `DIST-SCALE-X`, `ENT-AUDIT-X`, … — not ARCH-FREEZE alone |
| `SFX_WAVE6_ENTRY_DECISION_PACKET.md` §4 item 4 | READINESS fast-start described as **sole mandatory predecessor of `SCENARIO-GATE`** upon ARCH-FREEZE CLOSED (parallel with SEF-W1 and SFX-W3) |

**Disposition:** `PENDING_GLOBAL_ROADMAP_AND_SFX_OWNER_RECONCILIATION`. Proposed Intelligence dependency amendment **must preserve** the authoritative pre-existing predecessor set; this proposal does **not** decide which unrelated stages are removed from that set.

---

## 8. Proposed Intelligence-specific dependency graph

```mermaid
flowchart TD
  AFC[ARCH-FREEZE closure] --> GIE[GATE-II-ENTRY eligibility]
  FAB[Approved Foundation criteria acceptance binding] --> GIE
  GIE --> W1[Executable W1]
  W0D[W0 completion + execution authority] --> W1
  W0D --> GIA[GATE-II-ARCH eligibility]
  W1 --> GIA
  ENV[Qualified environment] --> W2[Executable W2]
  GIA --> W2
  W9Q[W9 independent qualification + authorized consumer-gate decision] --> GIC[GATE-INTELLIGENCE-CONSUME]
  GSX[GATE-SFX-ENTRY + existing SFX predicates] --> SP5[SFX-P5+ eligibility]
  GIC --> SP5
  GIC --> SEFI[Scoped SEF Intelligence adoption]
  SEFI -.->|independent path preserved| SEFIND[Independent SEF engineering]
```

### 8.1 Intelligence-specific edges (proposal text)

1. `ARCH-FREEZE` closure → `GATE-II-ENTRY` eligibility.  
2. Approved Foundation criteria acceptance → `GATE-II-ENTRY` eligibility.  
3. W0 completion + `GATE-II-ENTRY` + execution authority → executable W1.  
4. W0/W1 completion + `GATE-II-ARCH` + qualified environment → W2.  
5. W9 independent qualification and authorized consumer-gate decision → `GATE-INTELLIGENCE-CONSUME`.  
6. Existing applicable SFX entry conditions + `GATE-INTELLIGENCE-CONSUME` → SFX-P5+.  
7. `GATE-INTELLIGENCE-CONSUME` → scoped SEF Intelligence adoption (independent SEF work preserved).  
8. **Preserve** existing `SCENARIO-GATE` predecessors (no reduction claimed here).

### 8.2 Cycle check (Intelligence-specific subgraph only)

Directed edges among `{ARCH-FREEZE, Foundation binding approval, GATE-II-*, W0–W9, GATE-INTELLIGENCE-CONSUME, SFX-P5+, scoped SEF adoption}` form an acyclic partial order when Foundation binding is treated as an approval artifact parallel to AF closure evidence (master plan §4.1: binding may precede criterion satisfaction). **No Intelligence-specific cycle detected.**

### 8.3 Cross-program residuals

Complete cross-program DAG acceptance is **not claimed** until II-FIND-11/12 reconciliations and authoritative predecessor sets are settled.

---

## 9. Preparation validation attestation (proportional)

| Check | Result |
| --- | --- |
| Orchestrator source bindings | PASS — zero drift on pinned blobs |
| RM499 + EQO inventories present | PASS — mechanical enumeration |
| New effective dependency active | **NONE** — proposal only |
| Historical approval modified | **NONE** |
| Product-code delta | **ZERO** in this batch |
| Protected normative docs modified | **NONE** (roadmap, SFX/SEF plans, AF ledger, EQO matrix untouched) |
| II-W0-06 implementation authorized | **NO** |

---

## 10. Terminal preparation state

`W0_C_CONSOLIDATED_DEPENDENCY_PROPOSAL_PREPARED_PENDING_SCOPE_AND_OWNER_ACCEPTANCE`

**Residual authority:** Operator + affected AF/EQO/SFX/SEF/roadmap owners for scope decisions, II-FIND-11/12 reconciliation, and formal adoption of II-W0-06.  
**Next eligible action (after acceptance):** Bound finite Foundation manifest; reconcile cross-program findings; seek authorized roadmap/plan overlays — **not** executed in this batch.
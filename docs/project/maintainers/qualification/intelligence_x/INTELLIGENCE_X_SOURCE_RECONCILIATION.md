<!--
© Artur Czarnecki. All rights reserved.
Intergrax framework – proprietary and confidential.
Use, modification, or distribution without written permission is prohibited.
-->

# INTELLIGENCE-X — source reconciliation

Companion of the [canonical roadmap](INTELLIGENCE_X_ROADMAP.md). Baseline `7109a4d7366c2c1333d6df8cb8a79d99eae19063` of `development`. No source below was edited by this consolidation except the execution register; no decision record or accepted digest was changed.

Short paths: `T-IGX-*` = `governance/tickets/`, `PLAN_*` and `ANNEX_*` = `governance/tickets/plans/`, `w0/`, `w1/` = this directory.

## 1. Source classification

| Source | Class | Note |
|---|---|---|
| [Architecture v1.1 R3.1](../../../capabilities/architecture/INTEGRAX_INTELLIGENCE.md) sections 1, 3–9, II-OPR, 11–13 | ACTIVE PRODUCT CONTRACT | Ratified by OD-INTELLIGENCE-01. Its header still reads "final draft, pending ratification": SUPERSEDED by the ratification record (T-IGX-079-C) |
| Architecture section 2 (as-built audit), section 17 | HISTORICAL EVIDENCE | Pinned to its own SHA; not current maturity |
| Architecture section 14 (documentation integration) | ACTIVE PRODUCT REQUIREMENT | Carried by IX-R01; ticket and publication mechanics in 14.5 are procedure |
| Architecture section 15 (delivery discipline), section 16 (proposed decision) | HISTORICAL EXECUTION PROCEDURE / SUPERSEDED | Risks remain informative |
| [Master Roadmap v1.0 R3](../../../../../governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md) sections 2–8, 12 | ACTIVE PRODUCT REQUIREMENT | Ratified historical version |
| Master Roadmap sections 9–10 | ACTIVE ACCEPTANCE REQUIREMENT | Procedure wording inside them is listed in section 3 |
| T-IGX-079-C, -D | BINDING OPERATOR DECISION and HISTORICAL EVIDENCE | Ratification; W0-A closure |
| T-IGX-079-E, annexes R1/R2, `w0/II-W0-05_*` | HISTORICAL EVIDENCE; open obligations are ACTIVE ACCEPTANCE REQUIREMENT | W0-05 not closed |
| T-IGX-079-F, `w0/II-W0-06_DEPENDENCY_ADOPTION_PROPOSAL.md` | BINDING OPERATOR DECISION (directions and accepted resolutions R4–R11) and ACTIVE ACCEPTANCE REQUIREMENT | The proposal text itself is not adopted |
| T-IGX-079-G | BINDING OPERATOR DECISION | DEC-01, 02, 03, 07, 12, 21 |
| T-IGX-140-A..G and plans | ACTIVE ACCEPTANCE REQUIREMENT for IX-R03 outputs once executable; execution instructions are HISTORICAL EXECUTION PROCEDURE | Approved plans, nothing executed beyond the W1-01 candidate |
| `w0/II-W0-01..04`, `w0/II-W0-A_CLOSURE_MATRIX.md` | ACTIVE PRODUCT CONTRACT (accepted documentary scope) | Limitations F-W0A-43..48 and deferred runtime duties remain |
| `w1/II-W1-01_INVENTORY.md`, `.csv` | HISTORICAL EVIDENCE (read-only baseline candidate) | Existence and static reachability only; not behavior |
| `INTELLIGENCE_X_INDEX.md`, `_ACCEPTANCE_MATRIX.md`, `_OWNERSHIP_MATRIX.md` | HISTORICAL EVIDENCE (earlier dossier files) | Entry point is now the canonical roadmap |
| `coordination/intelligence/0001..0004` | HISTORICAL EVIDENCE | Section 4 |
| `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md`, `agent-env/plans/intelligence_x/*` | HISTORICAL EXECUTION PROCEDURE; stale status lines SUPERSEDED | Not edited and not activated |
| [Execution register](../../../capabilities/plan/INTEGRAX_INTELLIGENCE.md) | State record | Not a requirement source |
| [Policy hierarchy](../../../../../governance/POLICY-HIERARCHY.md) | Governance canon | Orchestration text in roadmaps, tickets and plans is not binding |
| ARCH-FREEZE and Enterprise Campaign canonical roadmaps | Structural model only | No requirement taken from them |

## 2. Binding Operator decisions

| Decision | Content | Record |
|---|---|---|
| OD-II-R3-01, -02 | Keep R2 as published and unratified; R3 corrective scope with delta audit | T-IGX-079-C |
| OD-INTELLIGENCE-01 | Ratifies Architecture v1.1 R3.1 and Master Roadmap v1.0 R3; no implementation, no gate | T-IGX-079-C |
| OD-II-W0-CLOSURE-01 | Closes the ratification ticket; II-FIND-11/12 stay with W0-06 | T-IGX-079-C |
| OD-II-W0-A-01, -AUDIT-01, -G6-01, -CLOSURE-01 | II-W0-01..04 formally closed in documentary scope (4/69) | T-IGX-079-D |
| OD-II-W0-B-01 | Approved a W0-B plan digest `b4016334…`, since superseded | T-IGX-079-E |
| OD-II-W0-B-SCOPED-QUALIFICATION-01, -R2-QUALIFICATION-01 | Scoped, conditional qualification annexes; no false PASS | T-IGX-079-E |
| OD-II-W0-C-SCOPED-ADOPTION-01 (2026-11-29) | Direction for scoped Foundation binding, EQO classes, roadmap registration, SFX-P5+, SEF | T-IGX-079-F |
| 2026-12-04 acceptances R4–R11 and plan approval | Source bindings; S1 definition; EQO C01–C25 classes; registration; SFX-P5+; SEF; II-FIND-11 contract; II-FIND-12 "required, not sole". The same person holds all accepting roles. No S2, S3 or gate | T-IGX-079-F |
| DEC-01 | Operator is the sole opening authority of every `GATE-II-*` | T-IGX-079-G |
| DEC-02 | Ratification is authoritative | T-IGX-079-G |
| DEC-03 | Environment qualification is separate, after EXIT-W1, independently audited; Operator records ENV-QUALIFIED; not a 70th package | T-IGX-079-G |
| DEC-07 | "Required infrastructure" for distributed proof is defined by II-W1-07 within the environment freeze; the Operator decides any freeze change before `GATE-II-ADAPTIVE` / W8 | T-IGX-079-G |
| DEC-12 | Operator and ARCH-FREEZE/EC owners approve the Foundation binding; Operator records FOUNDATION-ACCEPTED after ARCH-FREEZE closure | T-IGX-079-G |
| DEC-21 | W1-01 contributes to `GATE-II-ENTRY` only as a read-only candidate | T-IGX-079-G |
| 140-A..G plan approvals (2026-12-04, 2026-12-05) | Approve the W1 plans; open no gate | T-IGX-140-A..G |
| 2026-12-05 owner acceptances | Operator as EVOL-X, TENANT-X, ENT-AUDIT-X owner; manifest accepted only for candidate `6ae8b58b6` | T-IGX-079-E |

**Not Operator decisions** (defaults or orchestrator choices; not carried as requirements): DEC-04, 05, 06, 08–11, 13–20 and DEC-22..29 recorded in the historical execution plan; the W1 internal execution order; assignment of sealed-data custody to an orchestrating session; the original EQO classification before it was accepted as R6; the provider call and spend caps in the 140 plans until their owning ticket binds them. The W1 plans being approved, their caps and approval points (including the second approval for live trials in II-W1-06) remain limits on any execution under those plans.

## 3. Procedure removed from the normative roadmap

Removed: session organization and handoff; developer agent roles and delegation; model and tooling selection (including a named preferred coding assistant, MP section 10); worktrees; ticket-first and SDD file exchange; push, pull request and merge sequence; context and token handling; escalation management; any dedicated orchestration mechanism; batch scheduling and critical-path execution advice (MP sections 6.2, 9, 11).

Kept from the same passages as product or qualification obligations: reuse first; canonical admission only; scoped write and rollback binding; exact SHA, command, exit result and evidence; independence of reviewer and certifier from implementer; no weakened tests and no self-certification; the five environment trial families and their acceptance.

## 4. Historical evidence and program state

| Item | Result | Reach |
|---|---|---|
| II-0001 (`10dadda19`) | Memory restart verification | Evidence only |
| II-0002 (`70edb98d7`) | Organization memory multi-host admission, scoped PASS; candidate CI workflow 46691612174 recorded FAIL | Foundation change and evidence |
| II-0003 (`6e2163be4`) | Session history multi-host admission, PASS, CI partly not run | Foundation change and evidence |
| II-0004 (`c53e53553`) | Memory durability version binding: static semantics PASS, independent verdict FAIL on shell capability | Not qualified |
| GitHub Actions run 46705254741 (`Regression gate`, `6e2163be4`) | failure | No component defect attributed |
| GitHub Actions run 46818098802 (`Regression gate`, `c53e53553`) | failure | No component defect attributed |
| PRs [824](https://github.com/jakbuczarnecki/intergrax/pull/824), [825](https://github.com/jakbuczarnecki/intergrax/pull/825), [828](https://github.com/jakbuczarnecki/intergrax/pull/828) | DEC amendments and ticket closure | Merged |
| PRs [831](https://github.com/jakbuczarnecki/intergrax/pull/831), [834](https://github.com/jakbuczarnecki/intergrax/pull/834) | Historical execution plan and ticket renumbering | Procedure; merged |
| PR [901](https://github.com/jakbuczarnecki/intergrax/pull/901) | Approved W1-02..07 plans and inventory corrections | Merged; does not open `GATE-II-ENTRY` |

None of this closes a package of II-W1..W9.

**II-W0-05 remainder.** Documentation adoption is published; the current plan digest `dc782b4e…` has `Approved: Pending` (ticket `plan_pending`). EVOL-X A8 passed only at the abandoned candidate `6ae8b58b6`, where EVOL-X overall did not pass. TEN-IDENTITY and TEN-FINAL passed at `20cfb16b8`, which is not a candidate verdict; TEN-FINAL failed at `6ae8b58b6`. ENT-A-PRD-01 passes only with an extra dependency that the CI tier lacks. Baseline acceptance exists only for `6ae8b58b6`; a new candidate needs a new one. At `6ae8b58b6` the qualification run also failed `test_evol_x_p03_integrity.py::test_mode_a_automation_first_scoped_final_passes` (352 passed, 2 failed, the other being TEN-FINAL). The ENT-AUDIT-X affected-change run keeps its historical overall BLOCKED; the ENT-A-PRD-01 result does not clear it. The annex R2 section C (4)–(5) dispositions are neither recorded nor satisfied. Independent qualification and formal G6 are not reached.

**II-W0-06 remainder.** Plan approved (digest `c89c189c…`, 2026-12-04). Approval of the plan is not execution. Open: adoption execution, II-FIND-11 and II-FIND-12 edits, cross-program graph validation, documentary qualification, independent review, formal G6, closure.

| W0-06 obligation | Content preserved | State |
|---|---|---|
| Finite Foundation acceptance binding (MP 4.1) | Every mandatory architecture-scoped ARCH-FREEZE predicate kept; no selective removal of RM499 rows; the proposal lists 46 RM499 rows, of which M16, M19, M22, M23, M24 are marked evidenced | Definition accepted (S1); satisfaction (S2) and gate eligibility (S3) not established |
| EQO applicability | Required C08, C10–C13, C15–C17, C19, C22; scoped C01–C05, C07, C09, C14, C18, C20, C21, C23; inherited C06, C24; no additional gate C25 | Accepted as R6; not adopted into canon |
| Global roadmap registration | After ARCH-FREEZE; excluded from the ARCH-FREEZE and SCENARIO-GATE general predecessor quantifiers; no new readiness predecessor | Accepted; edit open |
| SFX and SEF | SFX-P5+ additionally needs `GATE-INTELLIGENCE-CONSUME`; SEF-X engineering runs independently, only its Intelligence consumption needs the gate | Accepted; edit open |
| II-FIND-11 | `T-IGX-070-C` digest mismatch `5b15f41e…` vs `7c039ad2…`; six-point reconciliation without backdating, signed OD-SFX-R2 preserved | Contract accepted; not executed |
| II-FIND-12 | SFX packet wording "sole predecessor" becomes "required, not only" | Accepted; edit open |
| Earlier commitments | ARCH-FREEZE and SCENARIO-GATE predicates, HO-2, CON-N-01, OD-SEF-02 Option 3, OD-SEF-R2, GATE-SEF-* and GATE-SFX-FULL unchanged | Binding |

**ENV-QUALIFIED and the common Execution Environment.** The environment closure of 2026-12-06 ([record](../EXEC_ENV_CLOSURE.md)) covers governance routing, protected merges, ticket-governance CI, register records and approval hygiene. No trial under the five MP section 10 families, no independent audit against their acceptance text and no ENV-QUALIFIED record was found there.

| Trial family | Possible reuse | Remaining delta |
|---|---|---|
| Bounded task execution | None established | Run the fixture and its hard-failure checks |
| Recovery | None established | Injected-failure trial |
| Context continuity | Existing handover mechanisms may be the mechanism under test | Fresh-session resume trial with evidence |
| Governance and role separation | Governance routing and protected-merge evidence may partly show it | Trial against the stated acceptance, independently audited |
| Efficiency | None established | Thresholds locked by II-W1 first, then measurement |

Equivalence is therefore not established. DEC-03 is unchanged.

## 5. Unresolved

| # | Conflict or open decision | Sources |
|---|---|---|
| U-01 | **Possible circular block.** T-IGX-079-F says W0-06 execution stays blocked while ARCH-FREEZE is not closed, `GATE-II-ENTRY` is `NOT_REACHED` and FOUNDATION-ACCEPTED is not established; FOUNDATION-ACCEPTED is supplied by II-W0-06 and the gate needs it (MP section 12). The same ticket states that satisfaction is not needed for documentary closure. The product graph is acyclic when definition and satisfaction stay separate; which reading binds execution needs an Operator decision | T-IGX-079-F, PLAN_T-IGX-079-F, MP |
| U-02 | The W0-06 proposal still shows acceptances as pending while the ticket records them accepted | proposal, T-IGX-079-F |
| U-03 | T-IGX-079-E shows both `in_progress` and `plan_pending`; its current digest is unapproved; the R2 annex digest differs from the one the decision bound | T-IGX-079-E |
| U-04 | II-W1-01 plan expects no approval before ENTRY-W1; the ticket carries one | PLAN_T-IGX-140-A, T-IGX-140-A |
| U-05 | Custody of sealed benchmark data: the approved plan names an orchestrating session as custody party (an orchestrator decision, not an Operator decision) and leaves the storage location to the Operator; the ticket later records an orchestrator-decided location. This roadmap requires independent custody and adopts neither | PLAN_T-IGX-140-E, T-IGX-140-E |
| U-06 | DEC-13 (refinement authority) and defaults DEC-04, 05, 06, 15, 18 remain open for II-W1-07 | T-IGX-140-G |
| U-07 | KPI thresholds are proposals; calibrated and locked values are an II-W1 output | AR section 11.3 |
| U-08 | Distributed infrastructure within the environment freeze (DEC-07) | T-IGX-079-G |
| U-09 | ENT-A-PRD-01 CI dependency gap needs its own change outside this program's documents | T-IGX-079-E |
| U-10 | Location of the FOUNDATION-ACCEPTED record, to be fixed before ARCH-FREEZE closure (DEC-12) | T-IGX-079-G |
| U-11 | **Architecture header navigation and status are stale.** The header still reads "FINAL DRAFT — PENDING INDEPENDENT REVIEW AND FORMAL RATIFICATION" and lists the Master Roadmap as "Canonical roadmap". Changing it alters the blob of the ratified architecture, so it needs its own Operator decision; it is not part of this consolidation. Proposed scope is below | Architecture header; OD-INTELLIGENCE-01 |

**Impact of open items on future results**

| # | Affected result or gate |
|---|---|
| U-01 | IX-R02 (II-W0-06) and `GATE-II-ENTRY`, therefore every result that needs the gate |
| U-02 | IX-R02: the recorded state of II-W0-06 is ambiguous until reconciled |
| U-03 | IX-R01: formal closure of II-W0-05 |
| U-04 | IX-R03: authority state of II-W1-01 before `GATE-II-ENTRY` |
| U-05 | IX-R03 sealed populations; every later qualification that uses them, up to IX-R11 |
| U-06 | IX-R03 (II-W1-07) and `GATE-II-ARCH` |
| U-07 | IX-R03 locks the thresholds; no later result can be qualified against unlocked ones |
| U-08 | IX-R10 distributed qualification; decision due before `GATE-II-ADAPTIVE` |
| U-09 | CI reliability of the II-W0-05 qualification evidence (IX-R01); fixed outside this program |
| U-10 | IX-R02 and `GATE-II-ENTRY`: where Foundation acceptance is recorded |
| U-11 | No result or gate; navigation and status clarity only |

**U-01: Architect / Coordinator recommendation (not an Operator decision, authorizes nothing).** Keep four things separate: S1, the accepted definition of Foundation acceptance; formal adoption by II-W0-06; S2, actual satisfaction of Foundation acceptance; S3, readiness for the `GATE-II-ENTRY` decision. Documentary adoption of II-W0-06 should be able to close before S2 and S3 are satisfied, as MP section 4.1 provides. U-01 stays open until the Operator decides; the T-IGX-079-F approval is unchanged.

**U-11: proposed correction scope (not applied).** One file, `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md`, header block only:

1. Add a row "Current product entry point" linking the [canonical roadmap](INTELLIGENCE_X_ROADMAP.md).
2. Rename the row "Canonical roadmap" to "Canonical work breakdown (69 packages)", keeping its current link to the Master Roadmap.
3. Add one status note: ratified by OD-INTELLIGENCE-01 (T-IGX-079-C); the "pending independent review and formal ratification" wording is the state at drafting.

No requirement, section 1–17 text, historical blob or digest row changes. The ratified version stays identified by its blob at the baseline of this document. Section 14 ("only canonical work breakdown") stays true and is not edited.

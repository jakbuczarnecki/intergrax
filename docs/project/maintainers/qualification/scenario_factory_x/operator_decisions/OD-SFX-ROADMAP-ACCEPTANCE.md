# OD-SFX-ROADMAP-ACCEPTANCE - Acceptance of the SFX canonical roadmap set and cut-over of the source of truth

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-ROADMAP-ACCEPTANCE |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR CHAT ORDER (NOT SIGNED)** |
| **Provenance** | Operator chat order "SCENARIO-FACTORY-X final roadmap acceptance, publication and SSOT cut-over", 2026-12-07. This file is an agent's record of that order, written by an implementer session as an English rendering. It carries no signature block, no `Approved:` line and no delegation record. |
| **Ticket** | `governance/tickets/T-IGX-225-A.md` (traceability only) |

## 1. Qualified candidate

| Item | Value |
| --- | --- |
| Candidate commit | `a30e14cf48b4bbca170c370f4284348c0b0eb864` |
| Candidate tree | `e53155b228ad47870d0306f4082bde5fec36aa15` |
| Independent architect qualification | `PASS WITH FINDINGS` |
| CI of the candidate | 9 PASS, 0 FAIL, 15 SKIPPED, 0 PENDING |
| Graph and coverage | 38 units, 129 edges, 0 cycles; 72/72 requirements; 95/95 historical units |

The qualification result is recorded here as accepted by the Operator in that order; this file is not the review itself.
The qualification covers the candidate commit. The finalization that carries this record (acceptance, F-01..F-04 and
the cut-over) was made after it.

## 2. Operator decision

1. The qualification result of section 1 is accepted.
2. Approved: decisions D1-D5, the product architecture, the canonical graph (38 units, 129 edges) and milestones M1-M5.
3. Approved: F-01..F-04 below, and the limited documentation finalization that records them.
4. The roadmap set of section 3 is formally accepted and becomes the SFX source of truth on publication.
5. Merge of pull request #1057 is approved after the applicable checks, through an allowed merge path.
6. Not authorized: any execution mandate and any product implementation.

| ID | Decision |
| --- | --- |
| F-01 | SFX-U19 and M2 measure and report the actual extraction accuracy on the reference set and keep the measured value, data source, truth set, measurement method and traceability of the result. Reaching the OD-SFX-07 target is mandatory at full REF-1 qualification (SFX-U29), with its own criteria. No target value is set and OD-SFX-07 stays open |
| F-02 | SFX-U19 and M2 require REF1-O-01..08 all `PASS` (8/8), each with sources and evidence. Reporting alone does not reach the milestone. `FAIL`, `INSUFFICIENT_EVIDENCE`, `BLOCKED_POLICY` and `BLOCKED_ENVIRONMENT` never count as a pass. Every other criterion stays |
| F-03 | REQ-SFX-053 stays in the requirement register with traceability, history and coverage accounting, and is not an active functional product requirement of SFX. Safe publication, worktrees, upstream control, remote branch protection, push, merge, required checks and independent publication verification belong to the shared Execution Environment (Layer A). MP §15.3 becomes `HISTORICAL`. The gaps LA-SFX-01..03 are open findings of the Layer A owner. F-03 removes no repository safeguard, governance rule or required check |
| F-04 | PF-3 (Operator walkthrough of IDE Toolkit v0 on the REF-1 problem text, with the recorded result) and PF-4 (GEN set under restricted access, custody outside agent workspaces, integrity re-confirmed, record updated by an entitled owner) must be settled before GATE-SFX-ENTRY can be formally reached. Neither is performed by this decision; both are open |

## 3. Final document set

- [`SCENARIO_FACTORY_ROADMAP.md`](../../SCENARIO_FACTORY_ROADMAP.md)
- [`SCENARIO_FACTORY_REQUIREMENT_TRACE.md`](../../SCENARIO_FACTORY_REQUIREMENT_TRACE.md)
- [`SCENARIO_FACTORY_PROGRESS_REGISTER.md`](../../SCENARIO_FACTORY_PROGRESS_REGISTER.md)
- [`SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`](../../SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md)
- [`SCENARIO_FACTORY_SOURCE_REGISTER.md`](../../SCENARIO_FACTORY_SOURCE_REGISTER.md)

## 4. Normative annexes

The annexes are exactly the rows of class `NORMATIVE_ANNEX` in
[source register section 2.1](../../SCENARIO_FACTORY_SOURCE_REGISTER.md#21-sources), each only in the section or ID range
and with the exclusions stated there:

- MP §3.1-§3.4; §7.3-§7.10; §8; §12; §13 and §14; §18.1-§18.4;
- `X/r2/`: autonomous mission spec, lifecycle stage spec, REF/GEN evaluation plan, security adversarial qualification,
  commercialization roadmap §5, mission UX extension;
- `X/SFX_UX_DESIGN.md`, `X/SFX_USABILITY_PROTOCOL.md`, `X/SFX_SHA_LADDER.md`;
- the Operator decision records `OD-SFX-*.md` and `OD-SFX-R2-*.md` in this folder, including this one.

MP §15.3 is not an annex (F-03). Where this list and the source register differ, the source register rows apply.

## 5. Supersession of the master plan

[`SFX-MASTER-PLAN.md`](../../../../../../governance/tickets/plans/SFX-MASTER-PLAN.md) (R1 with the section 18 R2 overlay)
is superseded as the SFX plan by the set of section 3. Only the annex ranges of section 4 keep binding force, as detail
and never as a plan. The supersession is recorded here, outside the master plan: the file is not edited and its blob
stays `41650185164180480763dd58dad20da3a9c71624`.

## 6. Source precedence

As fixed in source register section 1 (lower number wins): 1 recorded Operator decisions, including this one, D1-D5 and
F-01..F-04, each within its scope; 2 roadmap; 3 requirement trace; 4 normative annexes. `HISTORICAL`, `EVIDENCE_ONLY`,
`PROPOSED` and `SUPERSEDED` sources have no precedence.

## 7. Effective moment

The change takes effect once `development` contains the finalization change that adds this record (the follow-up to
pull request #1057). Until `development` contains it, the set is a candidate for activation and the master plan is the
normative plan, also on a feature branch that already carries this text. From then on the set is the single source of
truth, on `development` and on every ref cut from it. At no time are two plans normative.

### 7.1 Pull request #1057 and this follow-up

- Pull request #1057 was merged into `development` at the qualified candidate
  `a30e14cf48b4bbca170c370f4284348c0b0eb864` before this finalization: 2026-12-07T15:49:09Z, merge commit
  `be5f4150b23daaa8c08172dad100a355ca59859b`.
- With that merge `development` carried the set as CANDIDATE.
- This follow-up performs the acceptance and the cut-over.
- The Operator's merge authorization (section 2, item 5) named pull request #1057, so merging the follow-up is the
  Operator's act.

## 8. What this acceptance is not

Acceptance of the roadmap is **not**:

- acceptance of ADR-SFX-001..006 (all stay Proposed);
- `SFX_PRE_IMPLEMENTATION_READY`;
- `IMPLEMENTATION_AUTHORIZED` (stays NO) or an execution mandate;
- a pass of GATE-SFX-ENTRY, GATE-SEF-CONSUME or GATE-SFX-FULL;
- `SCENARIO-FACTORY-X CLOSED`.

The contradictions SC-07, SC-08 and SC-10 stay `RETAINED_OPEN`, and the open decisions of the decision register stay open.
Publication of the roadmap is not delivered runtime functionality.

## 9. Handoffs

### 9.1 INTELLIGENCE-X owner (information only; starts no campaign)

- The normative SFX target is now the roadmap set of section 3. The master plan blob
  `41650185164180480763dd58dad20da3a9c71624` is preserved.
- Bindings to re-address later: the L2 row of
  [source register section 2.3](../../SCENARIO_FACTORY_SOURCE_REGISTER.md#23-cut-over-contract). Mandate M-005, published
  on `development` (pull request #1061), covers II-W0-06 at the exact write set of `PLAN_T-IGX-079-F`, which targets the
  SFX master plan. The owner needs to re-address that target before executing: writing into the superseded master plan
  would change its blob and create a competing text.
- State seen at `development` `ce103ffa5152c0a75f246f440754465c1191e66e`: II-W0-05 (`T-IGX-079-E`) `in_progress`, blocked
  on `T-IGX-150-A`; II-W0-06 (`T-IGX-079-F`, product result IX-R02) `plan_approved`, waiting.
- The II-W0-05 documentation adoption register records blobs of `capabilities/README.md`, the Scenario Factory capability
  pair and `SFX_INDEX.md`. Its core inventory lists `capabilities/README.md` and the pair as `STATUS_RECONCILIATION`
  with execution write "yes". The "record-only" label is in its line-ending and semantic-change table
  (`capabilities/README.md` and the pair) and in its additional record-only inventory (`SFX_INDEX.md`). This pull
  request changes those files first, so the INTELLIGENCE-X owner must reconcile those planned edits and recorded blobs.
- Future adoption of `GATE-INTELLIGENCE-CONSUME`: the SFX-P5+ numbering must be mapped to canonical units; the reading of
  P4-B is affected by D1; GATE-SFX-ENTRY now also includes PF-3 and PF-4.
- R1, R2 and the accepted SFX decisions must be preserved. Existing digest-bound records need separate settlement;
  II-FIND-11 and II-FIND-12 stay open.

### 9.2 Execution Environment (Layer A) owner

| ID | Open finding |
| --- | --- |
| LA-SFX-01 | Control of an existing remote branch before publication is only partly covered |
| LA-SFX-02 | No clear coverage of the upstream-invariance check |
| LA-SFX-03 | The historical rule "only the Operator merges" differs from today's guarded merge |

Detail: [roadmap section 12.1](../../SCENARIO_FACTORY_ROADMAP.md#121-req-sfx-053-coverage-in-layer-a). Also for this
owner:

- the L5 re-pointing items of source register section 2.3 (`agent-env/plans/sfx/*`,
  `agent-env/plans/intelligence_x/IX_W0_W2.md`);
- the pre-push Ticket Ref gate checks `@{u}..HEAD`, so it rejects a merge of `development` into a feature branch because
  of `development` commits without a `Ref:` trailer (observed in pull request #1057 at an unpushed merge commit). Not
  fixed here.

This record changes nothing in the Execution Environment, in INTELLIGENCE-X or in any mandate.

# OD-SFX-22 - Forward delivery flow, meaning of the gates and consolidated re-bind

| Field | Value |
| --- | --- |
| **Decision ID** | OD-SFX-22 |
| **Stage** | SCENARIO-FACTORY-X |
| **Status** | **RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)**; takes effect when the Operator merges the change that adds this record |
| **Provenance** | The Operator's chat order of 2026-12-26 to realise the SCENARIO-FACTORY-X roadmap up to formal closure. Recorded by an agent session as an English rendering. No agent wrote an `Approved:` line and no delegation record applies. |
| **Amends** | The rhythm (not the scope) of [OD-SFX-09](OD-SFX-09.md); the stop before SFX-P5 of [OD-SFX-04](OD-SFX-04.md) and [OD-SFX-15](OD-SFX-15.md), for isolated implementation only; conditions 1 and 2 of the [conditional execution mandate](../SFX_CONDITIONAL_EXECUTION_MANDATE.md) as conditions of starting work; R8 of T-IGX-079-F and its adoption `OD-II-W0-06-ADOPTION-01`, for isolated implementation only; the timing words of usability round 0 (see point 6) |

## Question

In which order is the programme delivered, what do the consumption gates block, and when are delivered surfaces re-bound?

## Decision (English rendering of the operator's instruction)

1. The complete implementation comes first, then integration, one consolidated qualification, publication and formal closure. Formal acceptances, intermediate certifications and test runs are no barrier to starting independent implementation.
2. GATE-SFX-ENTRY, GATE-INTELLIGENCE-CONSUME and GATE-SEF-CONSUME keep their conditions. They block the use of real gated mechanisms, activation, publication on `development` and final acceptance. They do not block independent implementation on an isolated branch. One of their conditions keeps its effect on the start of work: PF-4, custody of the GEN set outside agent workspaces (task SFS-W0-03), is settled before any factory code is written, because exposure of a blind test set to its implementers cannot be undone.
3. Unchanged functionality is not re-bound or re-certified after every wave. One consolidated binding record at the qualification SHA holds the ECAP A1-A8 delta audit, the D1-D6 classification, the audited ACT-N11 re-bind and the independent review, and names every reporting wave it covers. Later changes, including wave W8, are added as a supplement for the changed surfaces.
4. A defect returns only the affected scope; only checks that are really invalidated are repeated.
5. After adoption, all admissible tasks start without a further order. Implementation tasks become admissible when PF-4 is settled (point 2).
6. Usability round 0 is held before any code of the Studio web product (SFX-U17 and the mission cockpit of SFX-U24). This replaces "before any Studio code" and "before reporting wave W3". The wording is a proposal of the recording session, not a sentence of the order: participants judge the static prototype, so the host and API code cannot affect the baseline. The Operator adopts or rejects it with the merge.

The operative text is the [delivery specification](../../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md), sections 1.8, 1.8a, 1.8b and Part III.

## What this does not do

- Records no gate as met, performs no re-bind and activates no IIAC stage.
- Waives no condition: PF-3, PF-4, usability round 0 with real participants, all open Operator decisions and all human approvals stay required and are never simulated.
- Publishes no SFX product change before ARCH-FREEZE is recorded as CLOSED, and touches no ARCH-FREEZE evidence.
- Changes no requirement, unit, acceptance text, closure criterion, GEN rule, security rule or independence rule.
- Grants no production admission, vendor, credential or repository exception.

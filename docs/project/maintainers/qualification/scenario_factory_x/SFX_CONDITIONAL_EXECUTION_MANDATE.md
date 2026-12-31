# SCENARIO-FACTORY-X: conditional execution mandate

| Field | Value |
|---|---|
| Date | 2026-12-13 |
| State | **PREPARED, CONDITIONAL, NOT IN FORCE** |
| Takes effect | Only through the Operator's explicit start order, after every condition of section 2 holds |
| Delivery specification | `docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md` (pull request #1890) |

**Amended on 2026-12-26 by [OD-SFX-22](operator_decisions/OD-SFX-22.md).** The Operator gave the start order. Conditions 1 and 2 of section 2 no longer hold back implementation on an isolated branch, except that PF-4 (custody of the GEN set, SFS-W0-03) must be settled before any factory code; they still hold back real gated consumption, activation, publication on `development` and final acceptance. The State and Takes effect rows above describe the record as prepared on 2026-12-13. Where sections 2 to 5 make the two conditions, the prior completion of SFS-W0-08 or GATE-SEF-CONSUME a condition of any product code, OD-SFX-22 and the [delivery specification](../../delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md) (section 1.8b) control. Everything else that section 4 excludes stays excluded.

## 1. What this record is

No execution mandate for SCENARIO-FACTORY-X exists. The Execution Environment no longer has a mandate artifact: commit `cd6ee42f7` (#1345, 2026-12-09) removed mandates, and [the core rules](../../../../../agent-env/rules/intergrax-core.md) (Delivery) state that the Operator's order authorizes the task and its scope.

This record is therefore documentary. It fixes in advance what the start order covers, so that one sentence from the Operator is enough. It is not a permission, and no agent may cite it as one. It adds no artifact that the delivery path checks.

The session under this record prepares evidence. Closure itself is signed by the Operator (OD-SFX-11).

## 2. Conditions (all required)

| # | Condition | Evidence |
|---|---|---|
| 1 | GATE-SFX-ENTRY recorded as reached | Gate record on `development` naming each condition and its evidence |
| 2 | GATE-INTELLIGENCE-CONSUME recorded as reached, with a scope that covers SFX consumption | INTELLIGENCE-X W9 closure order |
| 3 | The delivery specification is on `development` | Merge commit of pull request #1890 |
| 4 | The Operator gives the start order of section 5 | The order itself |

A missing or unclear record counts as "not met". State on 2026-12-13: conditions 1, 2, 3 and 4 are not met.

**Exception:** SFX-U38 (usability round 0, task SFS-W0-01) carries no gate. It needs only the Operator's order. Since [OD-SFX-26](operator_decisions/OD-SFX-26.md) independent sessions act as participants, labelled `SIMULATED`.

## 3. Scope once in force

- Task SFS-W0-08 first: confirm from the INTELLIGENCE-X closure order that the opened gate covers SFX consumption, and record it.
- Then tasks SFS-W1-01 to SFS-W6-01 of the delivery specification, in the order its dependencies allow, with their acceptance criteria and evidence. For SFS-W6-01 the scope is the closure evidence, not the closure decision.
- Task SFS-W2-01 only observes and records the state of GATE-SEF-CONSUME; the work behind that gate belongs to SEF-X.
- SEF-dependent tasks wait for GATE-SEF-CONSUME. The rest of the graph does not.
- Delivery through the ordinary path of the core rules: own branch, proportionate tests, pull request, governed merge.

## 4. Never covered

- Any product code before conditions 1 to 4 hold.
- Signing or recording as signed any Operator decision; accepting an ADR; declaring a gate, a qualification or a closure.
- Reading, searching for, summarising or deriving the GEN set before the SFX-U32 reveal.
- Changes to the Execution Environment, the frozen platform core or another programme's work.
- New vendors, Docker, production configuration, real customer data, real credentials, production admission.
- Simulated participants presented as people, or a simulated round without the `SIMULATED` label ([OD-SFX-26](operator_decisions/OD-SFX-26.md)).

## 5. Start instruction

Historical: the Operator's order of 2026-12-26 replaced this start instruction and the steps below it. The usability round instruction at the end of this section still applies.

Precondition check for the Operator: both gate records and the delivery specification are on `development`. Then open a new session on `development` and send:

```text
START SCENARIO-FACTORY-X.
Specification: docs/project/maintainers/delivery-specifications/SCENARIO_FACTORY_DELIVERY_SPECIFICATION.md
Confirm GATE-SFX-ENTRY and GATE-INTELLIGENCE-CONSUME from their records on development.
If either is not recorded as reached, stop and report.
Otherwise record SFS-W0-08 and deliver SFS-W1-01 onward.
```

The session then, in this order:

1. Reads the two gate records and the specification on `development`, and stops with `ESCALATION: missing-access` if one is absent.
2. Opens one durable goal from the specification and completes SFS-W0-08.
3. Starts SFS-W1-01, the only implementation task that can start first.
4. Leaves each task that needs an open Operator decision or GATE-SEF-CONSUME waiting, and continues with the tasks that do not.

For the usability round alone, at any time:

```text
Run SFX-U38 (SFS-W0-01) with docs/project/maintainers/qualification/scenario_factory_x/SFX_USABILITY_ROUND_0_KIT.md.
Participants, moderator and note-taker are arranged: <dates>.
```

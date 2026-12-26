# SFS-W0-06 evidence: entry decisions OD-SFX-05, OD-SFX-09 and OD-SFX-14

Evidence note for review. It is not a PASS and not a gate opening. When this note was first written, no decision record had been edited and no signature or option had been added; the supplements of 2026-12-26 came later (see the update below).

Sources: [OD-SFX-05](operator_decisions/OD-SFX-05.md), [OD-SFX-09](operator_decisions/OD-SFX-09.md), [OD-SFX-14](operator_decisions/OD-SFX-14.md), [OD-SFX-22](operator_decisions/OD-SFX-22.md), [decision register](../SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md) section 2.3, and the [entry decision package](SFX_ENTRY_DECISION_PACKAGE.md) at the blob the records name, `de69d96e846c4fc5c9215d5d156aa22a4136aebc` (merge `02a45d104a99a2cb5423023d95ee06c56c0b99c6`). The current package file differs from that blob (status updated after the answer).

Form of signature: package section 1 ("One answer in chat is enough"). The answer quoted in each record is "accept as recommended" for section 2, group A.

## Update of 2026-12-26

The Operator confirmed in chat the options, the chosen option and the consequence of each of the three decisions. Each record now has the section "Options and consequence (supplement of 2026-12-26)". With it, all clauses of the table below are MET. The table and the gaps "Options" and "Consequence" describe the records **before** the supplement and are kept as history; the other limits stay.

## Clauses per record (before the supplement)

| Clause | OD-SFX-05 | OD-SFX-09 | OD-SFX-14 |
|---|---|---|---|
| States options | NOT MET | NOT MET | NOT MET |
| States the chosen option | MET (Node LTS and `npm`; committed lockfile as IIAC neutral row; path-filtered workflow) | MET (re-bind after every reporting wave: ECAP A1-A8, D1-D6, ACT-N11; rhythm now amended) | MET (SFX-scoped jobs first; global gates unchanged) |
| States the consequence | NOT MET literally | NOT MET literally | NOT MET literally |
| Operator signature | MET (chat answer) | MET (chat answer) | MET (chat answer) |
| Register lists it as signed | MET (section 2.3) | MET (section 2.3) | MET (section 2.3) |

## Gaps

- **Options.** No record lists options. The package table for group A has the columns "Decision", "Recommendation" and "Consequence of no answer": it gives one recommendation per row and no list of alternatives.
- **Consequence.** No record has a statement of the consequence of the chosen option. The package states the consequence of **no answer** (05: entry gate cannot open, blocks SFX-U03 and SFX-U17; 09: entry gate cannot open, later blocks each wave exit; 14: entry gate cannot open, blocks SFX-U10 and SFX-U17). The records' "What this does not do" sections name the units that carry the work, and the register column "Bears on" names what each row affects.
- **Signature evidence.** The record is an agent's English rendering of the chat answer; the original chat message is not in the repository.
- **OD-SFX-09 amendment.** [OD-SFX-22](operator_decisions/OD-SFX-22.md) replaces the per-wave rhythm with one consolidated re-bind at the qualification SHA. Its status is "RECORDED - OPERATOR INSTRUCTION (NOT SIGNED)", effective when the Operator merges the change that adds it. The scope is unchanged.
- **IIAC scope.** The task scope names "IIAC scope and re-bind". OD-SFX-09 states the ECAP re-bind scope; its question mentions ECAP/IIAC, but its decision text states no separate IIAC stage scope. OD-SFX-05 covers only the IIAC treatment of the lockfile.

The two literal gaps were closed by the supplements of 2026-12-26 (see the update above).

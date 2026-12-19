# AF routine tasks addendum (F04, decision EC-S7)

> **SUPERSEDED by mandate M-002 / OD-AF-M002 (2026-12-06).** Historical record; it grants nothing and is not an instruction. The current authorization is governance/mandates/M-002.yaml.

**Status:** in force via decision EC-S7 of [`../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md)
when the Operator merges it. This addendum does not edit or widen the signed
[`AF_EXECUTION_AUTHORIZATION_RECORD.md`](./AF_EXECUTION_AUTHORIZATION_RECORD.md); it classifies items the record
already names.

Source: the F04 classification of the execution contract final settlement plan
(`agent-env/plans/EXEC_CONTRACT_FINAL_SETTLEMENT_PLAN.md`, untracked), transcribed. Every item ID was checked by grep
against the AF record at `origin/development` @ 369903c01.

Rules (EC-S7): routine items may be executed by agents under the AF record's roles without a per-act Operator
approval. Each item needs its own ticket and a valid approval block; protected paths still need an Operator merge.
Material items stay Operator decisions.

| Item | Class | Owner (role + ticket to scaffold) | Scope | Dependencies |
| --- | --- | --- | --- | --- |
| T-AF2-CI-HEAD-RUN | routine | implementer; new ticket (plan_pending, scaffolded by the orchestrator) | item text in the AF record | none (runs first) |
| T-AF2-CLOSED-WORLD (remainder) | routine | implementer; new ticket (plan_pending, scaffolded by the orchestrator) | item text in the AF record | CI head run first |
| T-AF2-EXPECTED-RED-PROBE | routine | implementer; new ticket (plan_pending, scaffolded by the orchestrator) | item text in the AF record | CI head run first |
| T-AF2-TYP-MEASURE | routine | implementer; new ticket (plan_pending, scaffolded by the orchestrator) | item text in the AF record | CI head run first |
| T-AF2-VALIDATOR-HARDEN | routine, protected paths | implementer; own ticket; Operator merge (`scripts/governance/` is protected) | item text in the AF record | none |
| PT-Q13 | routine execution, settled by an independent session | implementer + independent settling session; own ticket | item text in the AF record | none |
| PT-V02 | routine execution, settled by an independent session | independent verifier session; own ticket | item text in the AF record | after the evidence it verifies |
| PT-V03 | routine execution, settled by an independent session | independent verifier session; own ticket | item text in the AF record | after the evidence it verifies |
| PT-V05 | routine execution, settled by an independent session | independent verifier session; own ticket | item text in the AF record | after the evidence it verifies |
| PT-V06 | routine execution, settled by an independent session | independent verifier session; own ticket | item text in the AF record | after the evidence it verifies |
| KR-07 | routine if FIX; material if ENV->OUT or class change | implementer; own ticket per row | register row; OUT needs a cited Operator decision (KNOWN_RED_REGISTER rule 3) | none |
| KR-23 | routine if FIX; material if ENV->OUT or class change | implementer; own ticket per row | register row; OUT needs a cited Operator decision (KNOWN_RED_REGISTER rule 3) | none |
| KR-27 | routine if FIX; material if ENV->OUT or class change | implementer; own ticket per row | register row; OUT needs a cited Operator decision (KNOWN_RED_REGISTER rule 3) | none |
| T-AF2-BND-CLOSURE | material (closure) | Operator decision | - | - |
| T-AF2-REQUAL-HIST-PASS | material (acceptance of historical evidence) | Operator decision | - | - |
| T-B8-ECAP-16 | material (ECAP revision) | Operator decision | - | - |
| T-B8-ROADMAP | material (roadmap) | Operator decision | - | - |
| T-IGX-115-A (not found in record) | routine | implementer of its own ticket; continue under its own approval | its own approved plan write set | none; approved (operator-delegate), lifecycle `quality_gate` |

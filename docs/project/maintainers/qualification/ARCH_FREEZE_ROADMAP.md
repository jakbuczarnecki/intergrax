# ARCH-FREEZE product roadmap (canonical entry)

Status: canonical entry for ARCH-FREEZE. The parent document of the undertaking: it defines the goal and the scope; the executive delivery specification defines every task; the registers below hold state, decisions and evidence. Nothing here promotes an FRZ row, sets a ladder SHA or claims certification. The delivery specification defines the campaign-specific forward closure flow (sections 1.8–1.8b and III). The global execution policy still governs permissions and publication safeguards. The archived plan [`agent-env/plans/archive/ARCH_FREEZE_ROADMAP_PLAN.md`](../../../../agent-env/plans/archive/ARCH_FREEZE_ROADMAP_PLAN.md) and MEP-AF2 Appendix V7 are history only.

**Final goal:** ARCH-FREEZE CLOSED, defined by conditions N1-N13 ([delivery specification](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md), Part IV). 225 FRZ requirements in 26 families ([trace](ARCH_FREEZE_REQUIREMENT_TRACE.md)).

**State:** ARCH-FREEZE **CLOSED**, published 2027-01-01 (AFS-W8-06) with declared scope and residuals: [closure publication](arch_freeze_program/w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md). Closure SHA `1d6173e62b18d0bd141855d4ae7a4a98a6f75312`: [ladder](ARCH_FREEZE_SHA_LADDER.md), [step 7 application](arch_freeze_program/operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md), [handoff](arch_freeze_program/ARCH_FREEZE_ECAP16_HANDOFF.md), [N13 result](arch_freeze_program/w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md).

## Scope (parent definition)

Scope areas S-A..S-I (residual baseline work, product remediation, pre-G2 repository deliverables, product freeze, enforcement activation, pre-pin preparation, certification run, independent re-acceptance and promotion, admission and closure) and exclusions X-1..X-6 are defined in the delivery specification, Part I sections 1.3 and 1.5. Changing the goal or the scope is a reserved decision.

## Delivery specification (only canonical task catalogue)

[`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) is the only canonical source of detailed task definitions: stages W2-W8, every task as an SDD block (goal, scope, requirements, contracts, dependencies, results, acceptance, evidence, sources), scope-group evidence criteria, a single forward implementation / consolidated qualification / final publication / closure flow, final conditions N1-N13 and the full mapping of the 225 FRZ requirements to tasks (Appendix A). `ARCH_FREEZE_DELIVERY_SPEC.md` and `ARCH_FREEZE_QUALIFICATION_SPEC.md` are superseded redirects; WBS, DAG and plan files listed below are historical detail and define no tasks.

Former section 11 (decisions reserved to the Operator) lives only in the decision register (below); the former dated state snapshot lives there too.

## Registers (single sources, not duplicated here)

| Need | Source |
|---|---|
| Requirement -> task, per FRZ row | [delivery specification](../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) Appendix A; row data in [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](ARCH_FREEZE_REQUIREMENT_TRACE.md) |
| Row status (authority) | checklist; matrix is a snapshot, reconciled at 21 rows by T-IGX-050-D |
| Node status (V5 + updates) and node coverage | [`arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`](arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md), [`agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md`](../../../../agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md) (218 node IDs, 0 unmapped) |
| W3 tickets, lifecycle, serialization data | [`arch_freeze_program/RW_PLAN.md`](arch_freeze_program/RW_PLAN.md), `rw_plan.v1.json`, `governance/tickets/T-IGX-*.md` and their plans |
| Ladder | [`ARCH_FREEZE_SHA_LADDER.md`](ARCH_FREEZE_SHA_LADDER.md) |
| Known-red set | [`arch_freeze_program/KNOWN_RED_REGISTER.md`](arch_freeze_program/KNOWN_RED_REGISTER.md) (`known_red_register.v1.json`; FIX rows block M3) |
| Decisions | [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), [`arch_freeze_program/WP12_OPEN_QUESTIONS.md`](arch_freeze_program/WP12_OPEN_QUESTIONS.md), `OPERATOR_DECISIONS_2026-12-04.md` |
| Historical DAG and per-node detail (no task definitions) | [`arch_freeze_program/WP12_DAG.md`](arch_freeze_program/WP12_DAG.md), MEP-AF2 sections C-J, N, Appendix Z |
| Evidence / gaps / dossiers | `ARCH_FREEZE_*` files in this folder, `coordination/arch-freeze/*` reports |

Reserved decisions and their settled outcomes: [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) (sections "Operator-reserved material decisions" and "Roadmap state snapshot 2026-12-04"). The delivery specification grants no global publication authority and extends none; its closure revision changes the order and reuse of campaign evidence, not the required final outcome.

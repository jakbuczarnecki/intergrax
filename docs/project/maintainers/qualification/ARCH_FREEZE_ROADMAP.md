# ARCH-FREEZE product roadmap (canonical entry)

Status: canonical entry for ARCH-FREEZE. The product specification is split in two files; the registers below hold state, decisions and evidence. Nothing here promotes an FRZ row, sets a ladder SHA or claims certification. It states no execution procedure; the global execution policy governs how work is carried out. The archived plan [`agent-env/plans/archive/ARCH_FREEZE_ROADMAP_PLAN.md`](../../../../agent-env/plans/archive/ARCH_FREEZE_ROADMAP_PLAN.md) and MEP-AF2 Appendix V7 are history only.

**Final goal:** ARCH-FREEZE CLOSED, defined by conditions N1-N13 ([qualification specification](ARCH_FREEZE_QUALIFICATION_SPEC.md), section 10). 225 FRZ requirements in 26 families ([trace](ARCH_FREEZE_REQUIREMENT_TRACE.md)).

## Specifications

| Specification | Former sections | Content |
|---|---|---|
| [`ARCH_FREEZE_DELIVERY_SPEC.md`](ARCH_FREEZE_DELIVERY_SPEC.md) | 1-3, 5.1-5.3, 6, 7, 9 | Goal, scope and exclusions, invariants, product remainder (W3), W1/W2 residual nodes, pre-G2 repository deliverables, dependencies, quality requirements |
| [`ARCH_FREEZE_QUALIFICATION_SPEC.md`](ARCH_FREEZE_QUALIFICATION_SPEC.md) | 3 item 2, 5.4-5.9, 8, 9, 10 | SHA ladder, G2, audit, RB-2, R, FCS, enforcement activation, pre-pin preparation, requalification to M3, certification, admission, evidence per stage, final conditions N1-N13 |

Former section 11 (decisions reserved to the Operator) lives only in the decision register (below); the former dated state snapshot lives there too.

## Registers (single sources, not duplicated here)

| Need | Source |
|---|---|
| Requirement -> task, per FRZ row | [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](ARCH_FREEZE_REQUIREMENT_TRACE.md) |
| Row status (authority) | checklist; matrix is a snapshot, reconciled at 21 rows by T-IGX-050-D |
| Node status (V5 + updates) and node coverage | [`arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md`](arch_freeze_program/ARCH_FREEZE_NODE_LEDGER.md), [`agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md`](../../../../agent-env/plans/archive/ARCH_FREEZE_COVERAGE_MATRIX.md) (218 node IDs, 0 unmapped) |
| W3 tickets, lifecycle, serialization data | [`arch_freeze_program/RW_PLAN.md`](arch_freeze_program/RW_PLAN.md), `rw_plan.v1.json`, `governance/tickets/T-IGX-*.md` and their plans |
| Ladder | [`ARCH_FREEZE_SHA_LADDER.md`](ARCH_FREEZE_SHA_LADDER.md) |
| Known-red set | [`arch_freeze_program/KNOWN_RED_REGISTER.md`](arch_freeze_program/KNOWN_RED_REGISTER.md) (`known_red_register.v1.json`; FIX rows block M3) |
| Decisions | [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md), [`arch_freeze_program/WP12_OPEN_QUESTIONS.md`](arch_freeze_program/WP12_OPEN_QUESTIONS.md), `OPERATOR_DECISIONS_2026-12-04.md` |
| Full DAG and per-node detail | [`arch_freeze_program/WP12_DAG.md`](arch_freeze_program/WP12_DAG.md), MEP-AF2 sections C-J, N, Appendix Z |
| Evidence / gaps / dossiers | `ARCH_FREEZE_*` files in this folder, `coordination/arch-freeze/*` reports |

Reserved decisions and their settled outcomes: [`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`](ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) (sections "Operator-reserved material decisions" and "Roadmap state snapshot 2026-12-04"). The specifications grant no authority and extend none.

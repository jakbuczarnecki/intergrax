# T-IGX-052-E — ARCH-FREEZE W5 standalone ECAP executable (T-AF2-ECAP-EXEC, DP-54)

## Scope

Governance scaffold for **EDER-N-0004** / MEP node **T-AF2-ECAP-EXEC**: define delivery ticket for a standalone ECAP executable (Operator option **a**). **No implementation** in this batch — external BLOCKED until W5 finals **052-D** land.

## Plan digest

Plan digest: 1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-052-E.md`](plans/PLAN_T-IGX-052-E.md).

## Approved

Approved: operator @ 2026-12-04T10:07:00+01:00

Approved digest: 1123bb71677bb0f4145d156557a0c1076e45447027311614f4b15364bfc14586

Operator words (verbatim): "Zlecam tobie decyzję do wszystkich zagadnień. Przyjmuj rekomendowane opcje." (2026-12-04T10:07+01:00).

Approval source: `docs/project/maintainers/qualification/arch_freeze_program/OPERATOR_DECISIONS_2026-12-04.md`, row P-4 T-IGX-052-E (tracked verbatim copy of the session record; only its relative link is adjusted): the Operator's reply to `agent-env/plans/ARCH_FREEZE_OPERATOR_PACKET.md` revision 4, whose recommended option for this digest is APPROVE. Recorded by relay by ARCH-FREEZE task L-03; the writer did not see the Operator chat. The digest was recomputed with `scripts/governance/plan_digest.py` and equals the decision record.

## Test contract

`uv run python -m scripts.governance.igx_gov ticket` (push-fast) for governance-only commits.

## Out of scope

`scripts/` product implementation without new approval; FRZ promotion; claiming ECAP-EXEC exists.

## Lifecycle state

plan_approved
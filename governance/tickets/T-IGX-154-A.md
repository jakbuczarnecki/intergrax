# T-IGX-154-A | Execution contract final corrective settlement (F01-F07)

## Scope

Corrective settlement of the shared execution contract at `development` @ 369903c01 so that it serves every roadmap
without per-roadmap edits: F01 per-ticket `historical_approval_evidence` legacy kind (evidence only, no authority)
and the trusted-ref rule of `verify_ticket_approvals.py --since`; F02 C7 merge method from the ticket's own validated
delegation record (no hard-coded roadmap record); F03 implementer competence bound to the session a ticket names;
F05 restore three `SOURCES.sha256` pins; F06 correct the expected-red wording. F04 and F07 need Operator acts and
change no file here. Exact write set, step-0 facts and tests are in the plan.

## Plan digest

Plan digest: 0ceb6ad9c04709f7ad0e5c2c1689d0f4d5cc5421622103f27cf4af1f07b5534a
Plan: governance/tickets/plans/PLAN_T-IGX-154-A.md

## Approved

Approved: operator-delegate @ 2026-12-06T09:13:45+01:00
Delegation: docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md@0a6be20bd270cd6e647b1f88dd95e4aee906b2b7
Delegate session: local_5eff176a-4d39-430b-97fb-30fcb0e77acd

Implementer session: local_90021b02-a025-4621-8706-8220258c492e

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py tests/unit/governance/test_ticket_approval_validator.py -q`.
- `uv run python -m scripts.governance.igx_gov ticket`.
- `uv run python scripts/governance/verify_ticket_approvals.py --since origin/main`.
- `sha256sum -c SOURCES.sha256` in `docs/project/maintainers/qualification/arch_freeze_program/`.

## Self-delegated tickets (ratified as evidence only, EC-S8)

T-IGX-046-H, T-IGX-051-A, T-IGX-099-A, T-IGX-122-B name the ticket itself as their delegation record
(self-delegation). The Operator ratified these approvals on 2026-12-06 as historical evidence only (decision EC-S8
in `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`); each now has a `historical_approval_evidence` entry that grants no
authority. Any further act on these tickets needs a strict approval.

## Out of scope

`intergrax/`, `agents/`, `applications/`, product ARCH-FREEZE work, F04 items, the signed AF record, the decision
register row (F07), D-05, `.github/` workflows, GitHub settings, merge.

## Lifecycle state

closed

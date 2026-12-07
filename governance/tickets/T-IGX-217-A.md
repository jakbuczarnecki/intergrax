# T-IGX-217-A | publication proposal of execution mandate M-005 (INTELLIGENCE-X)

Implementer session: igx-implementer subagent of session 2204c711-b2c3-49a2-af65-08cffd3ef95f

## Scope

Trace record of the Operator chat order of 2026-12-07 to prepare, independently review and propose mandate M-005 for
the canonical INTELLIGENCE-X roadmap (renumbered from M-004, which Adaptive Harness Evolution took in #1060). This ticket authorizes nothing. The mandate takes effect only through the
Operator's own merge of the publishing pull request. No roadmap package is executed under this ticket.

## Write set

- `governance/mandates/M-005.yaml`
- `governance/mandates/M-006.yaml` (narrow mandate for `T-IGX-150-A`, record decision D11)
- `governance/tickets/T-IGX-079-E.md` (one D12 checkpoint)
- `docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_MANDATE_AUTHORIZATION_RECORD.md`
- `governance/tickets/T-IGX-079-F.md` (one proposal checkpoint)
- `governance/tickets/T-IGX-217-A.md`

## Test contract

- Mandate parse, source pin and path-scope check with `scripts/governance/mandate.py` against `origin/development`.
- `uv run python scripts/governance/verify_ticket_approvals.py` (push and CI).

## Review

Independent read-only review of the mandate and decision record before the pull request is opened.

## Lifecycle state

draft

# T-IGX-217-A | publication proposal of execution mandates M-005 (INTELLIGENCE-X) and M-006 (D11), and D12 record

Implementer session: igx-implementer subagent of session 2204c711-b2c3-49a2-af65-08cffd3ef95f

## Scope

Trace record of the Operator chat order of 2026-12-07 to prepare, independently review and propose mandate M-005 for
the canonical INTELLIGENCE-X roadmap (renumbered from M-004, which Adaptive Harness Evolution took in #1060). It also traces the later order of the same day: the
proposal of the narrow mandate M-006 for `T-IGX-150-A` (decision D11) and the record of the limited authorization D12
for candidates R and C. This ticket authorizes nothing. The mandates and decisions take effect only through the
Operator's own merge of the publishing pull request. No roadmap package or `T-IGX-150-A` work is executed under this
ticket.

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

# T-IGX-380-A | merge guard: post-merge review follow-ups of T-IGX-321-A

## Authorization

Delegated task of 2026-12-07: fix the non-blocking findings of the post-merge review of PR #1135. The change touches
protected paths and carries no `Mandate:` line, so the Operator merges it.

Implementer session: local_27495716-bf89-419e-a9ac-c4022f132e5e

## Scope

- The home directory of the desktop-record and headless-transcript lookups comes from the OS account, never from an
  environment variable.
- An unreadable desktop record, or one without `sessionId`, is reported and fails every comparison it could decide.
- The delegate-versus-implementer check of the strict approval grammar uses the desktop id aliases. The session
  identity code moves to `ticket_approval.py`, which is already a self-checked merge control.
- A failed informational check no longer ends `--wait-minutes` while another check is pending.
- Tests for `same_session` and the `--wait-minutes` bounds.
- Independent review of #1145: tests for the delegate-versus-implementer alias check.
- The guard and review subprocess runners always return text, so non-UTF-8 hook output (stderr, `git push`) no longer
  crashes `review-run` at the record push. Any other non-UTF-8 stdout is a tool failure, so identity comparisons
  (patch ids, ticket sections) never work on lossy text.

## Write set

- `scripts/governance/agent_merge.py`
- `scripts/governance/ticket_approval.py`
- `scripts/governance/igx_gov/review_record.py`
- `scripts/governance/igx_gov/review_run.py`
- `tests/unit/governance/test_ticket_approval_validator.py`
- `tests/unit/governance/test_agent_merge_guard.py`
- `tests/unit/governance/test_review_record.py`
- `tests/unit/governance/test_review_run.py`
- `governance/tickets/T-IGX-380-A.md`

## Lifecycle state

draft

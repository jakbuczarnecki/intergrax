# T-IGX-173-A | lean CI for PRs into development

## Scope

Cut the wait of PRs into `development`: `required_checks` in the merge policy mirrors a three-check `development`
ruleset (`ticket-governance`, `ci-smoke`, `boundary-gates`); `governance-fast`, `evol-x-b4-preflight` and
`ent-audit-fast` no longer run on PRs into `development` (still on PRs into `main` and after merge). The ruleset
edit (three checks, "up to date" off) is done by the Operator. Exact write set and tests are in the plan.

## Plan digest

Plan digest: e373f7cd3717653a3177efa54f7c697d7e95b94a9f15c25430d3bbd2ff46e81b
Plan: governance/tickets/plans/PLAN_T-IGX-173-A.md

## Approved

Approved: operator @ 2026-12-06T13:23:27+01:00

Source: the Operator merged PR #967 by hand and then instructed the closeout of this ticket in the implementer chat
(Operator words, English rendering: "Close ticket T-IGX-173-A").

## Test contract

- `uv run pytest tests/unit/governance/test_agent_merge_guard.py -q`.
- `uv run python scripts/governance/verify_trusted_policy_pin.py`.

## Out of scope

GitHub rulesets and settings, `main` protection, `scripts/governance/agent_merge.py`, `intergrax/`, `agents/`,
`applications/`, merge.

## Closeout

- PR #967 merged into `development` at `571888faad70cf30139679112807ff5aefee87e2` (head
  `d92d2325a8aba82dbb0b19af75984340dcfd7c99`, all checks green, the three slow jobs SKIPPED on the PR).
- Ruleset `Protect development` (26771061), set by the Operator and read back via `gh api`: required checks exactly
  `ticket-governance`, `ci-smoke`, `boundary-gates`; `strict_required_status_checks_policy: false`.
- `origin/development` `governance/merge_policy/protected_paths.yaml` `required_checks` holds the same three checks.
- Tests: `tests/unit/governance/test_agent_merge_guard.py` 276 passed; `verify_trusted_policy_pin.py` OK.
- Left as is (out of scope): `scripts/governance/verify_ent_audit_branch_protection.py` still expects the ent-audit
  checks to be required on `development`.

## Lifecycle state

closed

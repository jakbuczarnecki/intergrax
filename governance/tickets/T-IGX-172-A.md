# T-IGX-172-A | Historical Ref-trailer evidence for exactly six commits

## Scope

EXEC-ENV wave 1, D-2 option A: PR #866 (`development` -> `main`) `ticket-governance` is red because of exactly six
historical commits (four without a valid `Ref:` line, two with a `Ref:` to an untracked ticket). Add an evidence
list of exactly those six full SHAs (kind `historical_ref_evidence`, evidence only, no authority), read by
`verify_commit_ticket_refs.py` from the trusted ref only, never from the PR head; only exact listed SHAs are skipped
and every other commit stays strict. Step-0 facts (the six SHAs), design and tests are in the plan. Plan only; not
implemented in the wave PR.

## Plan digest

Plan digest: 24561cdc252f2dc9dda21eb6dd47df87810686c29b20de442fe47cdb44f84ede
Plan: governance/tickets/plans/PLAN_T-IGX-172-A.md

## Approved

Approved: operator-delegate @ 2026-12-06T11:45:38+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_EXEC_ENV_WAVE_1.md@8befb120d8f18038aede86dfd044883339e11277
Delegate session: local_253bc932-6cab-4c6f-935f-1474765f4eb9

Implementer session: local_e5198970-57e0-4c2f-899c-ffac5ece2ba5

An independent audit by a separate session is required before the Operator merge. The write set includes
`scripts/` and `tests/unit/governance/` (not agent-mergeable), so the PR is Operator-merged.

## Test contract

- `uv run pytest tests/unit/governance/test_ticket_ref_historical_evidence.py tests/unit/governance/test_ticket_ref_ci_mode.py tests/unit/governance/test_dcp_commit_ticket_refs.py -q`
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`
- PR #866 `ticket-governance` rerun green after the merge; run id recorded here (DoD-4).

## Out of scope

Product paths, `.github/`, `governance/dcp-commit-ref-config.yaml`, rulesets and GitHub settings, any other SHA,
history rewrite.

## Lifecycle state

plan_approved

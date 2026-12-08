# T-IGX-321-A | merge guard: informational UNSTABLE, testing_support tier, bounded wait value, session aliases

## Authorization

Operator chat decision 2026-12-07: implement the four fixes; no test runs required. The change touches protected paths
and carries no `Mandate:` line, so the Operator merges it.

Implementer session: local_b11045f4-3ba2-45c2-ab08-6c27e50aa6a6

## Scope

- C6 accepts `UNSTABLE` only when C3 passes, some check is not green and every such check is informational and not
  required.
- `testing_support/` leaves `mandate_mergeable` (Operator tier again); the other T-IGX-285-A protections stay.
- `--wait-minutes` accepts only finite values from 0 to 30.
- C1, C4/C5, File Exchange and `review-record` treat the desktop host id and transcript ids of one session as the same session; without a desktop record the
  ids are compared as strings; an unreadable record of a compared id fails the check.

## Write set

- `scripts/governance/agent_merge.py`
- `scripts/governance/igx_gov/review_record.py`
- `governance/merge_policy/protected_paths.yaml`
- `tests/unit/governance/test_agent_merge_guard.py`
- `governance/tickets/T-IGX-321-A.md`

## Lifecycle state

draft

## Review

Review: PASS @ 58f4505a0e36d6578ef68f0d9a35a7edb6ee0a0f
Reviewer session: local_7a60f43b-8d3c-4aaa-adb7-de556a8230dc
Reviewed PR: #1135 merged as 4566fe39478f37725c371789fb81e72964d651d4

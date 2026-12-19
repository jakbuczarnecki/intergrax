# T-IGX-396-A | Exempt published history from the push Ref check; hermetic session env; finite admission wait
Mandate: governance/mandates/M-010.yaml
Implementer session: local_531250eb-59ce-48d6-a47c-f32423a4a524

## Scope
Recorded from the Operator chat order "EXECUTION ENVIRONMENT - FINAL REMEDIATION & OPERATIONAL QUALIFICATION", which approves the minimal F09 fix and the two regression defects. Operator-tier paths; the Operator merges.

- F09: push mode of the commit Ref gate checks HEAD minus history reachable from the SHA of `development` read at the push URL of `origin` (`git ls-remote`). That SHA is the only exemption base. An unverifiable destination, a missing object or a failing `git log` fails the check. All gate git calls ignore replace refs and grafts. Range and CI modes are otherwise unchanged.
- The Cursor stop-guard test helper no longer leaks `CLAUDE_CODE_SESSION_ID` into the CLI subprocess.
- The pytest admission wait is always finite (invalid, non-finite or negative: 300 s; cap 3600 s; 0 fails at once).

## Write set
- `scripts/governance/verify_commit_ticket_refs.py`
- `testing_support/pytest_admission.py`
- `tests/unit/governance/test_ticket_ref_ci_mode.py`
- `tests/unit/governance/test_cursor_stop_guard.py`
- `tests/unit/testing_support/test_pytest_admission.py`
- `governance/tickets/T-IGX-396-A.md`

## Test contract
RED before the change, GREEN after: the three touched test files, `test_ticket_ref_historical_evidence.py`, `test_dcp_commit_ticket_refs.py` and `test_cursor_development_push.py`. Logs: `.tmp/proof/T-IGX-396-A/{red,green}.log`.

## Acceptance
- An inherited commit already on remote development no longer blocks a push; a new commit or merge commit touching product paths still needs a Ref.
- A local tracking ref, upstream branch, replace ref or graft adds no exemption; an unreachable remote or a missing object fails closed.
- A different hook destination fails closed only when `PRE_COMMIT_REMOTE_URL` is set. The repository's `.githooks/pre-push` does not set it, so otherwise a push to another remote is judged against `origin` development.
- No existing test is removed or weakened.

## Lifecycle state
quality_gate

## Review
Independent review pending.

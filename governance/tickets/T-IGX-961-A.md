# T-IGX-961-A | File Exchange acceptance: close residual notes from the T-IGX-960-A audit

## Origin

Independent audit of PR #893 (T-IGX-960-A, merged as `460656c33`), verdict PASS_WITH_NOTES. This ticket collects the
audit notes N1..N6. Line references below are to `scripts/governance/file_exchange_accept.py` at `460656c33`.

## Scope

Write set (future fix): `scripts/governance/file_exchange_accept.py` and
`tests/unit/governance/test_file_exchange_accept.py`. Security-control change: an independent audit is mandatory before
merge.

Fixes:

- **N2 (fix, low, ~:192-196).** When `Verified product paths` is present, the candidate's baseline diff is not added
  to the protected set, so a scope breach outside the declared field and the product write paths can be overwritten by
  a foreign commit without detection. Fix: always union the baseline diff into the protected set.
- **N3 (fix, low, ~:195 and :144-162).** `Verified product paths` is split on `,` while `Product write paths` uses `;`;
  a misauthored `a;b` becomes one literal entry and fails open. Fix: reject (fail closed) entries that contain `;` or
  internal whitespace.
- **N5 (fix, low, availability only, ~:117-122).** An unrelated foreign failure after the candidate's last success
  yields RECOVERY with `REPORT_COMPLETE_CONTRADICTED_BY_CI`; the direction is safe but the reason is misleading. Fix: a
  distinct, accurate reason label (still non-ACCEPTED unless the plan decides otherwise).
- **N6 (fix, info, tests).** The pending/cancelled test asserts only `code in (2, 3)`; assert the exact `CI_PENDING` or
  `CI_RERUN_REQUIRED` outcome. Add a test for a failure on a coordination-only non-candidate commit. Add a test for all
  same-tree runs green plus a newer foreign failure.

Accepted residuals (document, no behaviour change unless the plan decides otherwise):

- **N1 (document, low, ~:97-108 and :296).** If the candidate has no runs of its own, a green foreign commit with a
  different tree is accepted. This is by design (PLAN-A 4a: protected and CI-defining paths are identical); the
  residual is the absence of CI evidence on the candidate's own tree. Document it in the module docstring.
- **N4 (document, low).** Gate checks read paths that are not in the protected set: `governance/` data
  (`validate_policy_registry`, `verify_trusted_policy_pin`), `docs/` (`check_docs_domain_pairs`) and unprotected
  `scripts/` subtrees imported by tests. Document as known; optionally list as future hardening.

## Plan digest

Plan digest: pending

No plan file yet. The plan (`governance/tickets/plans/PLAN_T-IGX-961-A.md`) and its digest are recorded when the plan
is written.

## Test contract

`uv run pytest tests/unit/governance/test_file_exchange_accept.py` passes (existing tests unchanged in meaning, new
tests per N6); ruff check, ruff format --check and pyright pass on the two changed Python files.

## Out of scope

`file_exchange_contract.py`, the SPEC/REPORT templates, workflows, GitHub settings, product trees (`intergrax/`,
`agents/`, `applications/`), existing SPEC/REPORT artifacts.

## Approval status

Not approved. This ticket awaits an Operator approval of a plan digest and a delegate signature recorded by a separate
session. The implementer must not be the delegate or the auditor.

## Lifecycle state

plan_pending

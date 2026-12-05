# T-IGX-146-A - Second independent audit of PR 924 (confirmation and additions)

- Auditor session: a separate session started by session `local_d0c7f8a4-a429-4ad8-93ca-3de0d77de336` for this audit
  only. It did not plan, implement or sign T-IGX-146-A.
- Audited head: `be8d68d485b9002d45d27400cb7fcd42736ef886`, read in a detached worktree. The PR branch was not edited.
- Relation to `T-IGX-146-A_AUDIT_REPORT.md` (PR 937): this session reproduced its probes before it learned that the
  first report existed, then read it. This record does not replace it; it confirms it and adds A-1 to A-3.
- Date: 2026-12-05.

## Verdict

**FAIL.** Do not merge PR 924 at this head.

## Confirmed

- F-1 (High, blocking): a tolerated new workflow file can carry `name: Regression gate`. `workflow_state` matches runs by
  `workflowName` only and keeps the latest run per commit, so a real failure on the foreign commit or on P is superseded
  and the result is ACCEPTED. Control: the real failure alone stays OPEN. On the base code any `.github/` change voided.
- F-2 (Medium): `scripts/ci/run_ci_smoke_pytest.py` and `scripts/ci/script_paths.py` are tolerated although the anchored
  runner depends on them. `tests/unit/conftest.py`, which defines the smoke test set the runner executes, is also
  tolerated.

## Additions

- A-1 (High, same root cause as F-1): variants. The decoy success also wins over a real gate run that is still in
  progress (older `updatedAt`). A later success under the name `File Exchange` likewise supersedes a real File Exchange
  failure on P. A fix must cover both required workflow names and the pending case, not only a completed failure.
- A-2 (Medium): the plan says the verifier "cannot be weakened through the tolerance" and that File Exchange tests and
  fixtures are anchors. These are tolerated: `scripts/__init__.py` and `scripts/governance/__init__.py` (executed when
  the reconciler imports its contract module as a package), a new `scripts/governance/argparse.py` (would shadow the
  standard library when the reconciler runs as a script) and `tests/unit/governance/fx_trusted_fixture.py` (loaded by
  `test_file_exchange_trusted_admission.py`; its name does not match the anchor rule). The probes show only that a
  green-gate ACCEPTED results for these paths; they do not execute injected code. Recommendation: anchor these paths, or
  correct the claim and record the residual.
- A-3 (Low, rationale): the plan calls a green gate on P's content "at least as strong as candidate-only evidence". A
  foreign change may delete or skip tests, so this does not follow. Tolerating `tests/` is the approved D-1; only the
  wording overstates it. By code reading, not probed.

## Evidence

- `uv run pytest` on `test_file_exchange_accept.py`, `test_file_exchange_accept_foreign_ci.py` and 16 temporary probes:
  the PR tests passed (129). In that run two probes failed because of a probe defect (debug output captured before the
  verdict line); after removing it all 16 probes passed, and one added File Exchange probe passed separately.
- Probes ran from a temporary, uncommitted file and assert the unwanted ACCEPTED (plus the control and anchor checks).
- `ruff check` on the three Python files: clean.
- `plan_digest.py`: `3cfdfb43fc9f2ac542260d4dd1fae991c5d3828a46fb904765b6978bb6c89083`, equal to the approved digest.
- Process note: implementation commit `35561905e` (10:00) predates the recorded approval `a3bfd5d4c` (10:54), and the PR
  description still says approval is pending.

## Recommendation

The implementer fixes F-1 and A-1 with tests, decides F-2 and A-2, and requests a re-audit of the delta.

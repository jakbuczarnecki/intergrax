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

quality_gate

State note: implemented on branch `igx/t-igx-172-a` (implementer session above). Draft PR to `development`; an
independent audit by a separate session and the Operator merge are open, then the PR #866 rerun (DoD-4).

## Checkpoint (implementation)

- Step 0: `.github/workflows/ticket-governance.yml` checks out the PR head sha with `fetch-depth: 0`, which fetches
  all branches as `refs/remotes/origin/*`, so `origin/development` resolves in the PR #866 checkout; for PR #866 the
  head is `development` itself, so `origin/development` is equal to (or an ancestor of) HEAD and is the trusted ref.
  No `.github/` change. The CI-mode gate over `origin/main..origin/development` (`origin/development` @
  `8befb120d`) reported exactly the six SHAs of the plan, so the list was written unchanged.
- `uv run pytest tests/unit/governance/test_ticket_ref_historical_evidence.py tests/unit/governance/test_ticket_ref_ci_mode.py tests/unit/governance/test_dcp_commit_ticket_refs.py -q`: 20 passed.
- `uv run python scripts/governance/verify_commit_ticket_refs.py --mode push`: OK.
- `verify_commit_ticket_refs.py --ci --mode range --rev-range origin/main..origin/development` (local, before the
  merge): exit 1, the same six SHAs, as designed: the list is not yet on the trusted ref `origin/development`, and
  the PR-head copy is ignored. Simulation with the list applied as it will be at the trusted ref after the merge
  (`verify_range(..., strict=True, historical=<list>)` over the same range): the six SHAs are printed as
  `[INFO] historical Ref evidence`, 0 errors.
- Known limit (by design of the plan): a rerun of an old run whose head is behind a later `origin/development`
  falls back to the merge-base, which has no list, so it stays strict; a fresh run on the current head is needed.
- Audit FAIL fix (on top of `a56240b82`): F1 `TRUSTED_EVIDENCE_REF` is now the full ref
  `refs/remotes/origin/development` (a tag `origin/development` cannot shadow it; `git show` reads the resolved
  sha); F2 tests added (tag shadow with a widened list, PR head extends {A} to {A,B} so B fails, no trusted ref keeps
  every commit strict); F3 (`.github/` range base) out of scope. The test contract, `--mode push` and ruff
  are run on the fix commit before the push; their results are in the PR #964 comment for this fix.

## Review

Review: PASS @ 3bb362d337841ebc8251b805d76091ffaab1e77a
Reviewer session: local_d279c37b-da5d-4977-a69d-1eec6ea33758

Independent re-audit (separate session; not implementer, delegate or wave reviewer). The earlier FAIL @ 2b867ebac
(F1 tag shadowing of the trusted ref, F2 test gaps) is resolved at this head; F3 (`.github/` range base by short
name) is pre-existing and out of scope. Details are in the PR #964 comments.

# PLAN T-IGX-960-B - per-commit Regression gate push runs and guide update

Base: `development` @ 2f37d6b72. Branch: `sdd/t-igx-960` (worktree `_wt/intergrax/t960`). Companion: T-IGX-960-A.

## Goal

Regression gate push runs on development share one concurrency group (`regression-gate-push-<ref>-smoke`) with
`cancel-in-progress` false; GitHub still replaces an older queued run when a newer one queues, so rapid merges cancel
earlier runs (run 47378214720 on 965c8ad54 was cancelled after three later merges). A cancelled run on a candidate
gives `CI_RERUN_REQUIRED`, which blocks acceptance.

## Operator decision

- OD-140-2: same instruction as OD-140-1 (relayed 2026-12-04): stop the push-run cancellation and update the guide.
  The CI workflow change itself needs the Operator's yes to the digest, as for T-IGX-117-A.

## Design

In the `concurrency.group` expression, the final `format(...)` gets a fourth element: `github.sha` when
`github.event_name == 'push'`, otherwise the constant `all`. Result: push runs get one group per commit (never cancelled
or replaced); `pull_request`, `workflow_dispatch` groups and the `cancel-in-progress` expression are unchanged.
Cost: concurrent runs on rapid merges (more runner use). `coordination/README.md` gets a short section describing the
rules of T-IGX-960-A (first-parent P, protected-path evidence set, the optional `Verified product paths` SPEC field,
fail-closed fallback, the always-protected CI-defining paths including the gate script trees, and the failure-precedence rule for the equivalence set (failed, pending or cancelled)).

## Write set

- `.github/workflows/unit-tests.yml` (the final `format(...)` line of the group expression only)
- `coordination/README.md` (one added section)
- `governance/tickets/T-IGX-960-B.md`
- `governance/tickets/plans/PLAN_T-IGX-960-B.md`

Out of scope: jobs, triggers, `cancel-in-progress`, other workflows, scripts, tests, product trees, GitHub settings.

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Delegate (fresh) | Record the approved plan digest. | `verify_ticket_approvals` |
| 2 | Implementer | Edit the group expression; add the README section. | YAML parse; diff is the intended lines |
| 3 | Independent auditor | Audit together with T-IGX-960-A. | audit record |

## Rollback

Revert the commit.

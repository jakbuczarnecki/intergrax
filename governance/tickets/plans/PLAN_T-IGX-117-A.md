# PLAN T-IGX-117-A - run the Regression gate on pushes that touch governance/tickets/**

Base: `development` @ a2ab8e0b9. Branch: `sdd/t-igx-117-a` (worktree `_wt/intergrax/ec-0010`).

## Goal

`.github/workflows/unit-tests.yml` excludes `**/*.md` from `push.paths`, except two T-IGX-099-A files. Ticket and plan
changes under `governance/tickets/` are SDD authority changes, yet merges that touch only them (for example PR 841 and
PR 843) get no Regression gate push run. `file_exchange_accept` counts only push runs on the evidence set, so after
such merges no candidate can be reconciled to ACCEPTED (EC-0009 and EC-0010). This batch generalizes the T-IGX-099-A
precedent: it adds `governance/tickets/**` to `push.paths`. It adds coverage and removes no gate, job or trigger.

## Operator decision

- OD-CI-117-1: "Yes, change CI" (Operator, 2026-12-04, answer to a question naming "Regression gate on
  governance/tickets/**", relayed by the orchestrator session `local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7`); standing
  instruction: run the full implementation to the end and choose the recommended steps when in doubt.

## Write set

- `.github/workflows/unit-tests.yml` (one comment line and one `push.paths` entry)
- `governance/tickets/T-IGX-117-A.md`
- `governance/tickets/plans/PLAN_T-IGX-117-A.md`

Out of scope: every other workflow line, jobs, `pull_request` and `workflow_dispatch` triggers, the existing exclusions
(`docs/**`, `**/*.md`), tests, scripts, product trees, File Exchange artifacts. No test pins `push.paths`; no pin changes.

## Steps

| # | Session | Action | Tests |
|---|---|---|---|
| 1 | Implementer | Add the `governance/tickets/**` entry after the exclusions (later patterns win). | YAML parse of the workflow |
| 2 | Delegate (fresh) | Record the approved plan digest (strict delegate grammar). | `verify_ticket_approvals` |
| 3 | Implementer | Pull request, CI, merge with `--match-head-commit`; the development push run on the merge commit must exist and be green. | `gh pr checks`, `gh run watch` |

## Success gates

1. The workflow parses and its net diff is the two added lines only.
2. The push run on the merge commit exists (proves the change) and is green including `governance-fast`.
3. The net diff contains only the write set above.

## Stop conditions

- Red CI not caused by this change: ESCALATION.
- A foreign non-coordination merge lands before the EC-0010 candidate is fixed on this merge commit: ESCALATION.

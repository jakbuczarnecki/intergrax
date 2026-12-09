# EXEC-ENV package flow

Short guide for running a product package from an Operator mandate to an agent merge by `igx_gov merge`.
Source: EXEC-ENV decision wave 1 (`governance/tickets/plans/PLAN_T-IGX-170-A.md`, step X4, DoD-1), replaced by the
mandate model (T-IGX-177-A, `governance/mandates/README.md`).

## 1. Mandate

- The Operator merges one mandate `governance/mandates/M-NNN.yaml` (requirements, scope, allowed paths, operations,
  budget, validity). It authorizes every routine package inside it; no per-package approval, delegation record or
  pre-published plan.
- Each package gets one minimal traceability record `governance/tickets/T-IGX-<NN>-<L>.md` (`/igx-autonomy`, Publication by guard class):
  `Mandate:`, `Implementer session:`, `## Lifecycle state`, `## Write set`, `## Review`. It rides in the package PR.

## 2. One PR per package

Each package gets its own branch and PR to `development`. Commits land in this order:

1. Implementation commits by the `Implementer session:` named in the record, limited to its write set and the
   mandate paths, each with the trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`.
2. Review: a separate reviewer session (never any current or previous implementer) runs
   `uv run python -m scripts.governance.igx_gov review-record --pr <n> --ticket <path> --sha <head> --session <id>`,
   which appends `Review: PASS @ <sha>` plus `Reviewer session:` to the record `## Review` and pushes that
   ticket-only commit (T-IGX-178-A). A headless alternative is `igx_gov review-run` (session `cli_<uuid>`). The `igx-reviewer` subagent is an advisory pre-review only. Overview: [ARCHITECTURE.md](../devos/ARCHITECTURE.md).
3. Closure: lifecycle states and transitions follow `governance/agent-control-plane/task_lifecycle.yaml` (`closed` is reachable only from `ready_for_audit`). Record-only commits after the reviewed sha are allowed.

## 3. Merge

1. `uv run python -m scripts.governance.igx_gov merge --dry-run` on the PR must exit 0.
2. Run the real `uv run python -m scripts.governance.igx_gov merge`.
3. The merging session is never an implementer; for a mandate record the reviewer may merge after its own PASS.
4. The merge squashes by default; a record with `History: preserve` is merged with a merge commit.

## 4. Human-merge causes

`igx_gov merge` returns exit 3 (or fails check C4) and the PR goes to a human merge when any of these hold:

- The record has no valid `Mandate:` on `origin/development` (a new ticket without a mandate is never an
  authorization), or the mandate does not permit `guarded_merge`.
- The PR touches decision or authorization records, `governance/mandates/` or any path outside `agent_mergeable` in
  `governance/merge_policy/protected_paths.yaml`, or outside the record write set and the mandate paths.
- The PR carries no review (C4), or the record lacks `Implementer session:` or `## Review`.

Tickets authorized before the mandate model keep their recorded legacy approval ([`IGX-SDD-REFERENCE.md`](../devos/IGX-SDD-REFERENCE.md),
Legacy contracts) or migrate to a mandate (`governance/mandates/README.md`); no new package uses that path.

Budget: the mandate `budget.policy` must exist; `budget.limits` is a process limit. No gate reads cost or token
data, so cost is not mechanically enforced.

## References

- Mandates: `governance/mandates/README.md`, `scripts/governance/mandate.py`.
- Merge policy: `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`.
- Lifecycle states: `governance/agent-control-plane/task_lifecycle.yaml`.
- Ticket checks: `scripts/governance/verify_ticket_approvals.py`, `scripts/governance/verify_ticket_lifecycle.py`,
  `scripts/governance/verify_commit_ticket_refs.py`.

# EXEC-ENV wave flow

Short guide for running an EXEC-ENV ticket wave from the wave record to an agent merge by `igx_gov merge`.
Source: EXEC-ENV decision wave 1 (`governance/tickets/plans/PLAN_T-IGX-170-A.md`, step X4, DoD-1).

## 1. Wave record

- One Operator-merged record under `docs/project/maintainers/qualification/` names each ticket by exact ID under
  `## Authorized tickets` (table row and `Authorized:` line), with its plan digest.
- The wave's ticket scaffolds (`governance/tickets/T-IGX-<NN>-<L>.md`) and plans
  (`governance/tickets/plans/PLAN_T-IGX-<NN>-<L>.md`) ride in the same Operator-merged PR.

## 2. One PR per ticket

Each ticket gets its own branch and PR to `development`. Commits land in this order:

1. Delegate approval commit: strict `operator-delegate` block in `## Approved`, lifecycle `plan_approved`, made by
   the designated delegate session.
2. Implementation commits by the `Implementer session:` named in the ticket, limited to the plan write set, each
   with the trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`.
3. Review: `Review: PASS @ <sha>` plus `Reviewer session:` in the ticket `## Review`, by a session other than the
   implementer.
4. Closure: lifecycle `closed`. Ticket-only commits after the reviewed sha are allowed.

Do not edit the `## Approved` block after approval; a changed block needs re-approval.

## 3. Merge

1. `uv run python -m scripts.governance.igx_gov merge --dry-run` on the PR must exit 0.
2. Run the real `uv run python -m scripts.governance.igx_gov merge`.
3. The merging session is neither the implementer nor the reviewer of the ticket.

## 4. Human-merge causes

`igx_gov merge` returns exit 3 (or fails check C4) and the PR goes to a human merge when any of these hold:

- The PR touches delegation or decision records (`docs/*delegation*`, `docs/*decision_register*`,
  `docs/*authorization_record*`).
- The PR carries an approval only, without a review (C4).
- The PR adds a new plan whose write set is not yet on `origin/development`.
- The approval block changed after approval (re-approval required).
- The ticket lacks `Implementer session:` or `## Review`.
- The PR touches any path outside `agent_mergeable` in `governance/merge_policy/protected_paths.yaml` or outside
  the plan write set.

## References

- Merge policy: `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`.
- Lifecycle states: `governance/agent-control-plane/task_lifecycle.yaml`.
- Ticket checks: `scripts/governance/verify_ticket_approvals.py`, `scripts/governance/verify_ticket_lifecycle.py`,
  `scripts/governance/verify_commit_ticket_refs.py`.

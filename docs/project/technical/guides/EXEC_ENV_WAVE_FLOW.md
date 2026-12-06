# EXEC-ENV package flow

Short guide for running a product package from an Operator mandate to an agent merge by `igx_gov merge`.
Source: EXEC-ENV decision wave 1 (`governance/tickets/plans/PLAN_T-IGX-170-A.md`, step X4, DoD-1), replaced by the
mandate model (T-IGX-177-A, `governance/mandates/README.md`).

## 1. Mandate

- The Operator merges one mandate `governance/mandates/M-NNN.yaml` (requirements, scope, allowed paths, operations,
  budget, validity). It authorizes every routine package inside it; no per-package approval, delegation record or
  pre-published plan.
- Each package gets one minimal traceability record `governance/tickets/T-IGX-<NN>-<L>.md` (`/igx-devos-trace-record`):
  `Mandate:`, `Implementer session:`, `## Lifecycle state`, `## Write set`, `## Review`. It rides in the package PR.

## 2. One PR per package

Each package gets its own branch and PR to `development`. Commits land in this order:

1. Implementation commits by the `Implementer session:` named in the record, limited to its write set and the
   mandate paths, each with the trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`.
2. Review: `Review: PASS @ <sha>` plus `Reviewer session:` in the record `## Review`, by a session other than the
   implementer.
3. Closure: lifecycle `closed`. Record-only commits after the reviewed sha are allowed.

## 3. Merge

1. `uv run python -m scripts.governance.igx_gov merge --dry-run` on the PR must exit 0.
2. Run the real `uv run python -m scripts.governance.igx_gov merge`.
3. The merging session is never the implementer; for a mandate record the reviewer may merge after its own PASS.

## 4. Human-merge causes

`igx_gov merge` returns exit 3 (or fails check C4) and the PR goes to a human merge when any of these hold:

- The record has no valid `Mandate:` on `origin/development` (a new ticket without a mandate is never an
  authorization), or the mandate does not permit `guarded_merge`.
- The PR touches decision or authorization records, `governance/mandates/` or any path outside `agent_mergeable` in
  `governance/merge_policy/protected_paths.yaml`, or outside the record write set and the mandate paths.
- The PR carries no review (C4), or the record lacks `Implementer session:` or `## Review`.

Tickets authorized before the mandate model keep their recorded legacy approval (`/igx-devos-package-delivery`,
Legacy contracts); no new package uses that path.

## References

- Mandates: `governance/mandates/README.md`, `scripts/governance/mandate.py`.
- Merge policy: `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`.
- Lifecycle states: `governance/agent-control-plane/task_lifecycle.yaml`.
- Ticket checks: `scripts/governance/verify_ticket_approvals.py`, `scripts/governance/verify_ticket_lifecycle.py`,
  `scripts/governance/verify_commit_ticket_refs.py`.

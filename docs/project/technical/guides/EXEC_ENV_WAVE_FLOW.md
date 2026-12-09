# EXEC-ENV package flow

Short guide for running a product package from an Operator order to an agent merge by `igx_gov merge`.
The canonical rules are **Delivery** and **Autonomy** in [`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md);
this page only orders the steps. Mandates and per-task tickets are retired (PR 1345); the historical flow is in git
history and `governance/tickets/` (archive, non-binding).

## 1. Authorization

- The Operator's order in chat (or an accepted plan) authorizes the task and its scope. No mandate, ticket, `Ref:`
  trailer, plan digest or other authorization artifact is created.

## 2. One PR per package

1. Implementation on an own branch (`/igx-worktree`), proportionate tests, commit, push, `gh pr create`; the PR
   description is the record.
2. Elevated paths (guard class `elevated` in `governance/merge_policy/protected_paths.yaml`) also need an independent
   review in the PR description: `Implementer session:`, `## Review` with `Review: PASS @ <head sha>` and
   `Reviewer session:`, plus the non-weakening check. A separate reviewer session (never an implementer) writes it
   with `uv run python -m scripts.governance.igx_gov review-record --pr <n> --sha <head> --session <id>` or headless
   with `igx_gov review-run`. The `igx-reviewer` subagent is an advisory pre-review only.
3. `History: preserve` in the PR description selects a merge commit; the default is a squash.

## 3. Merge

1. `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <head> --session <id>`.
2. Exit 2 is a fixable gate failure: fix the cause and re-run (2 ineffective attempts, then `ESCALATION`).
3. Exit 3 only for an Operator-tier path, a changed merge-control or invalid policy file, or a reserved decision. The
   guard prints `OPERATOR MERGE READY` when every agent check passes; only then is the Operator asked to merge.

## References

- Merge policy: `governance/merge_policy/protected_paths.yaml`, `scripts/governance/agent_merge.py`.
- Overview: [ARCHITECTURE.md](../devos/ARCHITECTURE.md), [DELIVERY-LAYER.md](../devos/DELIVERY-LAYER.md).

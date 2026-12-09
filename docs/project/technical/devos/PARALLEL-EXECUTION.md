# Parallel agent execution

Summary. Full description: [AGENT-OPERATING-LAYER.md, sections 3 and 5](./AGENT-OPERATING-LAYER.md#3-skills-and-subagents).

Intergrax uses procedural fencing, typed subagents and git worktrees. There is no database lease.

## Rules

1. One package = one executor = one worktree. Skill: `/igx-worktree`.
2. A second agent on the same package stops; record `Lease holder:` in the ticket or use the advisory `ticket_lock.py`.
3. Commit rights are `may_commit` in [`role_registry.yaml`](../../../../governance/agent-control-plane/role_registry.yaml). The
   implementer commits on its own branch with `Ref:`. The orchestrator does not commit or integrate branches; it may push a
   committed subagent branch, open the PR, and merge only via `igx_gov merge` (`may_merge: guarded`). No subagent closes a
   batch or declares G6 PASS. The parent checks `DONE` against git.
4. Every ready independent package starts at once, one `igx-implementer` each: `min(ready packages, max_parallel, resources)`; resources are >= 3 GB free RAM per concurrent pytest, >= 12 GiB free disk per new worktree and <= 10 pytest machine-wide (core). Serialize only on a real dependency or a shared file. The orchestrating session does not implement packages (`/igx-autonomy`, Parallelism).

## Decision tree

| Need | Mechanism |
|------|-----------|
| Read-only search | native `Explore` (cap: `role_registry.yaml`); `general-purpose` is denied |
| Isolated code change | `igx-implementer` (isolation `worktree`, parallel up to `max_parallel` in `governance/agent-control-plane/role_registry.yaml`) |
| Single change set | One implementer within the ticket write set; a session given one change implements it itself |
| Review of an elevated PR | `igx_gov review-run` (headless, independent); `igx-reviewer` is a Cursor integrator gate only |

## Worktrees

- The single checkout on `development` is the default delivery surface; a worktree is opt-in (parallel implementer, named
  plan slug, or an explicit Operator request).
- Layout: `<parent-of-main-checkout>/_wt/<repo-name>/<slug>`, for example `D:/Projekty/_wt/intergrax/<slug>`. Slug:
  lowercase `[a-z0-9-]`, at most 24 characters. Never inside the repository, `.tmp/` or `.claude/worktrees/`.
- Create with `uv run python scripts/cursor/igx_worktree_layout.py suggest-add --slug <slug> ...`, then
  `git worktree add -b <branch> <path> <base>` (or `--detach <sha>`).
  `scripts/governance/worktree/new-worktree.ps1 -TicketId <id>` does both: path `<parent>/_wt/<repo>/<slug>`, branch `igx/<slug>`, base `origin/development`.
- Never alter another worktree or the main checkout. Remove your own with `git worktree remove` and `git worktree prune`.
- After creating one: `uv sync`, then `igx_gov bootstrap` and `igx_gov doctor`.

See [`governance/workflows/WORKTREES.md`](../../../../governance/workflows/WORKTREES.md) and the `igx-worktree` skill.

# Git worktrees (Delivery DevOS)

Layer A guidance. Canonical skill: `/igx-worktree` (`agent-env/skills/igx-worktree/SKILL.md`). Context:
[ARCHITECTURE.md](../../docs/project/technical/devos/ARCHITECTURE.md).

## Default

A single checkout on `development` is the default delivery surface. Create a worktree only for an approved parallel
implementer, a plan slug or an explicit Operator request. One active executor per ticket.

## Layout

Worktrees live outside the repository at `<parent>/_wt/<repo-name>/<slug>`, never under `.tmp/`, `.claude/worktrees/` or
inside the main checkout. Get the exact command from the helper:

```powershell
uv run python scripts/cursor/igx_worktree_layout.py suggest-add --slug <slug> --detach <sha>
```

The Cursor shell guard denies `git worktree add` to any other destination. Session evidence stays under `.tmp/session/`.

## After checkout

```powershell
uv sync
uv run python -m scripts.governance.igx_gov bootstrap
uv run python -m scripts.governance.igx_gov doctor
```

## Merge back

Open one PR per package from the worktree branch. After `igx_gov ticket` passes and the C4 review is recorded, the agent
merges with `uv run python -m scripts.governance.igx_gov merge` (checks C1-C8). Only PRs that touch operator-tier paths
wait for an Operator merge (`OPERATOR MERGE READY`). Lifecycle states and transitions are defined in `governance/agent-control-plane/task_lifecycle.yaml`.

## Helper script

`scripts/governance/worktree/new-worktree.ps1 -TicketId <id> [-Slug <slug>] [-BaseBranch development]` follows the
`igx-worktree` skill: it creates `<parent>/_wt/<repo-name>/<slug>` on branch `igx/<slug>` from `origin/<BaseBranch>`
(slug lowercased to `[a-z0-9-]`, at most 24 characters), also when run from inside another worktree.

See [`PARALLEL-EXECUTION.md`](../../docs/project/technical/devos/PARALLEL-EXECUTION.md).

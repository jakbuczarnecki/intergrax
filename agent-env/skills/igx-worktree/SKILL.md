---
name: igx-worktree
description: Create and use git worktrees for agents - the _agent layout, slugs, scratch dirs and the rules for the main checkout
---

# igx-worktree


## Default

- **Claude Code:** each package on its own branch in its own worktree (`git worktree add -b <branch> <parent>/_wt/<repo-name>/<slug> origin/development`); the main checkout stays on `development`.
- **Cursor direct execution:** single checkout on `development` at the repository root is the default delivery surface (`/igx-cursor-direct-execution`, `/igx-enterprise-delivery`).
- In Cursor, **do not** create a worktree for routine implementation, PR publication, or W3 qualification unless the operator explicitly requests worktree mode (Software Factory `/igx-native-run-plan`, approved parallel implementer, or a named plan slug).
- Read-only research subagents may use the main checkout; they must not modify it.

Worktrees live in ONE place **outside the repository**, never inside it, inside another worktree or at a drive root.

## Forbidden worktree locations

Never run `git worktree add` under:

- `.tmp/` (including `.tmp/session/<task>/`, `.tmp/worktrees/`, `.tmp/proof/`)
- `_agent/`, `.claude/worktrees/`, or any path inside the main checkout
- Cursor-managed trees under `%USERPROFILE%/.cursor/worktrees/` for **new** agent worktrees (leave existing IDE trees alone)

Session evidence, handoffs and logs stay under `.tmp/session/<task>/` only — that directory is **not** a worktree root.

Cursor `beforeShellExecution` denies `git worktree add` unless the destination is under `<parent>/_wt/<repo-name>/<slug>`. Use the layout helper before adding:

```powershell
uv run python scripts/cursor/igx_worktree_layout.py suggest-add --slug <slug> --detach <sha>
```

## Layout

- Location: `<parent-of-main-checkout>/_wt/<repo-name>/<slug>` (example: `D:/Projekty/_wt/intergrax/af-0003-qual`):

```bash
MAIN="$(dirname "$(git rev-parse --path-format=absolute --git-common-dir)")"   # main checkout root, also inside a worktree
REPO="$(basename "$MAIN")"
WT_BASE="$(dirname "$MAIN")/_wt/$REPO"
mkdir -p "$WT_BASE"
git -C "$MAIN" worktree add --detach "$WT_BASE/<slug>" <sha>                  # or: -b <branch> "$WT_BASE/<slug>" <base>
```

## Rules

- `<slug>`: lowercase `[a-z0-9-]`, max 24 chars, named after the ticket or task (`t-igx-019-r3`).
- Keep the full path under ~60 characters (Windows MAX_PATH is 260 and fixtures nest deeply); shorten the slug.
- If the parent of the main checkout is itself inside a git repository, or `MAIN` cannot be resolved, escalate (missing access) and create nothing.
- Scratch and temporary test directories (for example `pytest --basetemp`) go under `<wt-base>/_scratch/<slug>`: short paths, outside the repo, create the parent first.

## Approved plan

Creating this worktree is allowed when the active plan and its write set name the slug. `git worktree add -b <branch>` and `git worktree add --detach` do that without switching the main checkout. Branch safety still forbids `git checkout -b`, `git switch -c`, `git switch --detach`, and `git checkout <sha>` in the main checkout.

## Working rules

- Scope Grep, Glob and `find` to the directory you need. Never recurse across worktrees, `.claude/`, `.tmp/` or `_wt`.
- The main checkout is read-only for parallel agents (it may hold uncommitted work): no pull, reset, stash or checkout there. Work in your own worktree.
- Do not touch, rebase, reset or delete worktrees you did not create. Remove your own with `git worktree remove <path>` and `git worktree prune`.
- Worktrees the Claude app creates itself (`.claude/worktrees/`) are left as they are and kept out of searches.

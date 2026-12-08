---
name: igx-worktree
description: Create and use git worktrees for agents - the _agent layout, slugs, scratch dirs and the rules for the main checkout
---

# igx-worktree


## Default

- **Claude Code:** each package on its own branch in its own worktree: the harness's if it gave one, else (`git worktree add -b <branch> <parent>/_wt/<repo-name>/<slug> origin/development`); the main checkout stays on `development`.
- **Cursor direct execution:** single checkout on `development` at the repository root is the default delivery surface (`/igx-cursor-direct-execution`, `/igx-enterprise-delivery`).
- In Cursor, **do not** create a worktree for routine implementation, PR publication, or W3 qualification unless the operator explicitly requests worktree mode (Software Factory `/igx-native-run-plan`, approved parallel implementer, or a named plan slug).
- Read-only research subagents may use the main checkout; they must not modify it.

Worktrees an agent creates live in ONE place **outside the repository**, never inside it, inside another worktree or at a drive root. Worktrees the harness creates (`isolation: worktree`, Claude app sessions) live in `.claude/worktrees/`: platform-managed; work in yours and create no second one.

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
- Do not touch, rebase, reset or delete worktrees you did not create.
- Keep `.claude/worktrees/` out of searches.

## Your own worktree and branches (Claude Code)

Restore, checkout, switch (also detached), `branch -d`/`-D` and `worktree remove [--force]` need no approval on your own resources. `scripts/hooks/igx_git_scope.py` decides what is yours:

- the session's own project worktree, your native `agent-<id>` worktree (for the orchestrator also its finished subagents'), or one created by your own `git worktree add` with a literal path; branches likewise.
- Anything else is **denied** for destructive forms: do not retry or work around it; leave it and continue. The main checkout asks.
- Forced removal or `branch -D` is refused while it would lose commits no other ref holds.
- Use literal paths and branch names (no variables or substitutions).
- `reset --hard`, `clean` and `worktree add --force` still ask: use `restore` or a new worktree instead.

## Cleanup (never a gate)

Remove a finished worktree when its package is integrated (or nothing is to be kept), needed `.tmp/` evidence is saved and no agent or active plan uses it. Prefer plain `git worktree remove <path>` after a clean `git status --porcelain`; `--force` only to discard your own changes you no longer need. Then `git worktree prune`. Any doubt or refusal: leave it and continue; cleanup never blocks delivery or the next task.

## Baseline comparison (only when the task needs one)

No ordinary package requires RED/GREEN or a second worktree.

- Never undo uncommitted work to test the old behaviour: no `git stash`, `checkout --`, `restore` or save-patch-and-reapply.
- Run the baseline in a separate worktree on the right SHA (`git worktree add --detach <wt-base>/<slug>-base <sha>`), tests in their own call (`uv run --directory <that-dir> pytest ...`, so the baseline code is imported). Claude Code may still ask for it outside the session's directories: a platform check, not worked around.
- Keep the real test exit code: redirect output to a log file; no pipe or `; echo` after pytest.
- Never chain a destructive step, tests and restoration in one command.

## Command form (Claude Code)

- Run `git`, tests and ruff plainly in the session's own directory, one action per call.
- Platform checks no allow rule overrides: `cd <other-dir> && git ...` prompts; an isolated agent is refused any `git -C` and any git on another checkout.
- A non-isolated session reaches another checkout with `git -C <absolute-dir> ...`.
- No `; echo $?` or other `$` expansions after a command (it prompts); the tool already reports the exit code.

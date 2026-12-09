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

## Lifecycle and cleanup (never a gate)

`scripts/hooks/igx_worktree_lifecycle.py` (`uv run python -m scripts.governance.igx_gov worktrees ...`, allowed without a prompt) manages creation limit, ownership, activity, integration and release; it reads the `igx-owners` claims, native `agent-<id>` names and the desktop session registry, never a second registry.

- **Automatic:** the `SubagentStop` and `SessionEnd` hooks (`igx_worktree_reclaim_hook.py`) and a verified `igx_gov merge` start a detached `reclaim` for the finished subagent, session or merged branch. Nothing to do by hand.
- **Campaign end / low disk:** `worktrees reclaim --scope all` (every determined, idle, integrated, clean worktree; also the other sessions' finished ones). `worktrees inventory [--json]` is the dry run: owner, PR state, local changes, removability, reclaimable space. `worktrees space|admit` shows free space; `git worktree add` is denied below `IGX_WT_MIN_FREE_GB` (12): run `reclaim`, then retry.
- **Removed only with every proof:** ownership determined; not main, `development`/`main`, locked or mid-rebase/merge; no other session active in it within 6 h (`IGX_WT_ACTIVE_HOURS`); clean tree (ignored files do not count); package integrated (HEAD in `origin/development`, or a MERGED PR to `development` contains HEAD: squash-safe) with no open PR stacked on the branch; `.tmp/proof`, `.tmp/session`, `.tmp/evidence` archived to `<wt-base>/_evidence`. Plain `git worktree remove`, then the integrated branch, claims and `_scratch/<slug>`.
- **Any doubt:** the worktree is kept and reported (`[KEPT] path: reasons`), the run continues. Undetermined ownership is never removed; only the Operator may pass `--include-unowned` (idle 48 h, under `<parent>/_wt/<repo>` only). Runs are idempotent, locked against parallel runs, resumable after an interruption (ledger `<git common dir>/igx-worktree-ledger.jsonl`).
- Before ending a task with an own worktree that is not yet integrated, nothing to clean: the next hook run picks it up after integration.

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

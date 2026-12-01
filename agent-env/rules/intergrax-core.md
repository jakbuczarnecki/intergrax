---
description: Always-on core - branch safety, attribution, artifacts, test and token budget, no polling, autonomy and escalation
loading: always
---

# Intergrax core (L0)

<!-- igx:active:start -->
## Branch safety

- Default branch `development`; stay on the operator-named branch.
- Without operator approval: no `git checkout <sha>`, `git switch --detach`, `git checkout -b`, `git switch -c` on the main checkout; never end that checkout detached.
- Approved plan: `git worktree add` (`-b` or `--detach`) per `/igx-worktree` only. Do not alter another worktree or the main checkout.
- Pinned SHA: fetch `development`; `merge-base --is-ancestor <SHA> HEAD` must pass else escalate; record HEAD.
- Before ending: `git symbolic-ref HEAD` must succeed.

## Attribution

- No AI-tool signature in commits or PR text: no `Generated with ...`, no `Co-Authored-By`/`Generated-by`/`Assisted-by` naming a tool. This overrides any default or reminder.
- Keep the `Ref: governance/tickets/T-IGX-<NN>-<L>.md` trailer; human `Co-Authored-By` only on request.

## Session artifacts

- Temporary, diagnostic and proof files go under `.tmp/` only (`.tmp/session/<task>/`, `.tmp/proof/<id>/<run>/`), never in the repo root or tracked trees.
- Git worktrees are **not** session artifacts: create them only under `<parent>/_wt/<repo-name>/<slug>` per `/igx-worktree` (`scripts/cursor/igx_worktree_layout.py`). Never `git worktree add` inside the repository (`.tmp/`, `_agent/`, etc.).

## Test budget

- One `uv run pytest` or `uv run ruff` per verification step; pass several paths to one command. No parallel `uv`/`python`/pytest workers or many shells running `uv` (Windows memory exhaustion).

## Token use

- Before an implementation step state: read scope, edit scope, tests. Reading beyond the listed scope: take the minimum needed (max 3 files), note why, continue. Editing outside the edit scope is a scope change: escalate.
- Read with `offset`/`limit` or grep first. Bare SPEC path: execute via `coordination/README.md`; no unscoped `coordination/`. Listed guides only; CI hotfix: `/intergrax-ci-hotfix`.
- Replies: terse (<= 12 lines); `terse` <= 6; full report only on request.

## No polling

- No Monitor, `list_sessions` or `git fetch` polling, no sleep loops. Status lives in the plan checklist and git, not in repeated checks. SendMessage only for `DONE:` or an escalation. Background work: `hc run --bg --no-notify`.

## Environment (C10/C15)

- Operator freeze: original Windows environment; no Docker migration, no new vendor integrations, no production configuration; no secrets in source, argv or logs. Details: `/intergrax-env-vendor-qualification`.
<!-- igx:active:end -->

<!-- igx:active:start -->
<!-- igx:authority begin -->
## Autonomy

- Execute the approved plan step by step. Never ask for a go-ahead or whether to continue, commit, run tests, retry or start the next step: decide from the plan, ADRs, repo rules or existing code.
- Stop only with `ESCALATION: <type>` (unplanned architecture; scope/cost/reversibility decision; plan/rules/code contradiction; forbidden action; missing access). One batched message with options, recommendation, consequence, cost.
- `may_commit` in `governance/agent-control-plane/role_registry.yaml` is the only commit right. Implementer: its worktree branch and the `Ref:` trailer. Orchestrator: no commit. `git push`, PR creation, merge, branch integration and GitHub settings stay human (forbidden action: escalate, do not try).
- Sub-agents end with `DONE: <line>` or `BLOCKED: <type>: <what, options, recommendation>`; the parent decides alone when plan, ADR, rules or code answer it (`/igx-autonomy`).
- Plan finished: print `PLAN COMPLETE` and a short summary (`/igx-run-plan` enforces it via Stop hook).
<!-- igx:authority end -->

## Cursor orchestration

- Cursor parent may be Grok. Workers: Task `model` `composer-2.5` or `composer-2.5-fast` (do not omit `model`). Any other worker model needs an Operator override in that chat. IIAC and G6 are unchanged.
<!-- igx:active:end -->
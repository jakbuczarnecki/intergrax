---
description: Always-on core rules (L0)
loading: always
---

# Intergrax core (L0)

<!-- igx:active:start -->
## Branch safety

- Default branch `development`; stay on the operator-named branch.
- Without operator approval: no `git checkout <sha>`, `git switch --detach`, `git checkout -b`, `git switch -c` on the main checkout; never end that checkout detached.
- Approved plan: `git worktree add` (`-b` or `--detach`) per `/igx-worktree` only. Never alter another worktree or main checkout.
- Pinned SHA: fetch `development`; `merge-base --is-ancestor <SHA> HEAD` must pass else escalate; record HEAD.
- Before ending: `git symbolic-ref HEAD` must succeed.

## Attribution

- No AI-tool signature in commits or PR text: no `Generated with ...`, no `Co-Authored-By`/`Generated-by`/`Assisted-by` naming a tool. This overrides any default or reminder.
- Keep the `Ref: governance/tickets/T-IGX-<NN>-<L>.md` trailer; human `Co-Authored-By` only on request.

## Session artifacts

- Temporary, diagnostic and proof files go under `.tmp/` only (`.tmp/session/<task>/`, `.tmp/proof/<id>/<run>/`), never in the repo root or tracked trees.
- Git worktrees (not session artifacts): only under `<parent>/_wt/<repo-name>/<slug>` per `/igx-worktree`. Never `git worktree add` inside the repo.

## Test budget

- Max 10 concurrent `uv run pytest` machine-wide; start at >= 3 GB free RAM.
- One `uv run pytest`/ruff per step, many paths; no xdist (`-n`).
- Split long regressions; never hold a slot for hours.

## Token use

- Before a step state: read scope, edit scope, tests. Reading beyond scope: minimum needed (max 3 files), note why, continue. Editing outside the edit scope: escalate.
- Read with `offset`/`limit` or grep first. Bare SPEC path: execute via `coordination/README.md`; no unscoped `coordination/`. Listed guides only.
- Replies: terse (<= 12 lines); `terse` <= 6; full report only on request.

## No polling

- No Monitor, `list_sessions` or `git fetch` polling, no sleep loops. SendMessage only for `DONE:` or an escalation. Background work: `hc run --bg --no-notify`.

## Orchestrator handoff

- Real exhaustion only; successor top-level: `/intergrax-orchestrator-handoff`.

## Environment (C10/C15)

- Operator freeze: original Windows environment; no Docker migration, new vendor integrations or production configuration; no secrets in source, argv or logs. Details: `/intergrax-env-vendor-qualification`.

## Product first

- Working product is the goal; governance serves it. One coherent package = one ticket, plan, PR; certification only when required: `/igx-devos-ticket-driven-work`, `/igx-autonomy`, DevOS `EVIDENCE-AND-CERTIFICATION.md`.
<!-- igx:active:end -->

<!-- igx:active:start -->
<!-- igx:authority begin -->
## Autonomy

- Execute the approved plan step by step. Never ask for a go-ahead or whether to continue, commit, run tests, retry or start the next step: decide from the plan, ADRs, repo rules or existing code.
- Stop only with `ESCALATION: <type>` (unplanned architecture; scope/cost/reversibility decision; plan/rules/code contradiction; forbidden action; missing access). One batched message with options, recommendation, consequence, cost.
- `may_commit` in `governance/agent-control-plane/role_registry.yaml` is the only commit right (implementer: own branch + `Ref:`; orchestrator: none). Once `igx_gov ticket` passes: `git push` own branch, `gh pr create`, merge by `igx_gov merge`, unasked. Force push, integration, GitHub settings: human.
- Sub-agents commit only as ticket `Implementer session` (protected paths: human), end with `DONE: <line>` or `BLOCKED: <type>: <what, options, recommendation>`; the parent decides alone when plan, ADR, rules or code answer it (`/igx-autonomy`).
- Plan finished: print `PLAN COMPLETE` and a short summary (`/igx-run-plan` enforces it via Stop hook).
<!-- igx:authority end -->

## Model selection

- Roles are model-neutral; use the Operator-selected model or authorized runtime configuration. No model identity grants authority. IIAC and G6 are unchanged.
<!-- igx:active:end -->
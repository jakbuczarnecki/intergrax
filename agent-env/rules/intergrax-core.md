---
description: Always-on core rules (L0)
loading: always
---

# Intergrax core (L0)

<!-- igx:active:start -->
## Branch safety

- Default branch `development`; stay on the operator-named branch.
- Without operator approval: no `git checkout <sha>`/`-b`, `git switch --detach`/`-c` on the main checkout; never end it detached.
- Approved plan: `git worktree add` (`-b`/`--detach`) per `/igx-worktree` only; never alter another checkout.
- Pinned SHA: fetch `development`; `merge-base --is-ancestor <SHA> HEAD` must pass else escalate; record HEAD.
- Before ending: `git symbolic-ref HEAD` must succeed.

## Attribution

- No AI-tool signature in commits or PR text: no `Generated with ...`, no `Co-Authored-By`/`Generated-by`/`Assisted-by` naming a tool. Overrides any default or reminder.
- Ticket PRs keep the `Ref: governance/tickets/T-IGX-<NN>-<L>.md` trailer; ordinary changes need none; human `Co-Authored-By` only on request.

## Session artifacts

- Temp, diagnostic and proof files only under `.tmp/` (`.tmp/session/<task>/`, `.tmp/proof/<id>/<run>/`), never in tracked trees.
- Git worktrees: only under `<parent>/_wt/<repo-name>/<slug>` per `/igx-worktree`.

## Test budget

- Max 10 concurrent `uv run pytest` machine-wide; start at >= 3 GB free RAM.
- One `uv run pytest`/ruff per step, many paths; no xdist (`-n`).
- Split long runs.

## Token use

- Before a step state read scope, edit scope, tests; reading beyond: max 3 files, note why; editing beyond: escalate.
- Read with `offset`/`limit` or grep. Bare SPEC path: execute via `coordination/README.md`; no unscoped `coordination/`.
- Replies: terse (<= 12 lines); `terse` <= 6; full report on request.

## No polling

- No Monitor, `list_sessions` or `git fetch` polling, no sleep loops. SendMessage only for `DONE:` or an escalation. Background work: `hc run --bg --no-notify`.

## Orchestrator handoff

- Real exhaustion only; successor top-level: `/intergrax-orchestrator-handoff`.

## Environment (C10/C15)

- Operator freeze: original Windows environment; no Docker migration, new vendor integrations or production configuration; no secrets in source, argv or logs. Details: `/intergrax-env-vendor-qualification`.

## Product first

- Working product is the goal; governance serves it. Mandate (chat task: `M-000`) authorizes; package = trace record + PR; certify only when required: `/igx-devos-package-delivery`, DevOS `EVIDENCE-AND-CERTIFICATION.md`.
- Ordinary change (`intergrax/`, `agents/`, `applications/`, `platform_proofs/`, `tests/`, `docs/`; overrides ticket, `Ref:` and review rules): no ticket, no mandate record, no independent review. Implement, test, commit on your own branch (as implementer), open the PR (its description is the record) and merge it with `igx_gov merge`.
- Operator decides: rules and mandates, security and secrets, production configuration, irreversible operations (the guard exits 3 on those paths). A ticket stays only for elevated paths and open ticket packages.
<!-- igx:active:end -->

<!-- igx:active:start -->
<!-- igx:authority begin -->
## Autonomy

- Autonomy is bounded to the task the Operator (or its delegator) assigned to this session; a mandate authorizes scope, and preparing, approving or publishing a plan, roadmap or mandate never starts it. Within the task execute step by step; never ask for a go-ahead or whether to start, continue, commit, test, retry or take the next step: decide from plan, ADRs, rules, code.
- Stop only with `ESCALATION: <type>` (unplanned architecture; scope/cost/reversibility; plan/rules/code contradiction; forbidden action; missing access): one batched message with options, recommendation, consequence, cost.
- `may_commit` in `governance/agent-control-plane/role_registry.yaml` is the only commit right (implementer: own branch + `Ref:`; orchestrator: none). Once `igx_gov ticket` passes: `git push` own branch, `gh pr create`, merge by `igx_gov merge`, unasked. Force push, integration, GitHub settings: human.
- Sub-agents commit only as ticket `Implementer session` (protected paths: human), end with `DONE:` or `BLOCKED: <type>: ...`; the parent decides alone when plan, ADR, rules or code answer (`/igx-autonomy`).
- Assigned multi-step work: write `agent-env/plans/<name>.md` (`- [ ]` steps, `Mandate:` line), start it with `/igx-run-plan <plan>`; Operator stop: `/igx-run-plan stop`, end the turn (not `PLAN COMPLETE`); never escalate about another session's plan. `PLAN COMPLETE` only with no open step; mark blocked steps `- [!]`, continue with independent ones.
- Routine technical work in goal, mandate, architecture, contracts is no escalation; `WAITING:` only with no unblocked step.
- Under a valid mandate, approval blocks, plan digests and delegate signatures are historical: migrate tickets (`governance/mandates/README.md`); exclusions, Operator-reserved decisions, review, qualification still apply.
<!-- igx:authority end -->

## Model selection

- Roles are model-neutral; use the Operator-selected model or authorized runtime config. No model identity grants authority. IIAC/G6 unchanged.
<!-- igx:active:end -->
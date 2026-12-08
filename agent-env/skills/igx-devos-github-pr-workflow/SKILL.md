---
name: igx-devos-github-pr-workflow
description: Create GitHub PR for delivery closure using gh CLI; merge only through the igx_gov merge guard.
---

# GitHub PR workflow (delivery closure)

When the package is ready and publication is pre-authorized (otherwise escalate: forbidden action, `/intergrax-core`):

Ordinary change (default, core Delivery): `igx_gov ticket` passes, `gh pr create` with summary and test plan (no ticket, no `Ref:`), then `igx_gov merge` below as the author. The guard needs only C2, C3 (ticket checks skipped), C6 and C8; operator-tier paths exit 3 for the Operator.

Ticket packages only (a `Ref:` line):

1. Confirm ticket **quality_gate** and checkpoint logged.
2. Use `gh pr create` with summary, test plan, and ticket `Ref:` paths.
3. Merge never as an implementer (current or previous) of the ticket; such a session delegates with `igx_gov publish-run --pr <n> --sha <head>`.

Merge only through `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <pushed sha> --session <own id>`, never with `gh pr merge` directly. `<own id>` is the desktop id `local_<uuid>` of the top-level session (the record under `<profile>/desktop/claude-code-sessions/*/*/local_*.json` whose `cliSessionId` is the CLI transcript id), not the CLI transcript id; the bash guard denies any other id (the publication session of `publish-run` alone uses its own `cli_<uuid>`). A delegated subagent owns no record: it pushes, opens the PR and reports `DONE: PR #<n> @ <sha>`, and its parent session runs `igx_gov merge`. A ticket PR merges only when all hold:
   - C1 the `Ref:` record is covered by a `Mandate:` valid on `origin/development` (T-IGX-177-A); legacy approval is honored only for tickets authorized before the mandate model and already on `origin/development`; a new ticket without a mandate is Operator-merged; a ticket already on `origin/development` may migrate (add `Mandate:`, drop its `Approved:`/`Delegation:` block) when the mandate is valid there and covers its `## Write set`; a base `Mandate:` line never changes; the mandate's requirement paths, their full-sha `version`s and `budget.policy` must exist at `origin/development`; an implementer handover keeps the history in `Previous implementer sessions:` (T-IGX-178-A);
   - C2 the PR head equals the pushed SHA (pinned with `--match-head-commit`);
   - C3 every required check is green on that SHA, none pending;
   - C4 `## Review` in the ticket records `Review: PASS @ <sha>` from a separate reviewer session (recorded with `igx_gov review-record --pr <n> --ticket <path> --sha <head> --session <own id>`); later commits touch only `## Review` / `## Lifecycle state`;
   - C5 reviewer and merging session differ from every current or previous implementer session (base and head ticket); for a mandate ticket the reviewer may merge after its own PASS, otherwise it is not the reviewer either;
   - C6 not a draft (`igx_gov pr-ready` marks it ready), mergeable, clean, base `development`, may be behind `origin/development` (conflicts block);
   - C7 squash with the `Ref:` trailer; `--merge` (commits kept) for a legacy ticket whose delegation record names it, or a mandate ticket with the line `History: preserve` (T-IGX-178-A);
   - C8 no path from `governance/merge_policy/protected_paths.yaml`, every path in the write set (mandate tickets: the ticket `## Write set`, inside the mandate); otherwise the Operator merges.
   File Exchange PRs with one `coordination/**/SPEC.md` or `REPORT.md` need C2, C3 (File Exchange check), C6, C7 and the role match (SPEC: `Architect session:` line; REPORT: merged by its `executor_session`, not its verifier).

No GitHub Issues integration — tickets live in `governance/tickets/`.

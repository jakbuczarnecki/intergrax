---
name: igx-devos-github-pr-workflow
description: Create GitHub PR for delivery closure using gh CLI; merge only through the igx_gov merge guard.
---

# GitHub PR workflow (delivery closure)

When the ticket is ready and publication is pre-authorized (otherwise escalate: forbidden action, `/intergrax-core`):

1. Confirm ticket **quality_gate** and checkpoint logged.
2. Use `gh pr create` with summary, test plan, and ticket `Ref:` paths.
3. Attach `governance/templates/PR-BATCH-CHECKLIST.md` items in PR body.
4. Merge only through `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <pushed sha> --session <own id>` (T-IGX-145-A), never as the implementer and never with `gh pr merge` directly. It squash-merges only when all hold:
   - C1 the `Ref:` ticket is approved (plan digest, `Approved:` block, delegate session);
   - C2 the PR head equals the pushed SHA (pinned with `--match-head-commit`);
   - C3 every required check is green on that SHA, none pending;
   - C4 `## Review` in the ticket records `Review: PASS @ <sha>` from another session;
   - C5 the merging session is neither implementer nor reviewer;
   - C6 not a draft (`igx_gov pr-ready` marks it ready), mergeable, clean, base `development`, may be behind `origin/development` (conflicts block);
   - C7 squash with the `Ref:` trailer;
   - C8 no path from `governance/merge_policy/protected_paths.yaml`; otherwise the Operator merges.
   File Exchange PRs with one `coordination/**/SPEC.md` or `REPORT.md` need C2, C3 (File Exchange check), C6, C7 and the role match (SPEC: `Architect session:` line; REPORT: merged by its `executor_session`, not its verifier).

No GitHub Issues integration — tickets live in `governance/tickets/`.

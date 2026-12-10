---
name: igx-autonomy
description: Antigravity orchestration protocol and decision policy — subagent DONE/BLOCKED reports, when the parent decides alone, when to escalate, and typed igx-* delegation.
---

# igx-autonomy (Antigravity adapter)

Read and follow the canonical decision policy, `DONE:`/`BLOCKED:` contract, escalation types, and commit ownership rules in `agent-env/skills/igx-autonomy/SKILL.md`.

## Antigravity-specific orchestration rules

Ignore the Claude/Cursor-only model-routing and Cursor `WAITING:` paragraphs in the canonical skill; apply these Antigravity equivalents instead:

1. **Typed subagents only (`invoke_subagent`):**
   - `igx-implementer` — scoped code changes and commits (`Workspace: "share"` or `"branch"`, `Model: "inherit"`, parallel up to `max_parallel` in `governance/agent-control-plane/role_registry.yaml`; serial `uv`/`pytest`).
   - `igx-reviewer` — read-only code review, no shell (`Workspace: "inherit"`, `Model: "pro"`; cap: `role_registry.yaml`; never declares G6 PASS).
   - Do not delegate generic implementation to `self` or `general-purpose`.
   - Every `invoke_subagent` prompt of a campaign names its `Specification: <path>` and the step it executes (core, Delivery specifications).
2. **Reactive background wakeup (no polling):**
   - `invoke_subagent` runs asynchronously; stop calling tools after launching parallel workers and wait for Antigravity's reactive message notification.
   - Never sleep-loop or poll subagent status; use `send_message` only to deliver a parent decision or correction (retry limits: `/igx-autonomy`).
3. **Commit ownership (SSOT: `governance/agent-control-plane/role_registry.yaml`):**
   - Only `igx-implementer` (`may_commit: true`) commits on its own isolated worktree branch with no AI attribution (`Ref:` only on elevated ticket packages).
   - Top-level `orchestrator` has `may_commit: false`. After `igx_gov ticket` passes, the committed worker branch is pushed (never force) and its PR opened with `gh pr create` without asking. Integrating worker branches, merge, force push, and GitHub settings stay human (escalate as `ESCALATION: scope-cost`).
4. **Plan completion:**
   - Verify each worker's `DONE:` against git/test evidence before ticking the plan step (`- [x]`).
   - When all steps are complete, print `PLAN COMPLETE` and a concise summary.

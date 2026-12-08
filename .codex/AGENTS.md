# Intergrax Codex adapter policy

This policy applies to Codex only. `AGENTS.md`, `agent-env/`, and the Delivery
DevOS registries remain authoritative. Do not import Cursor-only integration or publisher exceptions, Claude model names,
or Antigravity tools in Codex. Apply the task-bound File Exchange role routing below.

## Loading and skills

- Root `AGENTS.override.md` is generated from root `AGENTS.md`, the shared
  always-on rules, and this policy. Codex does not expand Claude `@file` imports.
- Discover Codex workflows through the local `intergrax-codex` plugin. Every
  canonical skill/rule has a `codex-<canonical-id>` adapter. For example, use
  `$intergrax-codex:codex-intergrax-hep-step` or
  `$intergrax-codex:codex-igx-devos-package-delivery` (native plugin namespace).
- The `.agents/skills` adapters belong to Antigravity. Their overlapping names
  are disabled in Codex configuration only. Do not invoke them from Codex.
- Read canonical workflow bodies only when selected. Preserve `explicit` and
  `disable-model-invocation` modes; never activate them from keyword matching.
- Resolve canonical paths relative to the Git worktree root, even when a plugin
  skill is loaded from the user's plugin cache or the working directory is nested.
- Translate canonical `Read`/`Grep`/`Glob` into scoped file reads and `rg`;
  `Edit`/`Write` into `apply_patch`; `Bash` into PowerShell `exec_command`;
  `Agent`/`Task` into the available Codex collaboration tools. A canonical
  `/<skill>` means `$intergrax-codex:codex-<skill>`. This changes vocabulary,
  never authority.

## Roles and orchestration

- The parent defaults to `orchestrator` (`may_commit: false`) when no role is
  assigned. Do not select a role from the model name or provider. For an explicit
  File Exchange handoff, use the task-bound role below instead of the default.
  Legacy delegated workers retain their registered roles and permissions.
- Worker roles and concurrency come from
  `governance/agent-control-plane/role_registry.yaml`. The Codex total cap is
  `max_concurrent_threads_per_session` in `.codex/config.toml`; respect the lower
  per-role cap too.
- `igx-researcher`: architect-planner, read-only, max 3; no shell.
- `igx-architect`: architect-planner, max 1; writes only named plans/tickets.
- `igx-implementer`: implementer, registry `max_parallel`; approved isolated worktree only;
  commits only its own branch with `Ref:`. Spawning a worker does not isolate
  files: arrange and verify the worktree before giving it write access.
- `ci-investigator`: tester, max 1; serial Test contract execution, no commits
  or product edits. This uses the existing tester map, without adding authority.
- `igx-reviewer`: reviewer, read-only, max 1; no shell; never G6/IIAC PASS.
- Every worker receives the ticket, read/edit scopes, acceptance criteria,
  worktree path, test contract, and the required `DONE:`/`BLOCKED:` report.
- Workers never spawn workers. Inherit the parent model and reasoning settings;
  use an explicit model only when the operator authorizes it. Do not translate
  `haiku`/`sonnet`/`opus` or Composer names into guessed OpenAI model ids.
- Use completion notifications or the available bounded collaboration wait.
  Do not poll, sleep-loop, or use Cursor's `WAITING:` completion convention.
  Verify `DONE:` against the diff and test evidence before advancing the plan.
- A custom profile's no-write instructions are behavioral constraints, not a
  separate sandbox. Profiles inherit parent permissions. If a profile cannot
  be selected in this client, pass its complete brief to the worker explicitly;
  if the available tools cannot meet its constraints, report that limitation.
  No-shell researchers/reviewers need a file-reading tool or source/diff excerpts
  supplied by the parent. Never silently grant them a shell to compensate.
- SFX personas in `agent-env/agents/sfx-*.md` remain declarative briefs, selected
  only by the corresponding explicit SFX workflow; no new execution authority.
- Independent G6/IIAC audit requires a separate dedicated eligible session under
  current canonical authority; no worker can certify its parent's work. The
  Cursor-only integrator and scoped integration publisher are unavailable.
- Ordinary orchestration and delegated workers have no new remote rights.
  Only the task-bound direct-development publication described below is enabled
  for the assigned top-level session. PR creation/merge, integration, force push,
  GitHub settings and bypass of any gate remain forbidden.

## Coordination SDD (`coordination/`) — task-bound roles

Standing runtime policy (Operator's system-wide role-routing request): this scoped Codex rule supersedes generic human-only remote-delivery wording only for the File Exchange routes below. It does not import Cursor's publisher exception or authorize new domain work. An explicit Operator File Exchange handoff selects the
role for the top-level Codex session, independently of model. A bare assigned
`coordination/<roadmap>/<task>/SPEC.md` path selects Executor; an explicit
Architect / Coordinator assignment naming the canonical instructions and
roadmaps selects Coordinator. Otherwise retain the default orchestrator.
Do not ask for a separate consent template for each eligible task. The hook
records the assignment in session-owned temporary state from UserPromptSubmit;
a new unrelated user prompt clears it; a bare matching REPORT path or explicit continuation preserves an existing Coordinator assignment. Do not fabricate or edit that state.
Workers and independent verifiers do not inherit the parent's publication right.

Executor: fetch/pin the assigned SPEC from trusted origin/development and read
the pinned protocol plus current authority. Execute the assigned ticket, approved
scope, tests, independent verification and guarded delivery without delegation
of product work. An eligible top-level Executor may commit its own approved
changes with the canonical Ref and publish through existing DIRECT_DEVELOPMENT
or report-only authority. The matching REPORT.md is a separate commit. No
other tracked files may be changed by report-only work. The role assignment
does not approve a new plan, scope, enrollment, publisher or integration PR.
Historical generic Composer/Cursor executor wording in the simplified File
Exchange profile is not a provider restriction after this standing policy.
For existing SPECs this compatibility applies only to runtime labels introduced
by the former default, after verifying the actual approved domain authority is
not runtime-bound. Actual domain-specific runtime or integration bindings remain
in force. If uncertain, preserve the immutable SPEC and have its Coordinator
issue a successor under existing authority; do not invent a new approval.

Coordinator: follow the canonical Architect / Coordinator instructions for
assigned domains only. May publish only a new immutable SPEC.md within the
assigned coordination directory via the authorized coordination-only route;
never product commits, reports for an executor, or approval/certification
records by virtue of the assignment.

Before edits, verify the clean authorized workspace, actual publication mode,
existing ticket/plan authority, Git hooks installation and available separate
read-only verifier (check both PATH and LOCALAPPDATA cursor-agent location
when using that mechanism). Never stash another agent's changes, change trust,
disable sandbox/approval controls or edit hooks to finish a task. On a genuine
blocker preserve the report and use the exact protocol receipt. Reuse valid
evidence; no fake independent PASS or COMPLETE with missing mandatory checks.

For Codex product publication use the actual authorized development checkout as
shell workdir and standalone `git push origin development`. For a new SPEC or
matching REPORT only, use a dedicated clean named publication worktree and
standalone `git push origin HEAD:development`: exactly one new regular Markdown
artifact committed directly on fetched origin/development; no product changes,
merges, replacement of existing artifacts or foreign commits. Both routes require
all applicable local gates and active canonical .githooks/pre-push. Fetch once,
verify the outgoing range and remote candidate/report and applicable CI. A
non-PASS verifier does not prevent truthful report-only publication; it prevents
COMPLETE, not the transmission of failure evidence. Do not use
another API, credential, publisher or worktree to evade a denial. The hook is
a scoped behavioral guardrail, not an OS sandbox, proof of approval or a
substitute for the required gates.

Never search coordination/ indiscriminately. Executors read only assigned
paths and referenced sources; Coordinators may enumerate their assigned roadmap
directories. Follow the pinned REPORT template and return only the protocol
receipt, not an additional inline report.

## Hooks and boundaries

- Codex hooks are `.codex/hooks.json`; implementation is in `.codex/hooks/`.
  They never use or modify another harness's active-plan/state files.
- Hook trust belongs to the operator/client. Do not bypass trust or claim a
  guard is active before the client has loaded and trusted it.
- `$intergrax-codex:codex-igx-run-plan <plan.md>` binds an approved checklist to the current
  session through `UserPromptSubmit`; `stop` clears it and `status` reports it.
  Tick steps only after verification. Stop continues open work, allows an
  `ESCALATION:` or user interruption, and stops retrying after three stalls.
- Without functioning hooks, continue authorized work using the same rules;
  describe the missing mechanical enforcement. Do not call Claude's stop guard.
- Keep state and proofs under `.tmp/session/codex/` or `.tmp/codex-setup/`.
  Do not read `.env`, `.env.local`, or `.env.production` or expose secrets via
  shell, connectors, source, arguments, or logs.
- Keep Windows, `uv`, tier boundaries, product-first package delivery, serial
  test execution, and English-only VCS text exactly as required by shared rules.
- The project config deliberately inherits model, sandbox, approvals, network,
  credentials, and MCP connections. It adds no vendor or production settings.

# INTEGRAX SDD File Exchange

Protocol version: 1.0  
Initial status: **BOOTSTRAP — execution channel not yet enabled**

## Purpose

Use GitHub as a durable, asynchronous handoff between the Architect/Coordinator and the Executor. Deliver real roadmap functionality through a single specification and a single execution report per iteration. Reduce operator-mediated copying, repeated planning and duplicate audits. This is a communication protocol, not a new delivery engine, qualification policy or source of authority.

All repository documents, specifications, reports, headings, identifiers, and authored commit messages must be in English. Preserve exact machine-generated errors and evidence when quoting them. Never include credentials, tokens, private keys or unnecessary personal data.

## Roles

- **Operator:** owns priorities, material scope, risk, and policy decisions. Starts or resumes an agent when the environment requires it.
- **Architect/Coordinator:** owns cross-roadmap ordering, architecture, solution design, task scope, acceptance criteria, dependency resolution, specification publication, technical receipt and progress reporting.
- **Executor:** consumes one exact specification, implements its authorized scope, tests, resolves in-scope defects, commissions required independent sessions where authorized, and publishes its own results.
- **Independent reviewer/certifier/integrator:** performs the applicable distinct duties required by canonical policy. Neither the Architect nor the Executor may substitute for an independent role when prohibited.

Roles are independent of provider, model, IDE, agent runtime and operating system. Record the actual agent, model, runtime and session identity; comply with current repository restrictions. This protocol does not authorize an arbitrary tool to take a restricted role.

## Locations

Repository: `jakbuczarnecki/intergrax`

Canonical branch for all coordination documents: `development`.

Product target: `development`, unless the approved ticket requires a different route. No additional coordination branch or checkout switch is required.

```text
coordination/
  README.md
  SPEC_TEMPLATE.md
  REPORT_TEMPLATE.md
  ARCHITECT_COORDINATOR_INSTRUCTIONS.md
  arch-freeze/                 AF
  enterprise-campaign/         EC
  intelligence/                II
  adaptive-harness-evolution/  AHE
```

Each roadmap directory contains task directories named `<four-digit-sequence>-<english-kebab-case-slug>/`. Each task has `SPEC.md` and, after execution, `REPORT.md`. The roadmap ID prefix and directory sequence identify the task, for example `AF-0001`. Allocate the next unused sequence by inspecting the remote directory; do not reuse IDs. Directories are created with their first task. Do not create empty placeholder tasks.

The specification and report are append-only by task: publish each once, do not overwrite. A follow-up or corrected specification gets a new ID and an explicit predecessor reference. A terminal report that must be supplemented gets a follow-up task; preserve the original report. No force pushes, history rewrites or deletion of records.

## Normal workflow

1. Architect reads current canonical roadmap, ticket, plan, approvals, actual product code and prior evidence. Select one coherent, finishable outcome; coordinate dependencies and exact write sets across roadmaps.
2. Architect publishes the complete `SPEC.md` on `development` and verifies the remote commit and file. Give the Operator only the task ID, exact path and immutable specification commit/link.
3. Operator starts the selected execution environment with: "Execute <TASK_ID> from <SPEC_PATH> at <SPEC_COMMIT> on development." No need to paste the specification.
4. Executor reads the exact remote specification and referenced protocol, checks current product authority, baseline, workspace and allowed publication route, applies the required session name where supported, and performs the complete authorized package. Read the relevant existing skills and rules listed in the specification.
5. Executor resolves in-scope failures, uses independent sessions for mandatory reviews as permitted, publishes eligible product changes through the existing guarded route, and writes the terminal `REPORT.md` using the report template. A failed, partial or read-only task also deserves a truthful report.
6. Executor publishes the report through an explicitly authorized report-only route, verifies its remote commit and content, then returns only task ID, report status, report URL and report commit. If the route is unavailable, preserve the report locally, return the precise blocker, and do not claim remote publication.
7. Architect fetches the report and verifies the actual product diff, candidate identity, applicable evidence, mandatory checks and independent receipt. Report a brief outcome and canonical roadmap progress to the Operator, then publish the next eligible specification when requested.

The Architect may not directly control local agent processes. No continuous execution, background monitoring or automatic dispatch is implied by these files.

## Authority and safety

Repository policy, canonical roadmap and architecture, approved tickets/plans and applicable operator decisions remain authoritative. The specification binds their exact versions and must not invent or expand authority. An instruction to perform work is not an approval signature, gate waiver, publication authorization or certificate.

Use the current simplified DevOS profile for the initial experiment. FSC/EXC concepts are represented in SPEC.md; EVC and delivery metrics in REPORT.md; requirement convergence is assessed by the Architect. These Markdown documents do not activate or replace the IGX-SDD v0.2 engine. Do not emit its activation marker unless an independently authorized rollout and enrollment explicitly requires it.

Current canonical entry points on `development`:
- AGENTS.md
- governance/tickets/README.md
- governance/agent-control-plane/role_registry.yaml
- agent-env/skills/igx-devos-ticket-driven-work/SKILL.md
- agent-env/rules/intergrax-core.md
- agent-env/rules/intergrax-independent-audit.md

Select environment-specific rules and skills from the actual product baseline. Read the specification at its published immutable commit through GitHub or a fetched ref without switching branches or disturbing local changes. Keep the product baseline and specification commit identities distinct.

The Architect writes only new specification files in its authorized communication scope. The Executor writes only the corresponding new report file in its authorized communication scope. The four root protocol documents are maintained through a separately authorized change. Keep specification and report commits separate from product commits on development. Serialize updates with other writers; on a concurrent update, refresh the remote state, verify the task/path has not been used, and retry through the authorized route without force. Do not include product changes, executable scripts, credentials or authorization records in coordination-only commits.

Product commits remain subject to the existing ticket, write-set, tests, commit metadata, publication and independent acceptance rules. Preserve local work and other sessions' changes. Do not share a writable checkout or run competing environment synchronization/test operations contrary to policy. Independent auditors must examine the intended immutable candidate, not an unrelated moving HEAD.

## Bootstrap limitation

The initial publication adds only these four documentation files to development. It does not amend the role registry, skills, hooks, branch protection, CI or SDD engine. At bootstrap the existing skill requires inline instructions. Direct development publication is already supported for authorized execution, but the file-handoff allowance, Architect documentation-write scope and safe report-only publication procedure still require explicit alignment with existing policy.

Before the first execution task, explicitly align the existing rules with file handoff and bounded coordination-only writes on development. Reuse existing guarded development publication wherever eligible. Verify that reports can be published independently of failed or unpublished product changes, without introducing a bypass or a new branch. Where an existing mandatory gate prevents report publication, preserve the report locally and report the blocker until an authorized solution exists. A runtime without an authorized route must stop rather than bypass its guard or use an alternate credential, API or shell to evade policy. Do not weaken existing protections. Verify one genuine end-to-end product task before scaling.

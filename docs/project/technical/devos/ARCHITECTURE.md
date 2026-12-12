# Delivery DevOS architecture

The Delivery DevOS is the system that builds Intergrax with AI coding agents. It has two layers that this documentation
keeps apart: **Layer A, the agent operating layer** (how agents work and why), and **Layer B, the delivery layer** (what
is delivered and why it matters). A third class, **authorization** (the Operator's order under one global policy), sits between them and says who
may do what. Layer A enforces; layer B supplies substance; the Operator's order supplies permission.

## Contents

1. [Purpose and scope](#1-purpose-and-scope)
2. [The two layers](#2-the-two-layers)
3. [Actors](#3-actors)
4. [System context](#4-system-context)
5. [End-to-end flow](#5-end-to-end-flow)
6. [Who decides what](#6-who-decides-what)
7. [Design rationale](#7-design-rationale)
8. [Document map](#8-document-map)

## 1. Purpose and scope

This is the delivery system for the Intergrax repository: the rules, skills, scripts, hooks, tests, CI workflows and
GitHub settings that govern how agents change the repository, plus the artifacts (roadmaps, plans,
SPECs) that say what is to be delivered.

It is **not** the product runtime orchestration in `intergrax/runtime/`. That is a feature of the product and is described
in [`ORCHESTRATION.md`](../../architecture/ORCHESTRATION.md). Product runtime governance lives in
`intergrax/runtime/governance/`; delivery governance lives in the repository-root `governance/` directory
(`governance/POLICY-HIERARCHY.md`).

Everything below is described as built. Where a control is only process-attested (see
[section 7](#7-design-rationale) and the limits in [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md#13-honest-limits)),
the text says so.

## 2. The two layers

`governance/POLICY-HIERARCHY.md` ("Policy source classes") defines the vocabulary used here.

| | Layer A - agent operating layer | Layer B - delivery layer |
|---|---|---|
| Question it answers | How does an agent work here, and why? | What is delivered, and what is it worth? |
| Concern | Procedure: sessions, roles, delegation, review, verification, publication | Substance: business and functional goals, scope, requirements, acceptance |
| Typical artifacts | Rules and skills (`agent-env/`), adapters (`.claude/`, `.cursor/`, `.codex/`), hooks (`scripts/hooks/`), `igx_gov`, merge guard and merge policy, role registry, git hooks, CI workflows, rulesets, tests of these | Roadmaps, product architecture, requirements, plans, File Exchange SPEC/REPORT, ADRs, acceptance and qualification results |
| Enforcement | Technical (exit-code gates, hooks, CI) and procedural (rules, skills) | None of its own; layer A gates enforce the safety requirements it states |
| Changed by | Operator-merged PRs for the Control Plane (default allow elsewhere) | Agents under the global policy |
| Detail | [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md) | [DELIVERY-LAYER.md](./DELIVERY-LAYER.md) |

**Boundary rule.** Layer B may narrow the substantive scope of a task and may state real safety requirements that layer A
gates enforce. It never widens, replaces or tightens an orchestration rule. Orchestration text found in layer B (a roadmap
step list, an old ticket or plan procedure) is non-binding archive; no roadmap edit is needed before a run. A ticket or plan never
outranks layer A on orchestration. Choosing an execution methodology (for example IGX-SDD) is orchestration: it comes from
layer A plus Operator authorization, never from layer B text alone.

**Authorization.** There is no mandate, ticket or per-task approval artifact. The Operator's order in chat (or an accepted
plan) authorizes a task and its scope; one global policy (core rules, merge-policy tiers, default allow) says what agents
may do. Elevated changes need an independent review recorded in the PR description; Operator-tier paths stay Operator-merged.

```mermaid
flowchart LR
  subgraph B["Layer B - delivery"]
    RM["Roadmaps and requirements"]
    PK["Packages: one PR each"]
    AC["Acceptance and qualification"]
  end
  subgraph Z["Authorization"]
    MD["Operator order"]
  end
  subgraph A["Layer A - agent operating"]
    RL["Rules, skills, roles"]
    GT["Gates: igx_gov, merge guard, hooks, CI"]
  end
  RM -->|"goal and requirements"| MD
  MD -->|"permits scope"| PK
  RL -->|"how to work"| PK
  PK -->|"checked by"| GT
  GT -->|"merged value"| AC
  AC -->|"progress"| RM
```

## 3. Actors

| Actor | Role in the system |
|---|---|
| Operator | The human. Merges every Operator-tier governance surface, decides Operator-reserved questions, changes GitHub settings. |
| Orchestrator session | The lead agent session (default role `orchestrator`). Plans, implements or delegates, runs gates, opens PRs. May merge only through `igx_gov merge`. |
| `igx-implementer` | Subagent, implements one package or plan step in its own worktree and commits on its own branch. |
| `igx-reviewer` | Subagent, read-only advisory pre-review; kept as the Cursor integrator's reviewer gate (`igx_integrator.py`). Never records a PASS and never declares G6. Read-only search and planning use the native Explore and Plan agents. |
| Reviewer session | A separate session that performs the independent C4 code review: a desktop session (`local_<uuid>`) using `igx_gov review-record`, or a headless session (`cli_<uuid>`) started by `igx_gov review-run`. |
| GitHub | Hosts PRs, Actions and the rulesets for `development` and `main`. The only server-side enforcement. |
| Local hooks | Claude Code hooks, Cursor and Codex guards, git `pre-commit` and `pre-push`. Local, process-attested controls. |

## 4. System context

```mermaid
flowchart TB
  OP["Operator"]
  subgraph B["Layer B - delivery artifacts"]
    RM["Roadmaps"]
    PL["Plans and SPECs"]
  end
  MD["Operator order"]
  subgraph A["Layer A - agent operating layer"]
    SRC["agent-env: rules, skills, agents"]
    AD["Adapters: .claude .cursor .codex"]
    subgraph AG["Agent sessions"]
      ORC["Orchestrator"]
      SUB["Subagents"]
      REV["Reviewer session"]
    end
    HK["Hooks and git hooks"]
    CLI["igx_gov and merge guard"]
  end
  GH["GitHub: PRs, Actions, rulesets"]
  OP -->|"orders"| MD
  OP -->|"sets"| GH
  RM --> MD
  SRC -->|"sync_agent_env.py"| AD
  AD --> AG
  MD -->|"authorizes"| ORC
  PL --- ORC
  ORC --> SUB
  HK -->|"guard tool calls"| AG
  ORC --> CLI
  REV --> CLI
  CLI -->|"gh, git"| GH
  GH -->|"required checks"| CLI
```

## 5. End-to-end flow

A package (elevated PR shown):

```mermaid
sequenceDiagram
  autonumber
  participant OP as Operator
  participant OR as Orchestrator
  participant IM as igx-implementer (worktree)
  participant GV as igx_gov
  participant GH as GitHub
  participant RV as Reviewer session
  OP->>OR: order (chat or accepted plan)
  OR->>OR: optional agent-env/plans plan with steps
  OR->>IM: package scope and write set
  IM->>IM: implement, commit
  IM->>GV: igx_gov prepush
  GV-->>IM: SDD check, policy registry, fast regression
  IM->>GH: git push own branch, gh pr create
  GH-->>GH: guard-required checks: ci-smoke, boundary-gates
  RV->>GH: read PR head
  RV->>GV: review-record (or orchestrator: review-run)
  GV->>GH: record Review PASS in the PR description
  OR->>GV: igx_gov merge --pr --expect-sha --session
  GV->>GV: C2-C8 against origin/development policy
  GV->>GH: squash merge, match-head-commit
  GV->>GV: verify merge commit parents and tree
  GV-->>OR: exit 0 (or 3 for Operator merge)
```

Steps in words:

1. The Operator gives the order (chat task or accepted plan).
2. For multi-step work the orchestrator writes a plan file under `agent-env/plans/` with `- [ ]` steps; accepting it
   starts the Claude Code stop guard.
3. An implementer works in its own worktree, limited to the package scope, and commits on its own branch.
4. `igx_gov prepush` runs the local quality sequence. After it passes, the agent may push its own branch and open the PR.
5. The merge guard requires two checks (the `development` ruleset requires none). Other red or pending jobs still block it unless the policy lists them as informational.
6. For an elevated PR an independent reviewer records `Review: PASS @ <sha>` in the PR description. The implementer never reviews or merges.
7. `igx_gov merge` evaluates checks C2-C8, merges, and verifies the merge commit. Paths in the operator tier, or any failed
   guard precondition on merge controls, end with exit 3 and the Operator merges.

## 6. Who decides what

| Decision | Operator | Layer A | Layer B |
|---|---|---|---|
| What the product must do, acceptance criteria | Confirms, reserves some decisions | - | Defines |
| Which work an agent may do, for how long | Gives the order | Sets the tiers and gates | Supplies requirements |
| How agents plan, delegate, review, publish | Approves changes to rules (Operator merge) | Defines and enforces | Never defines |
| Whether a PR may be merged by an agent | Merges everything outside the guard | Decides via C2-C8 and the path tiers | Narrows scope only |
| Which GitHub checks are required | Sets rulesets | Mirrors them in the merge policy | - |
| Formal certification (G6, IIAC) | Signs off | Provides the process and verifiers | States it only when it is the task goal |
| Execution methodology (for example IGX-SDD) | Authorizes per task | Provides the engine | Cannot select it |

## 7. Design rationale

| Mechanism | Why it exists |
|---|---|
| Minimal protected Control Plane (`protected_paths.yaml`) | Default allow: agents merge every path the policy does not list. Only what defines or enforces agent permissions, publication, launch and isolation, execution hooks, Goal Records, leases and trusted runtime configuration stays Operator-merged, so an agent cannot widen its own permissions, also not through a runtime dependency of the guard. Sensitive product areas are elevated: an independent review, not the Operator. |
| Independent review before merge | A review PASS from another session, never an implementer, is required at the head SHA. The reviewer only appends the review lines to the PR description through `igx_gov review-record`. |
| Merge only through `igx_gov merge` | One tool evaluates C2-C8, pins the merge to the reviewed head with `--match-head-commit`, and verifies the result. `gh pr merge`, pushes to `development` and `gh api` writes stay denied for agents. |
| Policy read from `origin/development` | The policy and the guard files are taken from the fetched base, never from the PR head or working tree, so a PR cannot change the rules that judge it. A self-check refuses when merge controls differ from `origin/development`. |
| No per-task authorization artifact | The Operator's order authorizes the task; one global policy bounds it. Mandates, tickets, plan digests and approval records were removed; `governance/tickets/` is a non-binding archive. |
| Cheap, bounded subagents | Typed subagents with fixed tool sets and turn limits do read-only and mechanical work. `general-purpose` is denied. Every ready independent package starts at once, one implementer each, and an elevated PR gets an independent review (`/igx-autonomy`, R1/R2). |
| Worktrees | Parallel implementers need isolated checkouts. Worktrees live outside the repository under `<parent>/_wt/<repo>/<slug>`; the main checkout is never altered by a parallel agent. |
| Policy pin and held-path freeze | Advisory integrity records for policy files (pin) and a freeze mechanism that is currently inactive. |

Lessons that shaped the merge rules: PR #925 was merged at 11:55 although its first independent audit (T-IGX-147-A,
3d59d58ef, recorded via #935 at 11:24) had returned FAIL; the re-audit PASS at 13972905f (798c32b1d, #940, 12:02) came only
after the merge. The audit of #924 (T-IGX-146-A, #937) returned FAIL; #927 was merged with an unsigned amendment (A2) and a
stale approval digest. Hence: no merge without a review PASS at the head and a valid authorization at the head; governance
surfaces stay Operator-merged.

## 8. Document map

| Document | Content |
|---|---|
| [AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md) | Layer A: sources, adapters, rules, skills, roles, autonomy, hooks, `igx_gov`, merge guard, review, CI, limits |
| [DELIVERY-LAYER.md](./DELIVERY-LAYER.md) | Layer B: roadmaps, packages, plans, File Exchange, doc pairs, IGX-SDD, acceptance |
| [AGENT-ARCHITECTURE.md](./AGENT-ARCHITECTURE.md) | Roles and control plane (summary) |
| [PARALLEL-EXECUTION.md](./PARALLEL-EXECUTION.md) | Worktrees and subagents (summary) |
| [CI-TIER-MAP.md](./CI-TIER-MAP.md) | Local profiles and CI jobs (summary) |
| [INDEPENDENT-REVIEW-HANDOFF.md](./INDEPENDENT-REVIEW-HANDOFF.md) | C4 code review routes and G6 / IIAC separation |
| [EVIDENCE-AND-CERTIFICATION.md](./EVIDENCE-AND-CERTIFICATION.md) | Delivery, verification and certification categories |
| [DEVELOPER-QUALITY-PROCESS.md](./DEVELOPER-QUALITY-PROCESS.md) | Local quality sequence and hooks |
| [OPERATIONS-AND-RECOVERY.md](./OPERATIONS-AND-RECOVERY.md) | Locks, bypass, recovery, merge refusals |
| [TOKEN_ECONOMY.md](./TOKEN_ECONOMY.md) | Claude Code token economy (runtime-specific) |
| [EXEC_ENV_WAVE_FLOW.md](../guides/EXEC_ENV_WAVE_FLOW.md) | Short order-to-merge package flow |
| [CURSOR_SOFTWARE_FACTORY.md](./CURSOR_SOFTWARE_FACTORY.md) | Optional Cursor tooling |
| [`governance/POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md) | Conflict order and policy source classes |

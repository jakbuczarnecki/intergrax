# Layer B - the delivery layer

Layer B is the delivery of tasks and roadmaps: what the product must do, in what order, with which acceptance criteria, and
what value merged work adds. It deliberately says nothing about how agents work; that is layer A
([AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md)). Authorization (the Operator's order under the global policy) connects the two. Entry point and
boundary rule: [ARCHITECTURE.md](./ARCHITECTURE.md).

## Contents

1. [What layer B is for](#1-what-layer-b-is-for)
2. [Authorization: one global policy](#2-authorization-one-global-policy)
3. [Roadmaps](#3-roadmaps)
4. [Product packages](#4-product-packages)
5. [Plans](#5-plans)
6. [File Exchange](#6-file-exchange)
7. [Product documentation pairs, capabilities, ADRs](#7-product-documentation-pairs-capabilities-adrs)
8. [Optional IGX-SDD v0.2](#8-optional-igx-sdd-v02)
9. [Acceptance and qualification](#9-acceptance-and-qualification)
10. [From roadmap goal to merged value](#10-from-roadmap-goal-to-merged-value)

## 1. What layer B is for

Layer B exists so that work is chosen and judged by functional and business value. Its artifacts define the substance of a
task; layer A decides how an agent carries it out.

| Layer B may contain | Layer B may not contain |
|---|---|
| Business and functional goals | Session, role or delegation procedure |
| Product scope and requirements | Review, merge or publication steps |
| Product architecture and domain design | Rules that widen, replace or tighten a layer A rule |
| Substantive order and dependencies | The choice of an execution methodology |
| Quality requirements, expected tests, acceptance criteria | Authority grants (the Operator's order and the global policy decide) |
| Formal qualification results, when they are part of the task goal | Certification claims made by an implementer |
| Real safety requirements that layer A gates enforce | |

Orchestration text that remains in older roadmaps, tickets (`governance/tickets/` is a non-binding archive) or plans is non-binding archive. A roadmap that states a
procedure or grants authority is corrected, not followed.

## 2. Authorization: one global policy

The Operator's order in chat (or an accepted plan) authorizes a task and its scope. No mandate, ticket, `Ref:` or other
per-task artifact is required, and none replaces them. What an agent may do is set once, globally:
[`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md) (Delivery, Autonomy) and the merge-policy tiers in
`governance/merge_policy/protected_paths.yaml` (default allow, minimal protected Control Plane):

| Tier | Merge |
|---|---|
| `ordinary` (any unlisted path) | Agent merge (`igx_gov merge`) with C2-C7 green; the orchestrator merges an executor's PR |
| `elevated` | Agent merge with an independent review recorded in the PR description (C4/C5), SHA binding and the non-weakening check |
| `operator` (Control Plane) | Operator merge (`OPERATOR MERGE READY`) |

A failed gate (exit 2) is fixable: the agent fixes the cause and re-runs the merge. Exit 3 is only for an Operator-tier
path, an invalid or tampered policy or control file, or a reserved decision (core, Delivery). All agents and the Operator
share one GitHub token, so every control here is a repository-process control, not proof of identity.

## 3. Roadmaps

| Location | Content |
|---|---|
| [`docs/project/maintainers/delivery-specifications/`](../../maintainers/delivery-specifications/) | Active delivery specifications: the only execution scope of a campaign, roadmap, layer or module ([`intergrax-core.md`](../../../../agent-env/rules/intergrax-core.md), Delivery specifications) |
| [`docs/project/overview/`](../../overview/) | Public product roadmaps (reference) |
| the qualification tree under `docs/project/maintainers/` | Qualification records (reference) |
| the plan tree under `governance/tickets/` | Historical campaign plans (non-binding archive) |
| `coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md` | File Exchange design role; SPEC substance derives from the delivery specification |

**Roadmap neutrality standard.** Roadmaps carry product scope, requirements, dependencies, acceptance criteria and quality
targets only. Procedure lives in `agent-env/`, `governance/agent-control-plane/` and `governance/merge_policy/`; authority
is the Operator's order under the global policy ([`POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md), "Policy source classes").
Example: a `<roadmap>.md` may state that it prescribes no execution procedure and treats the older plan file as history.

**From goal to packages.** An executor receives extracted requirements and acceptance criteria, never roadmap orchestration
text. For a campaign, roadmap, layer or module the delivery specification supplies scope, requirements and acceptance, and no other document replaces it; the Operator's order supplies the
authorization. The orchestrator then cuts the goal into packages (section 4).

## 4. Product packages

**Package.** One coherent functional change is one package: one PR, whose description is the record. Batch-first: a package
is the largest safe coherent functional outcome; a feature is never split only to satisfy procedure.

**Review record (elevated PRs only).** The PR description carries `Implementer session: <id>`, a `## Review` section with
`Review: PASS @ <head sha>` and `Reviewer session: <id>` (written by `igx_gov review-record` or `review-run`), and optionally
`History: preserve` (merge commit instead of squash). Ordinary PRs carry none of it.

**Tickets are archive.** `governance/tickets/T-IGX-*.md` and their plans are historical, non-binding records
([README](../../../../governance/tickets/README.md)). No new ticket, `Mandate:`, `Plan digest:`, `Approved:` or `Ref:` trailer
exists; no gate reads one.

**Delivery skills.** The procedures that create and run a package are layer A: see [skills](./AGENT-OPERATING-LAYER.md#3-skills-and-subagents).

## 5. Plans

| Plan kind | Location | Status |
|---|---|---|
| Agent plan | `agent-env/plans/<name>.md` | Current. `- [ ]` steps; starts the stop guard. Part of the agent operating layer |
| Ticket plan | `governance/tickets/plans/<plan>.md` | Historical archive, non-binding. New packages publish no plan beforehand |
| Campaign plans | `governance/tickets/plans/<campaign-plan>.md` | Historical archive, non-binding; campaign scope is the delivery specification |

## 6. File Exchange

File Exchange (`coordination/`, contract 1.5) is the architect-to-executor contract: one English `SPEC.md` and one English
`REPORT.md` per task, kept on `development` instead of pasted between chats. Details: [`coordination/README.md`](../../../../coordination/README.md).

- Roles: the Coordinator (Architect) publishes SPECs and records acceptance; the Executor implements, tests, publishes its
  work and the REPORT; the Operator authorizes material decisions; an independent verifier replays the result. A SPEC grants
  no permission; the protocol governs transport, not authorization.
- Layout: `coordination/<domain>/<NNNN-slug>/SPEC.md` and `REPORT.md`; a domain is any existing directory under
  `coordination/`, and the Operator or the first SPEC creates new ones.
- A path-only message naming a SPEC is an execution assignment: the executor reads the SPEC at its publication commit and
  begins without routine confirmation questions.
- Publication modes `REPORT_ONLY`, `DIRECT_DEVELOPMENT`, `AUTHORIZED_INTEGRATION` are declarations, not authority.

```mermaid
flowchart LR
  SP["Coordinator publishes SPEC"] --> EX["Executor builds candidate (SHA + tree)"]
  EX --> WT["Witnesses and gates"]
  WT --> VR["Fresh-session verifier replay"]
  VR --> RP["REPORT with receipt"]
  RP --> CI["CI on exact candidate"]
  CI --> AC["Coordinator acceptance (file_exchange_accept.py)"]
```

An Executor COMPLETE is not an ACCEPTED task. Merge and push mechanics for File Exchange PRs are layer A: see the [merge guard](./AGENT-OPERATING-LAYER.md#8-merge-guard) and the [hooks](./AGENT-OPERATING-LAYER.md#6-runtime-guards).

## 7. Product documentation pairs, capabilities, ADRs

Product decisions and designs are recorded in documents:

| Where | What |
|---|---|
| `docs/project/architecture/<DOMAIN>.md` and `docs/project/maintainers/plans/<DOMAIN>.md` | A 1:1 pair: what the harness should do, and what is done and next. One domain per chat |
| [`docs/project/capabilities/`](../../capabilities/README.md) | Cross-layer features: `capabilities/architecture/<FEATURE>.md` paired 1:1 with `capabilities/plan/<FEATURE>.md` |
| [`docs/project/technical/adr/`](../adr/README.md) | Architecture decision records for significant harness decisions; if none is needed, record "no ADR needed" with a rationale in the PR or plan row |

## 8. Optional IGX-SDD v0.2

IGX-SDD (Spec-Driven Delivery) is an optional methodology implemented as an extension of
[`IGX-SDD-REFERENCE.md`](./IGX-SDD-REFERENCE.md), which is its sole
normative source (reference only; no skill loads it). It is active only when the Operator's own authorization for the task (an Operator message or an
Operator-approved authorization record) sets `DELIVERY_METHOD: IGX-SDD v0.2`. A marker in roadmap, ticket or plan text does
not activate it. Without that authorization the simplified DevOS (global policy, gates, guarded publication) is used.

IGX-SDD adds requirement-level evidence and delivery measurements; the architect or an authorized reviewer reconciles
acceptance and remaining scope. It creates no authorization, no gate exemption and no certification. Host integration,
durable telemetry and performance benefit remain subject to qualification. The CLI is `igx_gov sdd`.

## 9. Acceptance and qualification

- Acceptance criteria live in the delivery specification, the SPEC or the PR description (roadmaps are reference). They are checked by tests and by the C4
  code review, which looks at scope, acceptance criteria, correctness, tests, non-weakening and unrelated changes.
- Delivery categories ([EVIDENCE-AND-CERTIFICATION.md](./EVIDENCE-AND-CERTIFICATION.md)): A functional delivery and B
  functional verification apply to every task; C formal certification applies only when it is the task goal or a binding
  requirement. B never turns into C on its own.
- Qualification results feed back as layer B facts (for example records in the qualification tree and the
  roadmap progress rows). Agents do not certify: an implementer never sets `g6_independent_audit_pass` or
  `dcp_program_certified`, and a certification task still runs the full independent process.
- The Execution Environment program is closed (`EXEC_ENV_CLOSURE.md`); product delivery has priority. The short package
  flow is in [EXEC_ENV_WAVE_FLOW.md](../guides/EXEC_ENV_WAVE_FLOW.md).

## 10. From roadmap goal to merged value

```mermaid
flowchart LR
  RG["Delivery specification"] --> MD["Operator order"]
  MD --> PK["Package"]
  PK --> PR["PR with tests"]
  PR --> RV["Independent review and gates (layer A)"]
  RV --> MV["Merged value on development"]
  MV --> RP["Roadmap progress and acceptance"]
  RP --> RG
```

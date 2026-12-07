# Layer B - the delivery layer

Layer B is the delivery of tasks and roadmaps: what the product must do, in what order, with which acceptance criteria, and
what value merged work adds. It deliberately says nothing about how agents work; that is layer A
([AGENT-OPERATING-LAYER.md](./AGENT-OPERATING-LAYER.md)). Authorization (the mandate) connects the two. Entry point and
boundary rule: [ARCHITECTURE.md](./ARCHITECTURE.md).

## Contents

1. [What layer B is for](#1-what-layer-b-is-for)
2. [Mandates: the authorization bridge](#2-mandates-the-authorization-bridge)
3. [Roadmaps](#3-roadmaps)
4. [Product packages and tickets](#4-product-packages-and-tickets)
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
| Quality requirements, expected tests, acceptance criteria | Authority grants (that is a mandate) |
| Formal qualification results, when they are part of the task goal | Certification claims made by an implementer |
| Real safety requirements that layer A gates enforce | |

Orchestration text that remains in older roadmaps, tickets or plans is non-binding archive. A roadmap that states a
procedure or grants authority is corrected, not followed.

## 2. Mandates: the authorization bridge

A mandate is an Operator authorization record for routine product packages. It is the only thing that lets an agent merge a
package without a per-package approval. Contract: [`governance/mandates/README.md`](../../../../governance/mandates/README.md);
single interpretation in `scripts/governance/mandate.py`.

**Fields** (`governance/mandates/M-NNN.yaml`, schema `intergrax.mandate.v1`; unknown or missing keys are errors):

| Field | Content |
|---|---|
| `id` | `M-NNN`, equal to the file name |
| `requirements` | Non-empty list of `{path, version}`; `version` is a full 40-hex commit that is an ancestor of `origin/development` and holds the path |
| `product_scope` | What the mandate covers and what stays with the Operator |
| `allowed_paths`, `excluded_paths` | Repository prefixes (ending `/`) or globs; an excluded match always wins |
| `operations` | Subset of `implement`, `test`, `push`, `open_pr`, `guarded_merge` |
| `budget` | `{policy, limits}`; `policy` is a path that exists at `origin/development`; `limits` is text or null |
| `valid_from`, `valid_until` | Inclusive dates |
| `authorization` | `{by: Operator, decided_at, statement}` |

**Validation.** A mandate counts only as read at `origin/development`, never from a working tree or PR head. The ticket
check requires: the mandate is valid today, the operation is permitted, every ticket write-set item lies inside the
mandate, and `History:` is valid. The merge guard additionally requires every changed path to be in the ticket write set
and inside the mandate. The mandate directory is Operator-merge-only.

| Mandate | Scope |
|---|---|
| M-001 | KR-24 (product scaffold passes strict agent-contract authority) and wiring `recurrence.py` into host composition; valid 2026-12-06 to 2027-01-31 |
| M-002 | The whole ARCH-FREEZE roadmap up to its final goal; Operator-reserved decisions, GitHub settings, protected-path merges and layer A surfaces are excluded; valid 2026-12-06 to 2027-06-30 |

**What a mandate never is.** It is not orchestration, not a roadmap, not a plan. It does not exempt a change from any gate,
review or qualification. Its `budget.limits` is a process limit that no gate reads. All agents and the Operator share one
GitHub token, so a mandate is a repository-process control, not proof of identity.

## 3. Roadmaps

| Location | Content |
|---|---|
| [`docs/project/overview/`](../../overview/ROADMAP.md) | Public product roadmap and the harness and public-experience roadmaps |
| `docs/project/maintainers/qualification/` | [`ARCH_FREEZE_ROADMAP.md`](../../maintainers/qualification/ARCH_FREEZE_ROADMAP.md) (canonical ARCH-FREEZE specification) and other campaign roadmaps |
| `governance/tickets/plans/` | Master plans for Intelligence-X, ASF-SEF and Scenario Factory |
| `coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md` | Names the canonical starting points per domain for File Exchange |

**Roadmap neutrality standard.** Roadmaps carry product scope, requirements, dependencies, acceptance criteria and quality
targets only. Procedure lives in `agent-env/`, `governance/agent-control-plane/` and `governance/merge_policy/`; authority
lives in Operator mandates ([`POLICY-HIERARCHY.md`](../../../../governance/POLICY-HIERARCHY.md), "Policy source classes").
Example: `ARCH_FREEZE_ROADMAP.md` states that it prescribes no execution procedure and treats the older plan file as history.

**From goal to packages.** An executor receives extracted requirements and acceptance criteria, never roadmap orchestration
text. The roadmap supplies the requirement text; a mandate pins it by commit (`requirements`) and supplies the
authorization. The orchestrator then cuts the goal into packages (section 4).

## 4. Product packages and tickets

**Package.** One coherent functional change is one package: one traceability record and one PR. Batch-first: a package is the
largest safe coherent functional outcome; a feature is never split across records only to satisfy procedure. The write set is
declared up front.

**Ticket.** `governance/tickets/T-IGX-<NN>-<L>.md` is the minimal trace record, not a deliverable and not an authorization
([README](../../../../governance/tickets/README.md)). Under the mandate model it carries:

1. exactly one `Mandate: governance/mandates/M-NNN.yaml` line;
2. `Implementer session:` (plus `Previous implementer sessions:` after a handover);
3. `## Lifecycle state`;
4. `## Write set` (backticked paths inside the mandate `allowed_paths`);
5. `## Review` (`Review: PASS @ <sha>` and `Reviewer session:`, written by `igx_gov review-record`).

Optional: Scope, Test contract, Out of scope, Lease holder (advisory), Checkpoint (the `igx_gov ticket` output),
`History: preserve`. A new ticket without `Mandate:` is not an authorization and is merged by the Operator. Commits touching
`intergrax/`, `agents/`, `applications/` or `scripts/` carry the trailer `Ref: governance/tickets/T-IGX-<NN>-<L>.md`.

**Lifecycle** (`task_lifecycle.yaml`, enforced by `verify_ticket_lifecycle.py`):

```mermaid
stateDiagram-v2
  [*] --> in_progress: mandate ticket starts here
  in_progress --> quality_gate: igx_gov ticket passed
  quality_gate --> in_progress: rework
  quality_gate --> ready_for_audit: independent audit may start
  ready_for_audit --> closed
  closed --> [*]
```

`quality_gate` means the implementer ran `igx_gov ticket`. `ready_for_audit` means an independent auditor may start when a
G6 audit is required; an implementer never sets a PASS or claims G6. `closed` is reachable only from `ready_for_audit`. The states `draft`, `plan_pending` and `plan_approved` exist in the file for legacy
tickets.

**Legacy (pre-mandate) approvals.** Tickets authorized before the mandate model (T-IGX-177-A) carry `Plan digest:`,
`Approved:` (operator or operator-delegate), `Delegation:` and `Delegate session:`. They keep working only for tickets
already on `origin/development`, or they migrate to a mandate (`governance/mandates/README.md`). No new package uses that path;
CI fails a new non-mandate ticket that carries a legacy approval. Delegation records are checked for historical tickets only.

**Delivery skills.** `/igx-devos-package-delivery` is the batch-first procedure; `/igx-devos-trace-record` creates the
record. Both are layer A procedure that serve this layer.

## 5. Plans

| Plan kind | Location | Status |
|---|---|---|
| Agent plan | `agent-env/plans/<name>.md` | Current. `- [ ]` steps and a `Mandate:` line; starts the stop guard. Part of the agent operating layer |
| Ticket plan | `governance/tickets/plans/PLAN_T-IGX-*.md` | Historical and legacy: linked from a ticket by `Plan digest:` and `Plan:` for legacy approval. New packages publish no plan beforehand |
| Master plans | `governance/tickets/plans/*-MASTER-PLAN.md` | Campaign-level plans (Intelligence-X, ASF-SEF, SFX) |

## 6. File Exchange

File Exchange (`coordination/`, contract 1.5) is the architect-to-executor contract: one English `SPEC.md` and one English
`REPORT.md` per task, kept on `development` instead of pasted between chats. Details: [`coordination/README.md`](../../../../coordination/README.md).

- Roles: the Coordinator (Architect) publishes SPECs and records acceptance; the Executor implements, tests, publishes its
  work and the REPORT; the Operator authorizes material decisions; an independent verifier replays the result. A SPEC grants
  no permission; the protocol governs transport, not authorization.
- Layout: `coordination/<domain>/<NNNN-slug>/SPEC.md` and `REPORT.md`; domains `arch-freeze`, `enterprise-campaign`,
  `intelligence`, `adaptive-harness-evolution`.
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

An Executor COMPLETE is not an ACCEPTED task. A SPEC-only or REPORT-only PR may be squash-merged by an agent through
`igx_gov merge` once the `File Exchange` check is green; a REPORT is merged by its executor session, never its verifier.
The pre-push hook checks File Exchange receipts for every update of `development`.

## 7. Product documentation pairs, capabilities, ADRs

Product decisions and designs are recorded in documents, not in tickets:

| Where | What |
|---|---|
| `docs/project/architecture/<DOMAIN>.md` and `docs/project/maintainers/plans/<DOMAIN>.md` | A 1:1 pair: what the harness should do, and what is done and next. One domain per chat |
| [`docs/project/capabilities/`](../../capabilities/README.md) | Cross-layer features: `capabilities/architecture/<FEATURE>.md` paired 1:1 with `capabilities/plan/<FEATURE>.md` |
| [`docs/project/technical/adr/`](../adr/README.md) | Architecture decision records for significant harness decisions; if none is needed, record "no ADR needed" with a rationale in the PR or plan row |

## 8. Optional IGX-SDD v0.2

IGX-SDD (Spec-Driven Delivery) is an optional methodology implemented as an extension of
[`igx-devos-package-delivery`](../../../../agent-env/skills/igx-devos-package-delivery/SKILL.md), which is its sole
normative source. It is active only when the Operator's own authorization for the task (an Operator message or an
Operator-approved authorization record) sets `DELIVERY_METHOD: IGX-SDD v0.2`. A marker in roadmap, ticket or plan text does
not activate it. Without that authorization the simplified DevOS (mandate, trace record, gates, guarded publication) is used.

IGX-SDD adds requirement-level evidence and delivery measurements; the architect or an authorized reviewer reconciles
acceptance and remaining scope. It creates no authorization, no gate exemption and no certification. Host integration,
durable telemetry and performance benefit remain subject to qualification. The CLI is `igx_gov sdd`.

## 9. Acceptance and qualification

- Acceptance criteria live in the roadmap, the SPEC or the ticket Test contract. They are checked by tests and by the C4
  code review, which looks at scope, acceptance criteria, correctness, tests, non-weakening and unrelated changes.
- Delivery categories ([EVIDENCE-AND-CERTIFICATION.md](./EVIDENCE-AND-CERTIFICATION.md)): A functional delivery and B
  functional verification apply to every task; C formal certification applies only when it is the task goal or a binding
  requirement. B never turns into C on its own.
- Qualification results feed back as layer B facts (for example `docs/project/maintainers/qualification/` records and the
  roadmap progress rows). Agents do not certify: an implementer never sets `g6_independent_audit_pass` or
  `dcp_program_certified`, and a certification task still runs the full independent process.
- The Execution Environment program is closed (`EXEC_ENV_CLOSURE.md`); product delivery has priority. The short package
  flow is in [EXEC_ENV_WAVE_FLOW.md](../guides/EXEC_ENV_WAVE_FLOW.md).

## 10. From roadmap goal to merged value

```mermaid
flowchart LR
  RG["Roadmap goal and requirements"] --> MD["Operator mandate"]
  MD --> PK["Package: write set + ticket"]
  PK --> PR["PR with tests"]
  PR --> RV["Independent review and gates (layer A)"]
  RV --> MV["Merged value on development"]
  MV --> RP["Roadmap progress and acceptance"]
  RP --> RG
```

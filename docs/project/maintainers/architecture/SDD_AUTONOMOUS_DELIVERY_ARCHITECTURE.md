# INTEGRAX SDD — Autonomous Delivery Architecture

**Document ID:** SDD-ARCH-001  
**Revision:** 2.0-R2  
**Status:** CANONICAL TARGET ARCHITECTURE — OPERATOR-ACCEPTED DESIGN; IMPLEMENTATION AND QUALIFICATION OPEN  
**Established:** 2026-12-02  
**Scope:** Repository-level software delivery, DevOS integration and model-independent agent orchestration  
**Companion:** [SDD Autonomous Delivery — Implementation Roadmap](../plans/SDD_AUTONOMOUS_DELIVERY_ROADMAP.md)  
**Observed reference:** development @ `e4afbac9693cdf584b4f8a7d098865d57d7d20a5` / tree `616e9f8f7df3d98edb10f2bb77a805a1cd215cfa`; File Exchange v1.4.2.

---

## 1. Purpose, ownership and reading contract

This document is the canonical architectural target for INTEGRAX SDD (Specification-Driven Delivery). It defines the system's purpose, responsibilities, contracts, trust boundaries, invariants, failure handling and successful operating conditions. Its companion roadmap defines the implementation sequence, acceptance tests, progress and historical evolution.

The system enables a software project to be configured so that an Architect/Coordinator and eligible execution models collaborate across durable specifications, independently verified results and governed integration. The business outcome is accepted software behavior delivered predictably with minimal routine human intervention, not the generation of specifications, reports or commits.

The Operator accepted the architecture shape and roadmap v2.0-R1 in the 2026-12-02 design discussion and requested these two canonical English documents on development. This records architectural acceptance, not a cryptographic signature, approval of an implementation digest, or activation of new execution or publication authority. No completion, formal G6/IIAC/FRZ certification, domain closure or runtime qualification follows from this publication.

### 1.1 Precedence and compatibility

| Source | Responsibility |
|---|---|
| This architecture | Normative target behavior, design decisions and invariants |
| Companion implementation roadmap | Work breakdown, order, tests, evidence and implementation history |
| [File Exchange protocol](../../../../coordination/README.md), [Coordinator instructions](../../../../coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md), [SPEC template](../../../../coordination/SPEC_TEMPLATE.md), [REPORT template](../../../../coordination/REPORT_TEMPLATE.md) | Effective operational contract until an authorized, qualified successor is activated; thereafter conform to this target |
| [DevOS documentation](../../technical/devos/README.md), [ticket-driven work skill](../../../../agent-env/skills/igx-devos-ticket-driven-work/SKILL.md), [T-IGX-099-A](../../../../governance/tickets/T-IGX-099-A.md) | Existing delivery methodology, scope, approvals, role and publication authority |
| Domain plans, operator decisions, security policy and certification protocols | Binding limits on execution, integration, policy changes and formal acceptance |

This target is not permission to disregard a currently effective rule. Resolve conflicts through the authorized migration and decision process. Historical tasks retain their original specification, applicable contract, decisions and evidence. A current transport adapter may handle a historical assignment only where existing authority permits. Optional native IGX-SDD v0.2, its enrollment, K6/K7 and activation gates are separate; this architecture does not enroll tasks or activate that engine. The simplified DevOS delivery profile remains distinct.

### 1.2 Strategic outcomes and non-goals

The system MUST deliver observable, coherent, business-relevant capabilities; issue executable specifications; preserve bounded executor autonomy; obtain independent candidate-bound evidence; integrate authorized changes safely; settle acceptance and update roadmap progress; recover after failures and restarts; support qualified providers without forcing a single model; and make cost and throughput observable.

It MUST NOT introduce a duplicate ticket system, a second permanent governance engine, a new product runtime dependency, mandatory vendor choice, a per-task remote branch/PR policy, automatic authorization expansion, self-certification, hidden background execution, or bureaucracy that grows without demonstrated value. It is not a security guarantee against arbitrary administrators or unrestricted credentials. It does not replace the INTEGRAX product's runtime orchestration architecture.

### 1.2.1 Product delivery first and minimal agent cognitive overhead (C01–C02)

The primary success criterion is accepted business functionality, not procedural activity. The Architect MUST concentrate on business outcomes, architectural decisions, coherent task scope and behavioral acceptance oracles. The Executor MUST concentrate on implementing, testing and correcting the specified capability. The independent verifier concentrates on actual behavioral evidence. Routine deterministic operations (SPEC validation, authority and identity checks, workspace/environment preparation, evidence capture, applicable gate execution, publication checks, CI reconciliation and progress calculation) SHOULD be performed by the existing delivery infrastructure wherever technically feasible and authorized. The model receives a compact result and an actionable next step; detailed diagnostics remain available on demand. Do not hide a genuine failure, uncertainty or authority boundary.

Provide one task-local context containing the business objective, relevant code/contract references, implementation steps, success conditions, approved scope and necessary constraints; avoid duplicating global governance text and rediscovering already validated facts. An infrastructure failure result should identify the failed check, actual cause/evidence, safe next action, responsible owner and whether a material Operator decision is necessary. A successful result should be concise and link to durable proof. This is a requirement on interfaces of existing components, not a mandate for another wrapper, DSL, agent or service.

No new mandatory component, ceremony, repeated qualification or abstraction may be introduced without a demonstrated defect or binding obligation and a proportionate safety, reliability or delivery-efficiency justification. Optimize the smallest existing component. Never trade away an applicable safety gate, independent evidence or authority to achieve a performance target.

### 1.3 Reusable project setup and commercial boundary

The design is intentionally portable. Invariant delivery semantics are independent of repository, model vendor, IDE, language toolchain and CI provider; project-specific policy is supplied by the existing authorized project configuration.

| Configuration surface | Project-defined values | INTEGRAX binding |
|---|---|---|
| Repository identity | trusted remote, integration ref, artifact locations | origin/development, coordination/ |
| Authority | policy source, ticket/approval resolver, role eligibility, allowed routes | DevOS, governance/tickets, role registry |
| Workspace | owned checkout layout, supported OS, locked dependency profile | Git worktree, uv.lock, task-local .venv |
| Execution | runtime profiles, launcher, evidence capture, quotas | qualified Cursor/Codex first; others only after qualification |
| Verification | independent identity, read/test profile, trusted evidence source | existing reviewer role and eligible independent mechanism |
| Integration | serial finalization, remote update policy, required gates | guarded fast-forward development |
| Acceptance | canonical requirement IDs, registers, CI sources, closure rules | AF, EC, II, AHE domain sources |
| Operations | pause, restart, retention, privacy, cost limits | approved infrastructure and operator policy |

The architecture may serve future reusable/commercial project setup. Packaging, distribution, licensing, customer isolation and claims of support are outside this approval and require separate decisions and qualification. Do not copy project secrets, historical customer data or INTEGRAX-specific approvals into another project.

## 2. Observed baseline and architectural rationale

These are historical audit observations, not live counters or proof of a later release. The fixed comparison window is `7e422dd3974b7879dced381a7f72f488d40a2bf1..e4b5d6f7187878d5fbdf9bdae2922d5468b03ac9`. In this window three of four roadmaps changed runtime code, none showed a new formal closure in the inspected canonical registers. A subsequent AF-0007 product commit and II-0004 PARTIAL report are outside that fixed window. Commit proportions are not time or productivity proportions.

```mermaid
pie showData
    title Observed 21 commits in the fixed v1.4.2 audit window
    "Product implementation" : 5
    "Qualification code" : 1
    "SPEC and REPORT" : 13
    "Decision and merge" : 2
```

| Historical indicator | Observed value |
|---|---:|
| Product implementation commits | 5 / 21 |
| Roadmaps with runtime changes | 3 / 4 |
| Roadmaps with new formal closures | 0 / 4 |
| Governance Fast failing cases before v1.4 | 15 |
| Governance Fast failing cases at audited v1.4.2 | 21 |
| EVOL-X B4 failing cases at audited v1.4.2 | 10 |
| Distinct changed product paths reported by ACT-N11 | 293 |

The two CI suites overlap in root causes; 21 + 10 is not a count of unique defects. ACT-N11 does not explain every failed test. Local observations such as 114 registered worktrees and intermittent shell denial were reported by a local auditor; re-measure on the actual host, not as verified current remote state.

```mermaid
flowchart LR
    A["15 historical Governance Fast failures"] --> B["v1.4: 19"]
    B --> C["v1.4.1: 21"]
    C --> D["v1.4.2: 21"]
    D --> E["Recovery target: 0 mandatory failures"]
```

| ID | Failure mechanism | Representative observation |
|---|---|---|
| RC-01 | Invalid SPEC admitted | AF-0007 and II-0004 punctuation on tree SHA; AHE-0003 missing version header |
| RC-02 | Divergent parsers/adapters | Codex rejects an authorized EC-0006 ticket path |
| RC-03 | Declaration accepted as evidence | EC-0005 PASS with pending post-commit check; arbitrary integer exit code accepted |
| RC-04 | Verification after product publication | AF-0005, EC-0004, II-0004 publish without required positive final-candidate evidence |
| RC-05 | Circular CI/report completion | Immutable report cannot attest its own future publication or later CI |
| RC-06 | Policy activation conflated with historical product freshness | ACT-N11 on product changes; repeated IIAC/EVOL-X failures |
| RC-07 | Runtime setup regressions | Adapter drift, L0, Cursor indexing, Claude pins, cross-OS paths, venv and verifier shell |
| RC-08 | Single checked-out development branch | Four concurrent writers compete; rebases invalidate evidence |
| RC-09 | SPEC scope not mechanically bounded by approved authority | Approved marker and model-provided path list alone inadequate |
| RC-10 | No durable settlement of incomplete work | Repeated qualification, missing receipts and non-accepted product changes |
| RC-11 | Manual handoff and unavailable local control | Chat Coordinator cannot intrinsically launch local CLI |
| RC-12 | Activity confused with outcomes | Many reports, no canonical closure increase; incomparable metrics |

These stable failure IDs explain the target invariants. Historical sources and design provenance are in section 17.

## 3. Logical architecture and responsibility boundaries

```mermaid
flowchart TB
    O["Operator: goals, authority, pause"] --> C["Architect / Coordinator"]
    R["Canonical roadmap and approved scope"] --> C
    C --> S["Immutable SPEC on trusted repository"]
    S --> K["Shared contract and authority checks"]
    K --> D["Runtime dispatcher / explicit handoff"]
    D --> E["Executor in owned workspace"]
    E --> W["Candidate and functional witnesses"]
    W --> V["Independent verifier: isolated read/test context"]
    V --> P["Trusted publication guard"]
    W --> P
    P --> G["Authorized integration ref"]
    G --> I["Mandatory CI and gate evidence"]
    E --> H["Immutable REPORT"]
    H --> A["Coordinator acceptance reconciliation"]
    I --> A
    V --> A
    A --> R
    A --> C
    A --> D
    O --> D
```

| Role | Owns | Must not do |
|---|---|---|
| Operator / applicable policy owner | strategic goals, material scope/authority/security decisions, operational stop, required sign-off | substitute authorization for test evidence |
| Architect / Coordinator | domain priorities, business objective, architecture, feasible SPEC, review, acceptance within delegated authority, next outcome | grant itself additional scope or declare formal certification without required role |
| Executor | task-local implementation, tests, corrections, independent review dispatch, truthful evidence and eligible publication | rewrite SPEC, certify its own work, select a new roadmap task, use another writer's checkout |
| Independent verifier | fresh-session independent reproduction and candidate-level findings | modify/publish evaluated product, impersonate formal certifier |
| Formal auditor/certifier/integrator | existing G6/IIAC/FRZ and integration responsibilities where applicable | bypass required separation or promote unqualified candidate |
| Shared infrastructure owner | CI, agent environment, common guard, shared blockers and authorized recovery | absorb unrelated domain decisions |
| Deterministic controls | identity, parsing, authority resolution, actual diff, evidence consistency, leases, gate evaluation and permitted publication | make business decisions or grant new authority |
| Dispatcher | durable assignment identity, eligible invocation, notification delivery, restart, pause and limits | design tasks, accept its own work or broaden permissions |

Roles are not model identities. The same vendor may supply distinct sessions only where actual independence and policy permit. Organizational independence and formal certifications follow their stronger requirements. A model or session name alone is not proof of separation.

### 3.1 Autonomy levels and truthful support

| Level | Qualified behavior |
|---|---|
| A1 | An eligible Executor implements one assigned SPEC. |
| A2 | It corrects in-scope failures and independently verifies the same task without routine steering. |
| A3 | It publishes through a qualified, authorized route with exact evidence. |
| A4 | Coordinator reconciles evidence, accepts eligible outcomes and selects next task without routine instructions. |
| A5 | Real dispatcher launches/resumes sessions, routes verified REPORT/CI events, deduplicates assignments, enables consecutive tasks without manual path transfer. |

Levels are empirical per runtime/host/profile, not declared by documentation. Path-only human handoff is a valid transitional A1-A4 mode and counted separately from mid-task steering. A GitHub-connected chat does not thereby control a local Windows process. A5 requires an actual eligible host or API and durable execution/reception mechanism. No unattended work may be claimed when only a human-triggered turn is available.

## 4. Authoritative identities and persisted contracts

| Identity | Source and invariant |
|---|---|
| Task key | Repository + roadmap + immutable SPEC path + SPEC_COMMIT; one active writer |
| SPEC_COMMIT | Exact commit introducing immutable assigned file on trusted development; never unrelated branch tip |
| Contract revision | Trusted publication history/activation boundary and pinned protocol; not a user-editable opt-out header |
| Product baseline | Full commit and tree, verified to exist and satisfy dependency policy |
| Candidate | Full commit and tree of actual evaluated code, separate from SPEC and REPORT commits |
| Outgoing range | Actual destination old object ID and proposed new object ID, complete commit and path set derived from Git |
| Invocation | Actual runtime producer, session/request or equivalent invocation identity, task and attempt |
| Evidence identity | Task, requirement/gate, phase, producer, candidate, command/oracle, result, artifact locator and integrity metadata |
| REPORT_COMMIT | Exact publication commit of matching immutable REPORT, independently obtained after push |
| Acceptance identity | Task key + accepted candidate + report identity + applicable authoritative register and evidence; idempotent |
| Finalization lease | task, owner, monotonic generation/fencing identity, expiry and expected remote head |

All stored identity/path data are untrusted until checked against repository and authoritative sources. A full SHA has exactly 40 hexadecimal characters for the current Git object format; validate existence, kind and actual tree. New fields are strict; known historical punctuation normalization is permitted only as explicit version-bound compatibility with unambiguous parse and Git object validation. Missing version cannot downgrade a new task. Fail closed on ambiguous identities or unknown versions; retain raw failure data.

### 4.1 Artifact ownership

- Coordinator owns creation of one immutable English SPEC.md. Executor owns one matching immutable English REPORT.md. Existing paths and prefixes AF, EC, II and AHE remain.
- SPEC pins contract, approved scope, sources and oracles; it is not itself an approval. A changed substantive contract receives a linked successor ID through existing procedures.
- REPORT is an evidence index and honest snapshot, not an acceptance authority. It is immutable after publication. Subsequent CI/acceptance is reconciled in an authorized existing record linked to report and candidate.
- Temporary work, runtime logs and intermediate receipts are stored in owned attempt-specific locations. Required evidence is accessible through controlled artifact sources with adequate retention. Inaccessible local filenames are insufficient for remote acceptance.
- A minimal dispatcher may store durable execution leases/checkpoints using existing suitable mechanisms or smallest approved extension. It must not duplicate the canonical roadmap or create another permanent ticket ledger.

## 5. Executable specification contract

The five numbered headings and Execution Directive of the existing [SPEC template](../../../../coordination/SPEC_TEMPLATE.md) remain. Add only data required for dispatch, execution and acceptance. A concise specification is a complete instruction, not a copy of the platform manual. Reference precise sources and existing skills only where relevant. Measure and reduce duplicated context, without truncating required invariants.

| Existing heading | Required target content |
|---|---|
| Execution Directive | Explicit task execution assignment; start/resume immediately when authorized; complete correction loop; independent evidence; no premature success; real stop conditions |
| 1. Identity & References | Task, roadmap, session, pinned protocol, full baseline SHA/tree, predecessor, approved ticket/plan digest/decisions, authority and runtime eligibility, exact relevant sources, readiness and publication mode |
| 2. Objective | Business value, current demonstrated gap, expected observable target behavior, canonical requirement IDs, distinction between implementation and qualification |
| 3. Implementation | Architectural decision, interfaces and preserved invariants, exact write set, owned workspace, ordered steps and checkpoint exit conditions when needed, routine implementation discretion |
| 4. Acceptance | Requirement-level positive/negative/regression oracles, commands and expected results, mandatory evidence IDs and phase-specific gates, independent execution, applicable formal controls, precise DoD |
| 5. Constraints & Delivery | Exclusions, boundaries, resource limits, authorized route, recovery/stop rules, output location, expected roadmap effect |

### 5.1 Requirement-level contract

Every mandatory R/CP must have a unique ID, reference to canonical requirement, business outcome, initial condition, operation, expected observable behavior, negative or regression condition where applicable, verification oracle, actual evidence source and acceptance phase. For each witness specify expected result including allowed exit code(s), assertion, count or output where meaningful. A test name or general instruction to run tests is insufficient. Semantic review by Architect determines whether oracles prove the required behavior. Deterministic validation can ensure structure, references, authority and consistency, not guarantee arbitrary business feasibility.

Illustrative requirement (not a new task or approval):

| Field | Example: GCA STRICT lifecycle repair |
|---|---|
| Canonical outcome | Release session-owned write resources on failed application initialization |
| Business value | Avoid unavailable store after failed startup |
| Initial state | Session owns a live write lock; a second open fails for that reason |
| Operation | Force a genuine initialization failure before normal lifecycle cleanup is installed |
| Expected behavior | Session-owned resources released without caller cleanup; original exception remains primary |
| Negative behavior | No release of unrelated resources; no swallowed or replaced primary exception |
| Oracle | Attempt to reopen store before manual closing of original session; succeeds only after actual fix |
| Regression | Normal startup/shutdown and ownership behavior unchanged |
| Evidence | RED on original product, GREEN on candidate, independent replay, relevant regression results |
| Phase | Functional proof and independent verdict before product publication; later CI and acceptance separately |

Executor chooses ordinary coding details and test fixtures inside approved scope, but may not remove required scenarios, change acceptance criteria, invent prerequisites, or silently broaden architecture or authority.

### 5.2 Shared validation and dispatch

One common parser/authority contract is consumed by Coordinator, Executor, verifier, publication guard, artifact CI and acceptance reconciliation. Validate required sections/fields, actual identities, canonical references, known/new paths (explicitly identify intended new files), unique R/CP coverage, expected results, phase ordering, role eligibility, scope and feasible publication mode. Existing tickets and policies supply authority; Approved: without matching plan, scope and decision is insufficient. Ambiguous historic authority requires explicit resolution.

Coordinator performs semantic feasibility review and validates before publication. Runtime verifies local capability after dispatch and before expensive work. Coordinator without host access must not claim host checks. SPEC creation uses authorized coordination-only write, followed by verified remote file and immutable publication commit. Never silently edit published SPEC.

Allowed write set = intersection of approved ticket, approved plan/digest, applicable decisions, role, adapter capability and current policy. SPEC write set must be a subset. Protected governance, CI, hooks, adapters and policy require explicit applicable authority. A narrowly authorized ticket checkpoint (EC-0006's exact ticket path) is not permission to change other tickets or material policy.

## 6. End-to-end lifecycle and acceptance semantics

```mermaid
stateDiagram-v2
    [*] --> Assigned
    Assigned --> Ready: SPEC and preflight valid
    Assigned --> Blocked: real prerequisite absent
    Ready --> Implementing
    Implementing --> Testing
    Testing --> Implementing: in-scope failure
    Testing --> Verifying: freeze candidate
    Verifying --> Implementing: independent finding
    Verifying --> Finalizing: exact PASS
    Finalizing --> Verifying: candidate changed
    Finalizing --> Published: authorized push
    Published --> AwaitingAcceptance: CI or formal checks pending
    AwaitingAcceptance --> Accepted: all mandatory facts proven
    AwaitingAcceptance --> Recovery: required check failed
    Recovery --> Implementing: authorized correction
    Implementing --> Blocked: actual boundary
    Verifying --> Blocked: capability or authority boundary
    Blocked --> Ready: verified resume condition
    Accepted --> [*]
```

This diagram is a logical projection of existing artifacts and facts, not a mandate to add a parallel persisted lifecycle. Minimal independent facts: VERIFIED means required technical observations on exact candidate; PUBLISHED means verified remote presence via permitted route; ACCEPTED means all required stages and applicable formal controls resolved in authoritative register. None implies another.

| Phase | Must hold | Responsible authority |
|---|---|---|
| PRE-EXECUTION | valid SPEC, applicable approval, baseline/workspace, available execution and independent test capability | Coordinator + Executor |
| PRE-PUBLICATION | required positive/negative/regression evidence, exact candidate, independent PASS when required, authority and applicable gates | Executor + verifier + guard |
| PUBLICATION | actual outgoing range authorized, trusted guard, finalization ownership, fast-forward or specifically authorized integration | existing publisher/guard |
| POST-PUBLICATION | exact required CI run/job/attempt and other controls actually complete; remote product/report identities confirmed | authoritative CI and Coordinator |
| ACCEPTANCE | all mandatory obligations resolved; explicit domain acceptance and formal certification when in scope | Coordinator within authority; required independent/formal roles |

A future event must never be marked PASS. A report produced after valid product publication while CI is pending may record the technical/published facts and explicit pending acceptance; it is not successful task completion. A qualified successor contract must give this state an unambiguous representation compatible with existing status consumers, without a second permanent state machine. Historical PARTIAL remains historical, not retroactively converted. A single immutable report can be reconciled later from authoritative CI and acceptance register.

COMPLETE is the terminal successful delivery assertion only after every applicable DoD item is evidenced, product and report publication verified, and required acceptance settled. Executor completion of implementation is distinct; Coordinator closes the full task. Executor returns honest PARTIAL/BLOCKED/FAILED when real boundary prevents completion. Invalid receipts do not yield success; raw failure data must remain retrievable even if primary report cannot validate. No obligation to continue indefinitely after a genuine resource/safety boundary.

### 6.1 Normal sequence

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant G as Trusted repository
    participant D as Dispatcher or explicit handoff
    participant E as Executor
    participant V as Independent verifier
    participant P as Trusted guard
    participant I as CI
    C->>G: Validate and publish immutable SPEC
    G-->>C: Exact SPEC_COMMIT
    C->>D: Assign task identity
    D->>E: Start one eligible invocation
    E->>G: Fetch pinned SPEC and baseline
    E->>V: Short real capability probe
    loop Authorized correction until evidence complete or genuine boundary
        E->>E: Reproduce gap, implement, test
        E->>V: Independently verify frozen SHA and tree
        V-->>E: Original observations and verdict
    end
    E->>P: Request finalization and product publication
    P->>G: Verify range and authorized exact update
    G-->>I: Product candidate event
    E->>G: Publish immutable REPORT with actual facts
    I-->>C: Exact candidate CI outcome
    G-->>C: Verified REPORT publication
    C->>C: Reconcile evidence and domain acceptance
    C->>G: Authorized register update when eligible
    C->>D: Next validated task or resume
```

Exact gate order follows governing contract. If a valid candidate is not yet publishable, task stays open and no unauthorized push is attempted.

## 7. Autonomous execution and independent verification

Eligible Executor performs actual readiness check: correct owned checkout and baseline, clean tracked state where required, canonical hooks, locked environment/import provenance, runtime identity and working shell/read/test access for independent verifier, route prerequisites and resource limits. A fresh process identity alone does not demonstrate test capability. Shortest useful probe reads pinned candidate and executes allowed test command; no full duplicate audit.

For bug fixes, meaningful RED reproduces identified defect on unchanged product, not missing command/setup. Same behavioral oracle turns GREEN on implemented candidate; adjacent regressions pass. New behavior uses suitable before/after demonstration. Avoid mock-only or cleanup-masked proof where actual behavior required. Verifier checks tests exercise real production pathways and negative cases, independently executes specified witnesses, preserves observations and returns original verdict; not endorsement of Executor summary.

On test or verifier failure, Executor fixes authorized in-scope problems within same assignment, reruns affected evidence and obtains required fresh independent verdict on resulting exact candidate. Two ineffective corrections to same unchanged cause trigger reassessment of method and genuine boundary; productive corrections of other defects not capped. Preserve prior evidence as historical, not proof for changed candidate. Continue independent authorized work where safe.

Fresh verifier uses actual permitted separate process/session with read-only product view and writable isolated temporary area for tests as needed. Its credentials cannot publish/change reviewed product. Reproduce witness using native eligible runtime or authorized equivalent, without mandatory cross-vendor dependency. Cursor CLI is one possible mechanism; Codex needs separately qualified equivalent without assuming Cursor availability. Claude Code and Antigravity not enabled for autonomous publication merely because config files exist. Never disable sandbox, trust boundary or approval control to obtain result. G6, IIAC and FRZ independence are additional obligations, not replaced by task-level receipt.

## 8. Evidence architecture and trust model

```mermaid
flowchart LR
    S["SPEC: frozen oracle"] --> X["Controlled execution of actual command"]
    K["Exact candidate / environment"] --> X
    X --> L["Original stdout, result, artifact"]
    V["Separate independent runtime"] --> L
    L --> B["Trusted artifact / independently retrieved result"]
    B --> J["Identity, integrity, outcome checks"]
    S --> J
    C["CI: run/job/attempt and tested SHA"] --> J
    J --> A["Acceptance decision"]
    M["Model summary / JSON"] -. "index only" .-> J
```

| Evidence level | Source | Use |
|---|---|---|
| E0 | Model assertion or manually composed PASS | Never sufficient for acceptance |
| E1 | Actual Executor output | Supporting evidence and correction diagnostics |
| E2 | Independently produced actual runtime output with controlled provenance | Required technical witness where applicable; trust limits stated |
| E3 | Independently accessible controlled runner/CI result tied to candidate | Independently checkable execution and gate evidence |

Levels describe provenance, not interchangeable certifications. E3 CI is not automatically independent architecture review, and distinct E2 invocation is not cryptographic attestation. Formal IIAC governs its own independence and trust. Use existing controlled producer outside Executor's unilateral edit authority, or independent authorized replay, for acceptance-critical proof. A file written by Executor with two arbitrary UUIDs and a hash is not independent proof. If required provenance cannot be obtained before publication, that managed route is not ready.

Receipt contains or resolves: full SPEC_COMMIT; requirement/gate ID; phase; candidate SHA/tree; producer/runtime and actual invocation; environment profile; command and expected exit/observable result; actual exit/observed result/counts; findings; durable source locator and integrity metadata. For CI, independently resolve repository, workflow/run/job, attempt, actual tested identity and terminal conclusion. Do not confuse PR merge test trees, branch tip, report commit or product commit. Preserve original logs, redact secrets/private data, retain compact required evidence through necessary audit horizon. Documented JUnit retention was 14 days; required long-lived proof needs compliant preservation before expiry. Expired/unreachable evidence is missing, not PASS.

### 8.1 Minimal deterministic validation

Current helper [check_file_exchange.py](../../../../scripts/governance/check_file_exchange.py) is extension point, not proof of target compliance. Target MUST validate SPEC before issue and distinguish legacy contracts by trusted activation history; validate identity and consistency for every report status, retaining raw failure evidence; require exact unique coverage of all applicable R/CP and mandatory phase-specific gates; compare actual results to pinned oracle including deliberately nonzero negative-test exits; reject helper identity/launch failure (reserved exit 125 in current candidate runner) as successful negative witness; reject pending/not-run/unavailable/stale/failed/mismatched evidence for required positive fact; resolve evidence from authorized accessible sources, not merely nonempty text; verify original invocation/provenance and independent execution as required, rather than self-declared IDs; verify entire actual outgoing update, not only reported product_commits; preserve immutable history and correct remote ancestry.

Free text cannot substitute for typed terminal state plus independently retrieved result. Keep compact receipt approach without copying full logs or requiring a third routine report. JSON field names in successor contract must be specified and versioned by RCV-02/03/05; this architecture defines semantics rather than prematurely freezing unimplemented wire schema.

## 9. Safe integration, authorization and concurrency

### 9.1 Publication modes

| Mode | Target behavior |
|---|---|
| REPORT_ONLY | No product mutation; exact pinned baseline; separately authorized single-artifact publication |
| DIRECT_DEVELOPMENT | Owned isolated local task branch/worktree may target origin/development via exact single-ref fast-forward once new route approved and qualified |
| AUTHORIZED_INTEGRATION | Existing specifically approved integration/publisher/PR contract, without changing scope or authority |

Target default is development, not new remote branches or PRs per task. Local task refs are isolation, not different destination. Domain-specific publisher restrictions remain binding. Before target activation obey actual v1.4.2 routes; `git push origin HEAD:development` is not current authority to push product from arbitrary task worktree. Never force-push, disable hooks or use connector/API as alternate route around product controls.

### 9.2 One trusted guard, actual update

Cursor, Codex and canonical Git pre-push delegate to one shared validation semantic. Other adapters admitted only after parity tests. Guard uses trusted released/authorized source independent of candidate-controlled code and validates actual ref update input (remote identity/ref, expected old object ID, proposed new object ID). It checks real ancestry, all outgoing commits and paths including renames/deletions and protected paths, authorized exact write set and route, clean workspace, immutable task identity, applicable gate outcomes and actual independent evidence for final candidate. All outgoing product changes accounted for. A fabricated product_commits list cannot omit a foreign/out-of-scope change. Mode and authority derived from authoritative records, not Executor assertion. Non-fast-forward and foreign workspace writes denied.

Guard enforces lease/fence at finalization and expected-old-ref condition at destination. Git fast-forward rejection protects against racing branch advances; local lease is not a distributed lock or protection against privileged alternative writers. For qualified multi-host profile use shared trusted arbiter or authorized central publisher enforcing ownership. If only single host enforces queue, explicitly limit support. Local hook is not mandatory server-side protection. Guarantee for arbitrary Git/API writer requires authorized remote enforcement or restricted credentials and separate qualification. No such global protection asserted here.

### 9.3 Parallel work, serial finalization

```mermaid
flowchart TB
    AF["AF owned task worktree"] --> Q["Finalization queue"]
    EC["EC owned task worktree"] --> Q
    II["II owned task worktree"] --> Q
    AH["AHE owned task worktree"] --> Q
    Q --> L["Acquire exclusive lease and expected remote head"]
    L --> F["Integrate allowed current baseline; freeze candidate"]
    F --> V["Required exact-candidate final qualification"]
    V --> P["Trusted guarded fast-forward"]
    P --> R["Release lease; reconcile CI separately"]
    P -. "ref race / expired lease" .-> Q
```

Implement independent tasks in parallel in owned local worktrees; one active writer per task and conflicting write sets excluded. Do not require four checkouts of refs/heads/development. Keep main checkout clean/reserved, protect active task data. Serialize final integration, mandatory exact-candidate qualification and publication for integration ref. Use existing suitable lock/queue or smallest approved implementation: durable owner/task/attempt, generation, expiry/heartbeat, bounded wait, recovery after crash and stale-owner fencing. Acquire before final baseline integration/freeze; release after verified success or safe abort. Stale owners cannot publish after lease replacement. Measure wait and requalification costs. Long tests may be pre-run where safe, with necessary final checks repeated on actual integrated candidate. Do not weaken identity to improve throughput.

If remote advances outside lease, reject stale update and reconcile. Rebase or approved linear integration creates new candidate; prior PASS remains evidence about old candidate only. Evidence reuse permitted only by explicit applicable policy and deterministic identity/scope checks, not model assertion that changed paths irrelevant. Obtain required independent verdict for exact published candidate. Later report-only commit does not change earlier product identity.

### 9.4 Failure recovery after publication

| Observed state | Required reaction |
|---|---|
| Mandatory CI PENDING | Acceptance open; consume actual completion event or next authorized invocation; no fake PASS |
| CI CANCELLED/NOT_RUN | Missing required gate; arrange authorized rerun on required identity |
| Task-caused FAIL | Prioritize correction of same functional scope; preserve evidence and link corrective candidate |
| Critical regression | Stop dependent publication; authorized safe forward fix/revert after impact analysis |
| Shared infrastructure FAIL | Assign central owner; avoid duplicative per-domain diagnostic loops |
| Other domain FAIL | Route to responsible owner; do not falsely attribute to current task |
| Unknown FAIL | Diagnose exact cause before further dependent integration |
| Successful CI | Reconcile remaining required evidence and authoritative acceptance |

No destructive remote reset, automatic blind revert or loss of other writers' work. Revert is a new change subject to authority, impact analysis and verification. Historical artifacts immutable. If substantive correction needed after terminal report, use linked authorized successor where necessary; if only later CI arrives, settle same task in canonical acceptance record, not another qualification assignment.

## 10. CI and continuous qualification

Use fast local controls for feedback and required scope-sensitive pre-publication gates for admission, plus mandatory exact-candidate post-publication CI. Local FAST PASS does not imply Governance Fast, EVOL-X B4 or formal certification. Avoid full product CI for pure documentation handoffs: changes to SPEC/REPORT trigger lightweight independent artifact validation in existing workflow or approved equivalent, trusted checker version, actual event range and result. Product checks must not be skipped accidentally by path filters. Non-triggering, cancelled or superseded job cannot be marked PASS. If CI runs against integration merge commit, capture tested identity and apply relevant formal equivalence rule; never assume requested SHA tested.

### 10.1 IIAC and ARCH-FREEZE boundaries

Policy activation and product certification are separate facts. Desired design preserves applicability of valid independently qualified governance policy during authorized product evolution while requiring actual scoped product qualification for every claimed certified candidate. Historical certificates remain bound to audited execution SHA/tree and scope.

At audited baseline IIAC-GOV-1 activation record is evaluated by ACT-N11 against product paths changed since audit_execution_sha; EVOL-X consumes activation verdict. Narrower activation comparison limited to material governance and activation artifacts is a candidate correction, **not approved removal of ACT-N11**. Allowed only after analyzing all consumers and demonstrating stage/candidate qualification retains complete required protection. Re-audit and authorized activation follow actual IIAC protocol (applicable manifest/record schema and two-phase activation). Do not rebind historical audit SHA to current HEAD, weaken expected outcomes to turn tests green, or transfer earlier verdict to changed product.

```mermaid
flowchart TB
    M["Material governance change"] --> P["Policy qualification / Session B as required"]
    P --> A["Authorized policy activation"]
    D["New product candidate"] --> Q["Required independent scoped product qualification"]
    A --> Q
    Q --> C["Candidate-specific certification / acceptance"]
    H["Historical certificate"] --> H1["Valid only for recorded audited scope and identity"]
    D -. "No inherited certificate" .-> H1
```

Respect [MEP-AF2 v2.1 Appendix V6](../qualification/arch_freeze_program/MEP-AF2_v2.1.md) and [SHA ladder](../qualification/ARCH_FREEZE_SHA_LADDER.md): G2 → PT-Q02 → PT-Q03 → RB-2 → FCS, including held-path restrictions from G2 and later M3 obligations. Determine actual ladder state before material changes to scripts, .github, product or IIAC paths. G2/FCS/M3 not established by this architecture. Resolve conflicts with proper owner/decision. End-state activation follows last material governance change, including dispatcher changes if material; interim activation may be necessary for first lawful full acceptance and must be repeated if later changes invalidate it.

Impact review: iiac_activation_gate.py, verify_iiac_policy_activation.py, verify_iiac_role_separation.py, iiac_baseline_promotion.py, pdc_x_wbs.py, evol_x_closure_publication_preflight.py, EVOL_X_AUDITED_SCOPE, policy activation records, formal protocol and applicable AF controls. Retain all negative manipulation and stale-candidate tests. Resolve separate failures (e.g. OD-EVOL-12, blocker descriptions, evidence structure and documentation) rather than assume all historical failures derive from ACT-N11.

## 11. Runtime isolation and portable setup

Common contract independent of vendor; runtime adapters expose actual capability, session launch/resume, owned workspace, exact test execution, evidence extraction and authorized guard invocation. Qualify capability, not product name.

| Capability | Required proof |
|---|---|
| Explicit SPEC access | Fetch/read exact assigned path; exclude broad indexing without making file unreadable |
| Workspace ownership | Own isolated worktree, no foreign stash/reset, correct canonical layout on Windows/Linux |
| Environment | Frozen project lock, own .venv, correct interpreter/import provenance and hooks; approved extras only |
| Independent test runtime | Real separate read/test invocation on candidate, no product write/push, isolated temporary files |
| Publication | Same guard semantics and actual successful/denied controlled push tests |
| Evidence/CI access | Authorized read route for required original receipts and run status; no blanket shell privilege |

Use existing uv.lock and supported Python profile; separate infrastructure provisioning from product dependency changes. Where authorized, existing frozen offline uv sync profile can provision owned workspace dependencies; do not reinterpret historical SPEC prohibiting installation. Resolve uv consistently including approved user-local bin fallback, without altering dependencies or weakening conformance. Handle LF/CRLF consistently, enforce existing 8192-byte L0 budget, run real SSOT adapter generator and verify idempotence. Respect distinct Claude surface pins and verify intentional changes; do not rewrite pins just to pass. Prune expensive filesystem traversal before entering managed worktree directories. Inspect, preserve and reconcile all local work before cleanup; no blanket prune, forced checkout or deletion of unpushed evidence.

## 12. Orchestration, recovery and budget controls

### 12.1 Coordinator algorithm

1. Recover authoritative domain scope, current code, outstanding tasks/reports, CI, actual acceptance and active assignment ownership. Do not rely on prior chat memory.
2. Reconcile matching report and evidence idempotently; keep unmet criteria open. Select most valuable finishable coherent requirement with real authority and publication path.
3. Prefer implementation/defect correction; report-only qualification must unlock named required outcome. Avoid duplicate tasks, unbounded new PARTIAL work and repeated audits of unchanged evidence.
4. Generate five-section SPEC, validate mechanically and semantically, publish through authorized coordination route and verify remote identity.
5. Start exactly one eligible Executor through qualified dispatch, or accurately report manual handoff mode/real capability boundary.
6. On verified report/CI receipt, settle actual facts, assign remaining blockers, update applicable canonical registers only with authority and show ROADMAP PROGRESS. Resume same task or issue next authorized outcome in same available turn.

A real shared blocker has one owner and resume predicate. When preferred task blocked, pursue genuinely useful independent authorized outcome only if it does not accumulate uncontrolled acceptance debt or conflict with active work. Default one active implementation assignment per roadmap. Consolidate material scope/authority escalations; routine approval already covered by standing decisions not repeated.

### 12.2 Dispatcher and actual A5

```mermaid
sequenceDiagram
    participant C as Coordinator
    participant D as Runtime dispatcher
    participant S as Durable assignment state
    participant E as Eligible runtime
    participant G as GitHub
    C->>D: Task key and validated immutable SPEC
    D->>S: Atomically claim task and record attempt
    S-->>D: Lease / existing live owner
    D->>E: Start only if new claim and authorization valid
    E->>G: Publish authorized product and report
    G-->>D: Report/CI event or approved observation
    D->>S: Reconcile persisted evidence and deduplicate
    D->>C: Resume/notify with exact receipt
    C->>D: Next validated assignment
```

First demonstrate chosen host can actually start eligible process, obtain actual result and notify/resume Coordinator. Reuse existing DevOS/CLI infrastructure; if necessary implement only thin transport. No permanent scheduler or background service implied. Configure host, authentication, callback/read permissions, resource policy/storage under separate authority. Bounded approved poll/event mechanism only when permitted by active policy; no uncontrolled polling. If selected Coordinator interface cannot automatically resume, A5 remains unqualified until eligible route exists.

Assignment claims atomic, durable, scoped by repository and task key, unique attempt identity, ownership, expiry, heartbeat or reliable process observation, fencing and restart reconciliation. Do not promise exactly-once invocation in distributed crash scenarios; require idempotent effects, at most one authorized active writer, stale-attempt rejection and duplicate-event tolerance. Preserve unresolved process identity if liveness cannot be proven. Resume from trusted Git/report/CI state rather than replay accepted changes. Pause/cancel stops new assignments and permits safe checkpointing of owned work; never automatically destroy it. Resource limits include maximum parallel writers, wall time, configured tokens/cost where observable, retry policy and operator stop. Quota exhaustion yields explicit open/blocked state, not completion.

### 12.3 Threat and failure boundaries

| Risk | Required mitigation |
|---|---|
| Prompt injection or fabricated SPEC authority | Trusted source resolution, actual approved write-set intersection, semantic Coordinator review |
| Fabricated verifier/CI receipts | Independent producer or replay, exact source retrieval, typed outcome, accessible evidence |
| Candidate modifies approving guard | Trusted released guard, independent bootstrap and authorized activation |
| Stale candidate / duplicate worker | Immutable identity, lease fencing, actual Git update checks |
| Unrestricted API or credential bypass | Explicit managed-route scope; separate server/publisher authority if universal enforcement required |
| Secrets in logs/source | Least privilege, redaction, approved retention, no secrets in tracked artifacts |
| Crash during publish/acceptance | Remote reconciliation before retry, idempotent acceptance, preserve evidence |
| Repeated costly failure | Bounded correction for unchanged cause, central owner, measured cost and safe pause |

## 13. Roadmap progress and effectiveness

Every Coordinator startup, report reconciliation and next-task issuance presents concise ROADMAP PROGRESS, including no-progress iterations: task/iteration, objective, actual before/after numerator/denominator, delta, outstanding blocker/owner, next intended effect and last five iterations. Historical table reconstructible after restart. Derive counts from stable requirement IDs and existing authoritative registers; no invented metrics or duplicate ledger. Count requirement once after retries.

| Layer | Numerator | Denominator |
|---|---|---|
| Implementation | Distinct active-scope requirements with verified actual implementation (not acceptance) | Fixed canonical active-scope requirements |
| Technical acceptance | Distinct requirements with required independent candidate-bound evidence | Same active-scope requirements or explicit technical units |
| Formal closure | Canonical accepted waves/packages/criteria with all required authority | Fixed domain-specific canonical closure universe |

Levels not interchangeable. Formal closure can legitimately stay flat when delivering authorized subrequirement; state why. No percentage if denominator or evidence unknown. UNKNOWN with reason rather than false zero. Record reopenings as negative deltas. Preserve methodology version and explain denominator changes; do not average incompatible domain percentages.

```mermaid
flowchart LR
    I["Implemented requirements"] --> T["Independently accepted technical requirements"]
    T --> F["Formally closed canonical units"]
    I -. "Not a closure" .-> F
```

Illustrative numbers (not live progress): active implementation 12/20 → 14/20 (+2, +10 percentage points); technical acceptance 8/20 → 10/20 (+2, +10 pp); formal closure 2/9 → 2/9 (+0 pp). Show status of each canonical wave and expected conditional effect of next task. Commit, passing suite, report or session alone not delivered requirement.

Track actual cycle time, accepted requirements per hour for comparable work, token/cost per accepted requirement when measured, test repeats, verifier invocations, governance time, queue wait and CI wait, routine mid-task steering, manual handoffs and material decisions separately. No ratio with zero accepted requirements. Use measured timestamps or label estimates/UNKNOWN; no fabricated savings. Target zero routine interventions and after A5 zero manual path handoffs. 80% implementation-oriented share observational goal, not gate. Mandatory quality/security remain; use empirical data to reduce repetition.

### 13.1 Operational efficiency qualification (C03)

Use ordinary product delivery as the qualification workload. Record the first real pilot and the next 20 consecutive product assignments in a declared normal-delivery observation window; include failed, blocked, cancelled and still-open assignments, all retries and supporting infrastructure/qualification work. Declare the cohort and comparison method before observing results, preserve all outcomes, and report unfinished lead times as censored/open rather than discarding them. Count distinct accepted canonical requirements once. Separate end-to-end wall-clock lead time (including CI/queue waits) from active model effort, routine procedural effort and required product testing/independent verification. Track routine steering separately from genuine material decisions and explicitly authorized transitional handoffs. Use existing session/CI/Git/acceptance data; unavailable telemetry is UNKNOWN, not zero. No new telemetry platform is required.

The companion roadmap defines proposed quantitative optimization targets and the evidence required to assess them. Do not claim a speedup or cost reduction without comparable work, consistent measurement boundaries and a positive accepted-output baseline. A zero-output historical baseline cannot yield a percentage productivity improvement. Technical and reliability invariants are mandatory; numeric efficiency targets are provisional until calibrated against measured representative delivery and approved as applicable acceptance thresholds. Unknown or missed targets must be reported honestly, with a specific evidence-based improvement or limitation; they cannot establish demonstrated operational efficiency. Do not postpone lawful product delivery solely to complete this observation window.

## 14. Controlled migration and historical evolution

Control plane must not certify its own change. Keep existing trusted guard in force while developing candidate successor in isolated workspace. Obtain exact approved change scope and authority; test positive and negative paths in disposable controlled repos and real qualified runtimes; obtain independent verdict; publish/activate through previously authorized trusted route. If existing controls block legitimate migration, resolve actual policy decision through owner; never disable guard or bypass. RCV-02–RCV-05 are one integrated compatibility unit; independently testable commits preferred over a single huge commit. Activate coherent contract, adapters and guard together.

```mermaid
flowchart LR
    A["Trusted current release"] --> B["Isolated candidate"]
    B --> C["Regression + independent qualification"]
    C --> D{"Authorized activation?"}
    D -- "No" --> A
    D -- "Yes" --> E["Controlled release"]
    E --> F["Real product pilot"]
    F -- "Specific regression" --> B
    F -- "Evidence passes" --> G["Qualified scope"]
```

Revisions of this document and companion maintained in Git. For each material change record date, revision, rationale, triggering incident/finding, affected invariant and roadmap package, authority source, implementation/activation commits, regression and independent acceptance evidence, compatibility and known limitations. Maintain concise change log; link old revision commits rather than rewrite history. Historical SPEC/REPORT and certification records immutable. Distinguish target design, implementation, deployed configuration and actually qualified support. No claim may be upgraded simply by editing this document.

When debugging a future failure, reproduce from exact observed commit and runtime, compare against invariant IDs, effective protocol and roadmap acceptance tests, classify product defect vs contract defect vs environment/authority vs evidence/CI, assign concrete owner and implement smallest authorized correction. Update architecture only when genuine architectural decision changes; update roadmap evidence/status when implementation changes. Keep prior decisions and negative results accessible.

## 15. Normative invariant register

| ID | Invariant | Recovery owner |
|---|---|---|
| INV-01 | Validated SPEC and canonical authority precede dispatch | RCV-02 |
| INV-02 | No specification grants new permission | RCV-02, RCV-04 |
| INV-03 | Actual baseline and candidate identities exact and immutable in evidence | RCV-02, RCV-03 |
| INV-04 | One active authorized writer per task; no foreign workspace mutation | RCV-01, RCV-04, RCV-10 |
| INV-05 | Complete coherent functionality; correct in-scope failures before success | RCV-07 |
| INV-06 | Independently produced and retrievable evidence for every mandatory oracle | RCV-03 |
| INV-07 | Independent technical verification separate from formal certification | RCV-03, RCV-06 |
| INV-08 | Required pre-publication evidence and entire actual authorized range enforced by trusted guard | RCV-04 |
| INV-09 | Integration serialized at finalization; stale owners/ref races cannot overwrite work | RCV-04, RCV-10 |
| INV-10 | No pending/failed/missing mandatory gate is PASS | RCV-03, RCV-05 |
| INV-11 | Post-publication facts originate from authoritative remote/CI, not self-referential report | RCV-05 |
| INV-12 | Immutable reports and idempotent later acceptance | RCV-05, RCV-08 |
| INV-13 | Policy activation does not imply new product certification; stale certificates rejected | RCV-06 |
| INV-14 | Trusted migration never self-authorizes or self-certifies | RCV-00, RCV-04, RCV-06 |
| INV-15 | Runtime support, independence and A5 empirically demonstrated | RCV-01, RCV-10, RCV-11 |
| INV-16 | Explicit blockers, bounded retries, no destructive recovery or fabricated success | RCV-07, RCV-09 |
| INV-17 | Progress separates implementation, technical acceptance and canonical closure | RCV-08 |
| INV-18 | Accepted value, not procedural volume, drives delivery economics | RCV-08, RCV-11 |
| INV-19 | Business-relevant accepted product behavior is the primary delivery outcome; process expansion requires demonstrated need | RCV-07, RCV-08, RCV-11 |
| INV-20 | Routine deterministic operations are handled by existing infrastructure wherever feasible and authorized; models retain semantic decisions | RCV-01, RCV-02, RCV-03, RCV-04, RCV-05 |
| INV-21 | Task context and routine results are concise, sufficient and actionable; full evidence and true blockers remain accessible | RCV-02, RCV-03, RCV-05, RCV-07, RCV-08 |
| INV-22 | Operational reliability, throughput, lead time and cost are empirically assessed on representative consecutive real work, without selective reporting | RCV-08, RCV-11 |
| INV-23 | Lean-first is a transitional delivery profile, not full target qualification; deferred A5 and four-domain acceptance remain target obligations | RCV-10, RCV-11 |

## 16. Required qualification and operational acceptance

Companion roadmap is authoritative work and test register. Before system ready, demonstrate managed publication guard can deny invalid and admit valid work, actual independent witnesses, safe concurrent isolated tasks, correct post-CI recovery, restart/idempotence, real FAIL-to-correction-to-PASS loop, actual autonomous two-task handoff. Deliver and accept real product capability in each of four roadmaps, with formal closure only when in scope and all authority satisfied. Prove final operating version, including material changes made after pilot. Carry forward only still-valid pilot evidence. Required CI passes; no weakened gate, fake COMPLETE, premature managed publication or routine intervention. Measure overhead empirically. No global protection/runtime support claim beyond qualified profiles.

### 16.1 Separate technical, product and operational qualification (C03–C04)

SDD-Q1 (technical qualification) demonstrates the mandatory contract, evidence, authority, publication and recovery controls, including applicable negative cases. SDD-Q2 (product delivery qualification) demonstrates four accepted real capabilities, one per roadmap, and actual qualified autonomous operation including the A5 obligations of section 3.1. The first accepted capability is an earlier milestone, not proof of Q2. SDD-Q3 (operational efficiency qualification) evaluates the consecutive-task observation described in section 13.1, with the reliability invariants retained and the measured economic outcomes disclosed. These labels are local SDD assessment levels, not replacements for any INTEGRAX G2/G6, IIAC, FRZ or other certification gate. Evidence may be accumulated during normal delivery; do not repeat already valid qualification work merely to satisfy the labels.

The approved [T-IGX-100-A lean-first plan](../../../../governance/tickets/plans/PLAN_T-IGX-100-A.md), D0-1 and D0-3, remains the binding execution authority for that scope and retains its exact approved digest. Its optional W6, manual Operator publication and substituted RCV-11 qualification are transitional limitations, not evidence that the full canonical target is satisfied. Continue the existing authorized implementation and first pilot without restarting or expanding its write set. Retain the current approved publisher and independent review requirements. Completing that plan may establish a useful bounded delivery profile; it cannot establish full A5 or final canonical qualification without the missing evidence. Any additional implementation or change to approved scope, publication rights or acceptance authority requires the appropriate separately approved continuation or addendum. This revision is a target-design clarification; it does not itself grant authority, modify the approved plan, activate a contract or supersede an existing Operator decision.

## 17. Source and decision index

### 17.1 Historical repository evidence

- [Fixed comparison window](https://github.com/jakbuczarnecki/intergrax/compare/7e422dd3974b7879dced381a7f72f488d40a2bf1...e4b5d6f7187878d5fbdf9bdae2922d5468b03ac9).
- [v1.4.2 publication](https://github.com/jakbuczarnecki/intergrax/commit/7e422dd3974b7879dced381a7f72f488d40a2bf1); [independent audit baseline](https://github.com/jakbuczarnecki/intergrax/commit/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3); [II-0004 report publication](https://github.com/jakbuczarnecki/intergrax/commit/e4afbac9693cdf584b4f8a7d098865d57d7d20a5).
- CI: [historical failures](https://github.com/jakbuczarnecki/intergrax/actions/runs/46648709322), [v1.4.1](https://github.com/jakbuczarnecki/intergrax/actions/runs/46693287469), [v1.4.2](https://github.com/jakbuczarnecki/intergrax/actions/runs/46699664720), [II-0004 candidate](https://github.com/jakbuczarnecki/intergrax/actions/runs/46818098802), [AF-0007 baseline](https://github.com/jakbuczarnecki/intergrax/actions/runs/46819635326).
- [EC-0005 false-positive receipt](https://github.com/jakbuczarnecki/intergrax/blob/15f5bef717b1c3f9445c22083b5b42ab1288ba6e/coordination/enterprise-campaign/0005-r11-published-disposition-verification/REPORT.md); [AF-0007 SPEC](https://github.com/jakbuczarnecki/intergrax/blob/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3/coordination/arch-freeze/0007-durable-claim-terminal-safety/SPEC.md); [AHE-0003 SPEC](https://github.com/jakbuczarnecki/intergrax/blob/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3/coordination/adaptive-harness-evolution/0003-accounting-failure-terminal-integrity/SPEC.md).
- [Audited checker](https://github.com/jakbuczarnecki/intergrax/blob/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3/scripts/governance/check_file_exchange.py), [audited Codex adapter](https://github.com/jakbuczarnecki/intergrax/blob/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3/.codex/hooks/igx_codex_guard.py), [audited Cursor guard](https://github.com/jakbuczarnecki/intergrax/blob/2a9d934a92f83fa68462d7893f5cb5e90ac85ff3/scripts/hooks/cursor_development_push.py).
- [IIAC protocol](../qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md), [activation record](../qualification/IIAC_POLICY_ACTIVATION_RECORD.json), [DevOS independent review](../../technical/devos/INDEPENDENT-REVIEW-HANDOFF.md).

### 17.2 Design provenance and limitations

The 2026-12-02 recovery design consolidates earlier repository audit, two supplied independent audits of Master Recovery Roadmap v1.0 (A01-A12 and AUD-01-AUD-12, both APPROVED_WITH_CORRECTIONS), and subsequent independent v2.0 review (APPROVED_WITH_TARGETED_CORRECTIONS; seven corrections K01-K07). Reviewed plan v2.0-R1. Original audits supplied in design conversation and not represented as checked-in audit manifests. A separately shared GPT audit link could not be retrieved in prior consolidation; not cited as examined evidence. Local host findings are reported observations, not independently revalidated by documentation publication.

### 17.3 Architecture decision and revision history

| Revision/date | Decision | Status |
|---|---|---|
| File Exchange 1.3 / 1.4 / 1.4.1 | Establish immutable handoff, role routing and isolated report transport | Historical operational evolution |
| File Exchange 1.4.2 | Candidate identity helper and structural report receipt; gaps documented above | Observed operational baseline |
| Recovery v1.0 | DR-00–DR-08 proposal | Superseded as implementation plan; history retained |
| Recovery v2.0 | RCV-00–RCV-11, shared contract and guard, actual handoff | Target reviewed |
| **2.0-R1 / 2026-12-02** | Accept K01-K07: earlier pilot and A5 feasibility, IIAC/AF dependencies, trusted bootstrap, finalization lease, post-CI recovery, empirical economics | Canonical target accepted by Operator; implementation not qualified |
| **2.0-R2 / 2026-12-02** | C01–C04: product-first interfaces, minimal cognitive overhead, operational efficiency assessment, explicit lean-first transition; INV-19–23 | Target clarification; existing approved execution scope and historical evidence unchanged; new qualification not yet demonstrated |

Future revision entries identify actual authority, source and verification commits. Architecture and roadmap are published together; Git history supplies exact publication identity. No self-referential commit placeholder required.

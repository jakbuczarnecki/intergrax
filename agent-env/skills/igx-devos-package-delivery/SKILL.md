---
name: igx-devos-package-delivery
description: Product-first, batch-first delivery for InterGRAX product packages; an Operator mandate authorizes the work and the ticket is only the minimal traceability record. Use when implementing a product package.
---

# Package delivery (mandate authorizes, ticket traces)

1. Take the goal from the roadmap or task; take execution rules from layer A only (`governance/POLICY-HIERARCHY.md`). Orchestration text in a roadmap is non-binding.
2. Record the package in one traceability record under `governance/tickets/T-IGX-*.md` (`/igx-devos-trace-record`; reuse one that already covers it); stay within its write set and the mandate paths.
3. Every product-path commit includes `Ref: governance/tickets/T-IGX-NNN-L.md`.
4. Before push: `uv run python -m scripts.governance.igx_gov ticket`.
5. Update ticket **Lifecycle state** and **Checkpoint** when closing the package.

## Mandate model (the only route for new packages, T-IGX-177-A)

- A package inside an Operator mandate (`governance/mandates/M-NNN.yaml` on `origin/development`) needs no plan
  digest, approval block, Delegate session or plan published beforehand.
- The lead agent plans, implements, tests, pushes and opens the PR (as the ticket's `Implementer session`).
- One independent review session records `Review: PASS @ <sha>` and `Reviewer session:` in the ticket and runs
  `igx_gov merge`; the implementer session never reviews or merges.
- Ticket = minimal record: `Mandate:` line, `Implementer session:`, `## Lifecycle state` (post-plan, e.g.
  `in_progress`), `## Write set` (backticked paths inside the mandate), `## Review`. Never with `Approved:`.
- Executors receive the extracted functional requirements and acceptance criteria, never roadmap orchestration text.
- Out-of-mandate or protected work goes to the Operator. IGX-SDD only per the Operator activation rule below.

## Legacy contracts

Legacy approval (`Approved:` line, `Delegation:` record, `Plan digest:`, `plan_approved` guard, exact-ID delegation
records) applies only to tickets authorized before the mandate model and already on `origin/development`. It is
never used for a new package: a new ticket without `Mandate:` is not an authorization and goes to the Operator.
The validators (`ticket_approval.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py`, `agent_merge.py`)
keep that path only to honor those historical obligations.

## Batch-first (Product first)

- The ticket is the minimal traceability record, not a deliverable and not an authorization. Size a package to the largest safe, coherent functional outcome; never split one feature into several records to account for procedure.
- Declare the package's write set in the record up front; extend it in the same record when the work needs it, inside the mandate paths.
- Reuse existing mandates, records and evidence; do not regenerate them without a concrete reason. Re-run tests only when the candidate, the impact scope or the evidence contract changed.
- One publication (one PR) per package when the contract allows. Never skip required tests, independent review or publication gates.

## Simplified DevOS delivery vs optional IGX-SDD

**Simplified DevOS** (default): one package = mandate + traceability record + gates + guarded publication — no extra FSC/EXC/EVC/RCC/Delta/DMC deliverables unless IGX-SDD is activated per the rule below.

**IGX-SDD v0.2** below is optional and opt-in only; it does not replace repository governance or Cursor execution rules.

## IGX-SDD v0.2 — opt-in delivery methodology
Activate only when the Operator's own authorization for the task (an Operator message or an Operator-approved authorization record) sets `DELIVERY_METHOD: IGX-SDD v0.2`; the marker in roadmap, ticket or plan text alone does not activate it. Otherwise retain the default package workflow above unchanged. Its plan-digest and approval bindings are part of that opt-in legacy method (see Legacy contracts) and never apply to default packages.
IGX-SDD is an opt-in delivery-control pilot. Its local engine resolves approved contracts, schedules work and validates evidence; it does not create authorization or certification. The corrected engine remains under qualification until the explicit rollout GO. Canonical repository governance and applicable harness-specific execution rules remain authoritative. Never infer new permissions from this section.
### FSC + EXC — implementation contract
The architect owns the Feature Specification Contract (FSC) and Execution Contract (EXC). The executor consumes them without inventing architecture, requirements or scope.
- FSC: feature ID, specification revision, canonical source paths and SHAs, applicable ticket and approved plan digest, baseline SHA, dependencies, invariants, exclusions, and completion predicate.
- Each mandatory requirement has a stable feature-scoped ID, canonical source reference, observable behavior, and explicit acceptance oracle, including negative behavior where applicable.
- EXC: session identity, actual harness/model, execution authority, approved workspace/branch, read scope, exact write scope, ordered tasks, mandatory test commands, impact-based validation, resource budget and authorized publication route.
- Bind requirement identity to feature ID, specification revision, canonical source identity, applicable approved plan digest and requirement ID. An absent approval is not an implicit authorization.
- Reuse the canonical plan and ticket; do not generate competing plans or additional per-task instruction files. Specification or scope changes require existing applicable approval procedures.
- Verify authority, prerequisites and baseline before editing. Execute the authorized batch sequentially; do not stop for routine continuation or invent missing architectural decisions.
### EVC — evidence contract
Return one consolidated execution report with feature/specification identity, actual session and harness, baseline SHA, candidate SHA/tree, publication status and exact residuals.
For each applicable requirement report implementation locator, acceptance witness, actual result (`PASS`, `FAIL`, `BLOCKED`, `NOT_RUN`), evidence locator and tested identity. Tests and evidence must establish the specified behavior rather than merely exist.
Report mandatory gate results separately. Preserve actual commands, exit codes, test counts and failure signatures in existing evidence locations. Report unavailable evidence explicitly; executor PASS never implies independent acceptance.
Evidence reuse requires matching requirement/oracle identity, compatible relevant code and dependencies, configuration, environment, test inputs, provenance and applicable qualification policy. Record original evidence identity, change-impact basis and disposition (`REUSED`, `INVALIDATED`, `REEXECUTED`, `REVALIDATION_REQUIRED`). Uncertain impact requires revalidation. Mandatory reruns cannot be waived by IGX-SDD.
### RCC — requirement convergence contract
The architect or authorized reviewer reconciles requirements against actual implementation and evidence. Keep four dimensions separate: implementation (`NOT_STARTED`, `IMPLEMENTED`, `DEFECT`), evidence (`MISSING`, `VALID`, `INVALIDATED`), requirement acceptance (`PENDING`, `ACCEPTED`, `REJECTED`), and governance (`PENDING`, `PASSED`, `FAILED`, `BLOCKED`).
Bind every verdict to the reviewed candidate identity and applicable authority. Requirement-level acceptance does not constitute G6, IIAC, FRZ certification or ticket closure. Formal independent review remains subject to its existing authorization and separation rules.
Report accepted/total mandatory requirements, findings, invalidated evidence, mandatory gate results, residual IDs and exact next authorized scope. Do not remove, downgrade or silently replace requirements to manufacture completion.
### Delta contract — residual-driven continuation
Reference the original approved specification, previous candidate and latest convergence matrix. Preserve accepted requirements only while their evidence remains valid. Identify retained requirements, affected requirements requiring revalidation, unresolved requirements requiring correction, and blocked dependencies.
Execute the maximal safe authorized residual batch. Reuse valid evidence where permitted; rerun affected and mandatory qualification. Any unapproved scope or plan-digest change requires existing authority. No alternative governance or automatic exception is created.
### DMC — delivery measurement contract
Record a minimal delivery_metrics section in the existing execution report: methodology, experiment ID if applicable, actual harness/model/configuration, baseline and candidate identities, UTC start/end, elapsed seconds, test intervals, recovery intervals, publication intervals, correction rounds, routine Operator interventions, mandatory Operator decisions, actual token accounting when available, measurement sources and unavailable metrics.
Record planning, review and acceptance intervals through their respective responsible roles. Do not double-count overlapping intervals. Never substitute Git commit intervals for active work time, test duration for complete delivery time, or missing values for zero.
Freeze requirement count and acceptance oracles before a measured comparison. Preserve failed, blocked and budget-exhausted trials. No performance claim without comparable evidence.
### Execution and reporting boundaries
Use the existing authorized publication route and ticket lifecycle rules. No bypass, force push, self-approval, unauthorized role change or self-certification. Do not apply Cursor-only publication exceptions to Claude Code or Codex.
Return EVC and DMC together using existing reports and evidence artifacts. RCC and subsequent Delta Contracts belong to the architect or authorized reviewer. Preserve unrelated work and keep reporting proportional to the actual scope.
### Architect — roadmap handoff (R02)
Resolve the domain sources below at a verified `origin/development` SHA, follow their current precedence and acceptance references, then read the applicable ticket, canonical plan at its pinned SHA, and latest independent verdict. The anchors are navigation, not execution authority; if the active register or verdict is missing, report the exact missing source rather than inventing eligibility.

| Domain | Starting read-only sources |
|---|---|
| Arch-Freeze | `docs/project/maintainers/qualification/arch_freeze_program/README.md`, `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`, `docs/project/maintainers/qualification/ARCH_FREEZE_INDEPENDENT_AUDIT_AND_CLOSURE_MATRIX.md` |
| Enterprise Campaign | `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_COMPLETION_PLAN.md`, `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md`, `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/orchestration/EQO_ROADMAP_REMAINING.md` |
| Adaptive Harness Evolution | `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (execution register); follow the bound ticket and independent evidence references; verify the actual authorized integration ref/PR. |
| Integrax Intelligence | `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`, `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` (execution register), `docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_INDEX.md` |

### Legacy roadmap profile (work authorized before the mandate model)

This profile only completes obligations authorized before the mandate model; new packages use the mandate model above.

Read the current operator decisions in `governance/tickets/T-IGX-099-A.md`. **OD-DEVOS-DELIVERY-RESUME-01** supersedes only the R02/R03-only resume cap from **OD-DEVOS-DELIVERY-SIMPLIFICATION-01**; the four named roadmaps (Arch-Freeze, Enterprise Campaign, Integrax Intelligence, Adaptive Harness Evolution) may resume in this simplified profile under existing domain authorizations. Historical simplification and pilot records remain binding history. **OD-DEVOS-DELIVERY-SIMPLIFICATION-01** still supersedes only the extra SDD planning/reporting duties of **OD-SDD-CONTROLLED-FALLBACK-01**. For already-authorized work in this profile, the existing ticket, approved plan (or applicable approved batch), domain roadmap and existing gate/review rules are the contract. The SDD sections above are for expressly authorized live SDD work only; FSC/EXC/EVC/RCC/Delta/DMC are not additional required deliverables in this profile. Preserve all existing required/active enrollments and their publication controls. No new enrollment, activation marker, K6 GO or K7.

**OD-DEVOS-AUTONOMY-01** (standing mandate, ticket record): within existing approvals on those roadmaps, the orchestrator acts on the mandate — prepares technical authorizations, reconciles dependencies, runs gates, publishes, and **organizes** separate certification or audit sessions per IIAC Amendment 01 section 7 — without prompting the Operator for routine consent templates. Each independent certification still requires a **new dedicated session** (R-2/R-3); Cursor `Task` review subagents are tooling only, not G6/IIAC organizational sign-off (`INDEPENDENT-REVIEW-HANDOFF.md`). Material scope, security-policy, digest approval, write-set expansion, and gate exceptions remain Operator-only.

#### Independent sessions — capability-based dispatch

Use an eligible fresh session with its own identity when independent replay or organizational certification is required. The Operator or authorized runtime configuration selects the model and environment; the task contract selects required capabilities, not a model or vendor. Use that environment's existing native session/launch mechanism and adapter instructions. Do not invoke another provider's CLI by default or silently select a different model. If the required capability is unavailable, report the exact blocker.

1. Prepare one scoped handoff under `.tmp/session/<slug>/` only: mandate and traceability record (or the legacy authority of an older ticket), exact candidate SHA/tree, required witnesses, read-only scope, forbidden edits and verdict vocabulary.
2. Launch one fresh independent session, not a resume of the executor. Verify actual read-only product view, shell/test capability where required, writable isolated scratch and unchanged trust/permissions before dispatch. Do not launch duplicate sessions or concurrent test processes. Use a finite runtime budget; on timeout retain actual output and return the precise blocker, without an unbounded retry.
3. Retain the original native result with the actual session/request identities (or the approved equivalent provenance) and required exact candidate-bound evidence. A task-only diff reviewer without shell does not establish independent runtime replay. Never infer PASS from dispatch, a summary or denied tools.
4. Scoped replay is distinct from formal G6/IIAC/FRZ certification and ticket/roadmap closure. Preserve required separate roles, attestations and publication gates. The executor and orchestrator cannot certify their own work. An independent prepublication verdict may establish only its actual scoped witnesses; postpublication CI and formal acceptance are settled separately under the applicable protocol. Never treat red or missing mandatory evidence as PASS.

A short internal review may assist but never replaces the required independent session.

Orchestration (simplified profile): pick one concrete roadmap requirement → prepare the solution → dispatch maximal safe scope → verify → required receipt → issue the next action. One blocked requirement does not end orchestration; use existing authority, resolve dependencies, or choose another ready requirement.

- The assigned Architect/Coordinator owns selection, architecture, acceptance criteria, dependencies and independent review within its permitted role. In File Exchange the eligible top-level agent assigned by the Operator is the Executor. Follow the selected runtime adapter's task-bound role and publication policy; no model identity grants authority. No runtime-specific integration right is inferred. Select one coherent finishable outcome; for blocked work, identify the actual dependency owner and resume predicate before another dispatch. Do not retry unchanged work or open parallel scopes merely to produce activity.
- Give one execution instruction: in explicitly selected File Exchange, publish/verify one SPEC.md per `coordination/README.md` and return its bare path; the receiver fetches/pins and executes it, commissions the mandatory fresh read-only verifier and publishes one REPORT.md. These two files replace inline exchange, not approved plans, authority or gates. Otherwise use the legacy single inline instruction with session, ticket, authority, baseline/plan, outcome, criteria, write scope, tests/gates and publication route. Rename the current session when supported.
- Execute the authorized work, fix in-scope failures, run mandatory checks, commit own changes with the canonical Ref and publish through the existing guarded route. One writer per checkout; do not synchronize a shared environment concurrently. For DIRECT_DEVELOPMENT use normal guarded push; for AUTHORIZED_INTEGRATION use the existing trusted publisher and exact authorized route. No bypass or ad hoc manual-push delegation; where a binding plan reserves publication to the Operator, finish the verified candidate and hand off that exact authorized publication step without expanding rights. No empty commit for a read-only result.
- Report in plain language: intended outcome, actual outcome, code/test/docs changes, test and gate results, commit and verified remote SHA, remaining blocker/owner, elapsed time and interventions. Keep exact commands, exit codes, test counts and evidence locators in a short technical section. Preserve mandatory evidence and freshness rules; local-only artifacts remain unverified remotely. Distinguish implemented, published, independently accepted and formally closed. Unknown values stay unknown.
- The architect verifies the actual GitHub diff, test evidence, authority and publication; accepts only within the assigned role and updates canonical records only through authorized routes. Under **OD-DEVOS-AUTONOMY-01**, dispatch the next authorized outcome or commission a separate review session instead of asking the Operator to copy approval boilerplate. Formal G6/IIAC/FRZ PASS and material operator-only decisions are unchanged. Report roadmap before/after, then issue/resume the next task in the same turn unless paused, complete, in flight or genuinely blocked. Prefer useful authorized alternatives over escalation; do not infer a replacement publication route from a closed PR. Do not self-certify or manufacture closure.
- Use measured command durations, existing process logs and CI timestamps where available. Record actual start/end and corrections/interventions without guessing; do not substitute commit intervals for elapsed execution. Preserve failed attempts. No separate DMC form, telemetry commit, new ledger or engine required for this pilot. Automatic measurement coverage must be verified, not assumed.

### Full SDD engine handoff (only when expressly authorized)

Only for an eligible, expressly authorized live SDD enrollment (not a controlled fallback batch), select the maximal ready authorized scope or report the dependency owner and exact resume condition. Emit exactly four fields for the executor:
`DELIVERY_METHOD: IGX-SDD v0.2`, `SESSION_NAME: …`, `TICKET: governance/tickets/T-IGX-NNN-L.md`, `DELTA_REF: <plan-path>@<40-hex-sha>#<delta>`.
A handoff `DELIVERY_METHOD` marker is valid only downstream of the Operator's authorization that activated IGX-SDD. Do not bind the plan digest to a self-referential commit. A GitHub read-only architect may emit only these fields; the trusted local renderer builds the executable contract.
### Authorized receiver (R02)
Run `uv run python -m scripts.governance.igx_gov sdd preflight --handoff-file <temporary-handoff-file>` with the four fields (or `--handoff` with the complete text). Keep temporary files under `.tmp`; never write a new instruction file into tracked scope. Verify plan digest, approval, write set and test contract before editing. For normal serial execution use `sdd advance --handoff-file <temporary-handoff-file>` to obtain the task; after committing the task's scoped changes, use the same command with `--completed-task <id>`. The engine supplies revision/event keys and executes the bound witnesses before dispatching the next task. A real blocker uses `--blocked-task <id> --blocker-json <owner/reason/resume JSON>`. On the final newly completed task, advance performs at most one required final-tree qualification and reuses only fully verified exact-tree local witnesses; dependency-bound or invalidated witnesses rerun. A failed validation is returned with its exact error; a bare advance does not rerun it. After correcting the condition, explicitly invoke advance --qualify to resume without manually calculating revisions. If policy requires a fresh run of all witnesses, use the explicit qualify --force-rerun command; mandatory test commands and gates remain separate. When the engine returns MANDATORY_GATES_REQUIRED, run the approved gates and authorized publication route. This is not a publication or independent acceptance verdict. Low-level next/record/finish/report remain available for diagnosis and controlled recovery. Plain fields, Polish prose with the same four logical fields, and English prose must resolve to the same contract.


### Executable contract compatibility
The internal `igx.sdd.executable.v2` schema preserves domain-native IDs while the public activation marker remains v0.2. Embed one JSON block under `## SDD executable contract` in the canonical plan before approval. Its fields are `schema`, `identity` (feature_id, feature_revision, session_prefix, branch), `requirements` (ID to source locator `plan#anchor` or `path@full-SHA#anchor` and observable oracle), `tasks` (id, requires, depends_on, owner), `deltas` (named objects containing `tasks` and exact subset `write_set`), `write_set` (exact paths), `test_commands`, `baseline_sha`, `publication_mode`, `authority` (explicit approved role/decision reference), `witness_nodes` (requirement to exact pytest nodes) and optional `external_dependencies`. The plan digest binds all fields. Every requirement must have exactly one task owner and a real witness mapping. The selected delta may never expand to the full plan write set implicitly. Preserve the plan's mandatory test commands and exact scope; do not infer missing bindings from legacy prose. Domain plans without these explicit bindings need an approved amendment or the existing authorized bootstrap route; they are not production-enrollable merely because this parser exists. Do not edit domain records as part of this SDD qualification campaign. Independent authorized domain batches may resume only under the published OD-SDD-CONTROLLED-FALLBACK-01 or later applicable authority; that fallback does not authorize new live SDD enrollments. The earlier v1 K/R parser remains supported. A live Cursor prompt supplies host identity, not the approved plan. No rollout authority follows from parser compatibility or synthetic tests.

Ledger locking uses an OS-released lock with a persistent protocol marker. Stop old SDD processes before switching engine revisions. An empty/unmarked legacy lock is an unresolved ownership condition, not permission to remove it. Preserve its ledger and prove the old writer has stopped before any separately authorized migration.

### Correction CI evidence (T-IGX-099-A only)
The dedicated sdd_correction workflow-dispatch profile qualifies the exact dispatched correction candidate on Windows with the frozen plan's ten-module pytest contract and the strict Ref, approval, lifecycle and adapter gates. It does not replace local mandatory DevOS gates, independent acceptance, real Cursor pilot evidence or domain witness evidence. Recover the retained artifact through sdd ci-read with independently pinned candidate/base, repository, run ID, attempt and expected passing-node count; it verifies GitHub run/job/upload metadata, archive digest and manifest and restores the verified archive under .tmp/ci/sdd-recovered. Missing, expired or mismatched evidence remains unverified. Never treat a CI correction artifact as an EVC/DMC record of a live session. No rollout authority follows from this profile.

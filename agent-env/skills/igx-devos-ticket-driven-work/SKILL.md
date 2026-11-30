---
name: igx-devos-ticket-driven-work
description: Ticket-first delivery for InterGRAX product batches. Use when implementing changes under governance/tickets/.
---

# Ticket-driven work

1. Open the active ticket under `governance/tickets/T-IGX-*.md`.
2. Stay within **Scope**; honor **Out of scope**.
3. Every product-path commit includes `Ref: governance/tickets/T-IGX-NNN-L.md`.
4. Before push: `uv run python -m scripts.governance.igx_gov ticket`.
5. Update ticket **Lifecycle state** and **Checkpoint** when closing a batch.
## IGX-SDD v0.2 — opt-in delivery methodology
Activate only when the authorized task explicitly contains `DELIVERY_METHOD: IGX-SDD v0.2`. Otherwise retain the existing ticket-driven workflow unchanged.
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
### ChatGPT architect — roadmap handoff (R02)
Resolve the domain sources below at a verified `origin/development` SHA, follow their current precedence and acceptance references, then read the applicable ticket, canonical plan at its pinned SHA, and latest independent verdict. The anchors are navigation, not execution authority; if the active register or verdict is missing, report the exact missing source rather than inventing eligibility.

| Domain | Starting read-only sources |
|---|---|
| Arch-Freeze | `docs/project/maintainers/qualification/arch_freeze_program/README.md`, `docs/project/maintainers/qualification/arch_freeze_program/RW_PLAN.md`, `docs/project/maintainers/qualification/ARCH_FREEZE_INDEPENDENT_AUDIT_AND_CLOSURE_MATRIX.md` |
| Enterprise Campaign | `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_COMPLETION_PLAN.md`, `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/EQO_MASTER_CLOSURE_MATRIX.md`, `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/orchestration/EQO_ROADMAP_REMAINING.md` |
| Adaptive Harness Evolution | `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` (execution register); follow the bound ticket and independent evidence references; verify the actual authorized integration ref/PR. |
| Integrax Intelligence | `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`, `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md` (execution register), `docs/project/maintainers/qualification/intelligence_x/INTELLIGENCE_X_INDEX.md` |

Select the maximal ready authorized scope or report the dependency owner and exact resume condition. Emit exactly four fields for the executor:
`DELIVERY_METHOD: IGX-SDD v0.2`, `SESSION_NAME: …`, `TICKET: governance/tickets/T-IGX-NNN-L.md`, `DELTA_REF: <plan-path>@<40-hex-sha>#<delta>`.
Do not bind the plan digest to a self-referential commit. A GitHub read-only architect may emit only these fields; the trusted local renderer builds the executable contract.
### Cursor Composer — receiver (R02)
Run `uv run python -m scripts.governance.igx_gov sdd preflight --handoff-file <temporary-handoff-file>` with the four fields (or `--handoff` with the complete text). Keep temporary files under `.tmp`; never write a new instruction file into tracked scope. Verify plan digest, approval, write set and test contract before editing. For normal serial execution use `sdd advance --handoff-file <temporary-handoff-file>` to obtain the task; after committing the task's scoped changes, use the same command with `--completed-task <id>`. The engine supplies revision/event keys and executes the bound witnesses before dispatching the next task. A real blocker uses `--blocked-task <id> --blocker-json <owner/reason/resume JSON>`. On the final newly completed task, advance performs at most one required final-tree qualification and reuses only fully verified exact-tree local witnesses; dependency-bound or invalidated witnesses rerun. A failed validation is returned with its exact error; a bare advance does not rerun it. After correcting the condition, explicitly invoke advance --qualify to resume without manually calculating revisions. If policy requires a fresh run of all witnesses, use the explicit qualify --force-rerun command; mandatory test commands and gates remain separate. When the engine returns MANDATORY_GATES_REQUIRED, run the approved gates and authorized publication route. This is not a publication or independent acceptance verdict. Low-level next/record/finish/report remain available for diagnosis and controlled recovery. Plain fields, Polish prose with the same four logical fields, and English prose must resolve to the same contract.


### Executable contract compatibility
The internal `igx.sdd.executable.v2` schema preserves domain-native IDs while the public activation marker remains v0.2. Embed one JSON block under `## SDD executable contract` in the canonical plan before approval. Its fields are `schema`, `identity` (feature_id, feature_revision, session_prefix, branch), `requirements` (ID to source locator `plan#anchor` or `path@full-SHA#anchor` and observable oracle), `tasks` (id, requires, depends_on, owner), `deltas` (named objects containing `tasks` and exact subset `write_set`), `write_set` (exact paths), `test_commands`, `baseline_sha`, `publication_mode`, `authority` (explicit approved role/decision reference), `witness_nodes` (requirement to exact pytest nodes) and optional `external_dependencies`. The plan digest binds all fields. Every requirement must have exactly one task owner and a real witness mapping. The selected delta may never expand to the full plan write set implicitly. Preserve the plan's mandatory test commands and exact scope; do not infer missing bindings from legacy prose. Domain plans without these explicit bindings need an approved amendment or the existing authorized bootstrap route; they are not production-enrollable merely because this parser exists. Do not edit the four suspended domain records in this campaign. The earlier v1 K/R parser remains supported. A live Cursor prompt supplies host identity, not the approved plan. No rollout authority follows from parser compatibility or synthetic tests.

Ledger locking uses an OS-released lock with a persistent protocol marker. Stop old SDD processes before switching engine revisions. An empty/unmarked legacy lock is an unresolved ownership condition, not permission to remove it. Preserve its ledger and prove the old writer has stopped before any separately authorized migration.

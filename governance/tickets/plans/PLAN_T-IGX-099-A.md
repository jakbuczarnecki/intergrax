# T-IGX-099-A | IGX-SDD delivery and qualification

Baseline: 530e8b365114e950757a2e50a4e0200c95f4cfa3 on development.
Owner: Delivery DevOS. Executor: one top-level Cursor Composer on Windows. Architecture, independent acceptance and final measurement verdict belong to the orchestrating auditor. Apply existing formal G6/IIAC separation wherever required.
Public activation: DELIVERY_METHOD: IGX-SDD v0.2. Preserve existing routing until explicit pilot enrollment. Four domain roadmaps are suspended until qualification GO.

## Execution order and publication

K0 publishes this plan and ticket. The competent authority binds approval to its digest before K1. K1 through K5 are one sequential functional batch. Continue independent authorized tasks after a local blocker. Use DIRECT_DEVELOPMENT for this ticket with normal Git, CI and governance gates. Each dispatched batch containing changes ends with a scoped English commit, one canonical Ref trailer, guarded push to origin development, remote verification and inline EVC/DMC. No empty commits. A qualified draft is a separate publication state. The auditor checks the remote candidate and CI before issuing the next instruction. K6 empirical trial and K7 rollout have their own entry predicates.

## Exact write set

governance/tickets/T-IGX-099-A.md
governance/tickets/plans/PLAN_T-IGX-099-A.md
agent-env/skills/igx-devos-ticket-driven-work/SKILL.md
agent-env/rules/igx-cursor-direct-execution.md
.cursor/rules/igx-cursor-direct-execution.mdc
docs/project/technical/devos/README.md
scripts/governance/igx_gov/cli.py
scripts/governance/igx_gov/ticket.py
scripts/governance/igx_gov/sdd.py
scripts/governance/igx_gov/sdd_evidence.py
scripts/hooks/cursor_development_push.py
scripts/cursor/igx_publish_candidate.py
.cursor/hooks.json
scripts/hooks/igx_sdd_cursor_stop.py
.github/workflows/unit-tests.yml
tests/unit/governance/test_sdd_delivery.py
tests/unit/governance/test_sdd_evidence.py
tests/unit/governance/test_sdd_cursor_stop.py
tests/unit/governance/test_cursor_candidate_publication.py
tests/unit/governance/test_cursor_development_push.py
tests/unit/governance/test_cursor_native_orchestration.py
tests/unit/governance/test_claude_surface_unchanged.py
tests/unit/governance/test_subagent_guard.py

K0 write set: the first two paths only. The generated adapter must match canonical sync output. Existing domain records, approval machinery, trusted policy pins, other harnesses and real domain candidates are read-only.

## Frozen requirements and acceptance

R01 / K1. Add opt-in igx_gov sdd preflight with immutable feature, revision, ticket, plan digest, baseline, delta, scoped requirement ID and observable oracle. Resolve actual role authority, an applicable annex, exact workspace, branch, publication route, commands, write set and evidence prerequisites. Reject duplicate IDs, unbound requirements, changed oracle, invalid scope, stale approval and dependency cycles before editing. Check applicable baseline evidence proportionately. Distinguish prerequisites to editing from prerequisites to publication.
R02 / K1. Provide one architect startup instruction in the canonical ticket-driven skill for all four roadmaps. Fresh ChatGPT reads the pinned procedure, domain delivery register, ticket, plan and last independent verdict. It selects the maximal ready authorized scope or reports dependency owner and exact resume condition. Its handoff fields are DELIVERY_METHOD, SESSION_NAME, TICKET and DELTA_REF (path@full-SHA#delta). Binding the plan must avoid a self-referential digest or commit. A GitHub-read-only architect can emit the four fields. The trusted local renderer resolves the executable contract. Bare fields, Polish prose and English prose must resolve to the same contract and commands. Missing/conflicting fields, stale authority or a different domain cannot authorize edits. Preserve user cancellation.
R03 / K2. Implement next, record and finish over one session-owned ledger keyed by repository, worktree, ticket, delta and session. Atomic state replacement, lock, expected revision and idempotent event keys. Account for every task. With independent C and A preceding B, success of A makes B ready, blocked A allows C. Finish returns CONTINUE with a concrete ready task. Select authorized critical-path work and break ties by plan order then stable ID. Include every compatible ready task within budget, run serially.
R04 / K2. Fingerprint residual, relevant inputs, authority, dependency evidence, conditions and last attempt. Unrelated HEAD movement must not trigger repeated diagnosis. No dispatch, rerun or empty commit for an unchanged blocker with no executable work. Allow one ordinary recovery attempt and one additional attempt on changed conditions. Deduplicate blockers through existing semantic-owner tickets and derived consumer views. Qualified owner evidence unlocks only eligible consumers. Unowned or cyclic dependencies yield named residuals.
R05 / K3. Validate staged owner paths and every incremental commit, including renames, deletions and reverted unauthorized paths. Preserve foreign staged and unstaged changes. Distinguish EXISTING from TO_CREATE tests. An authorized planned test must be written before collection is assessed. Missing collection after creation fails. Reject evidence for a different requirement, oracle, fixture, dependency, environment or candidate tree. Require an actual command, node, exit, result, immutable identity and accessible evidence digest. Mandatory reruns override reuse.
R06 / K3. Preserve the separate implementation, evidence, independent acceptance and governance axes. Reject an EC04 collector witness relabelled as P2C, historical RED counted as acceptance, aggregate ADAS PASS substituted for R01–R18 and identical exit codes substituted for failure-cause equivalence. Independent review must reject R6 tests doing manual cleanup before observing automatic release, skipping the lifespan cycle or losing the second-writer denial. Exercise positive and negative fixtures. AF landing needs owner record, reviewed bindings, generator output, validation and remote publication. Count named populations.
R07 / K4. Bind normal ticket, direct push preflight and candidate publisher to the same enrolled contract. Detect enrollment through the ticket even if a later command omits the marker. Use existing trusted publisher and schema 1/2, Windows uv visibility and mandatory Git/CI gates. For direct development verify remote SHA or ancestry plus owner blobs if tip advanced. For drafts verify authorized ref, PR and exact candidate. Check accessible raw evidence and appropriate CI before claiming review readiness. A failure after push must resume by reading remote first.
R08 / K4. Register a narrow Cursor stop adapter for active, matching SDD sessions only. On natural early stop issue bounded continuation for the next eligible task. Respect cancellation, error, interruption and no-progress budget. No plan leakage across concurrent clients. Non-enrolled work and other harnesses keep their behavior. Update the three existing no-stop assertions to check exactly this opt-in behavior and the original guarantees. Test a real Cursor client with loaded hooks and report the actual session identity.
R09 / K5. Generate compact inline EVC and DMC for success, failed, blocked, interrupted and budget-exhausted trials. Persist verified outcomes before retrying side effects. Rebuild from authorized CI evidence after checkout loss, replay only missing work. Record UTC interval, monotonic duration for commands, planning, implementation, validation, recovery, publication, acceptance, wait, union of overlapping intervals, unclassified time, actions by operator, available token accounting and provenance. Missing metrics are UNAVAILABLE. Crash recovery must not invent end times. Keep temp files under .tmp. Bind required durable evidence to an authorized CI artifact, digest, candidate and independently readable locator. Verify actual upload, retention and applicable CI trigger, including docs-only cases.
R10 / K6. Independently qualify the twelve functional scenario families: fresh architect handoff, dependency continuation, zero progress, EC oracle integrity, atomic AF landing, AHE scope and signatures, planned tests and reuse, direct and candidate publication, interruption and stale concurrent writes, real Cursor behavior, shared dependency ownership, and approval/role separation. Report every result. An unreachable candidate, untrusted hook or missing evidence leaves its case open. Do not mutate PR #815 or any suspended roadmap.
R11 / K6. Run the paired pilot below and publish real independently auditable results. No performance claim based on self-tests.
R12 / K7. Only after GO enable one approved profile, keep the public v0.2 marker and teach each existing ChatGPT session to resolve its domain register through the common architect instruction. Verify effective profile, digest and eligible or blocked outcome in all four sessions. On rollback preserve evidence and unfinished ledgers and restore the prior profile by an authorized change.

## Test contract

Use Windows, uv, serial runs and risk-scoped validation. Derive acceptance from unchanged observable behavior. Include tests of repeated finish, interruption after tests/commit/push, failed upload, stale events, unauthorized edits, rejected self-acceptance, positive control and default non-SDD compatibility.
- uv run python scripts/governance/verify_plan_approval.py governance/tickets/T-IGX-099-A.md --plan governance/tickets/plans/PLAN_T-IGX-099-A.md (after approval)
- uv run python scripts/governance/verify_ticket_lifecycle.py governance/tickets/T-IGX-099-A.md --plan governance/tickets/plans/PLAN_T-IGX-099-A.md
- uv run python scripts/governance/sync_agent_env.py --check
- uv run --no-sync pytest -q tests/unit/governance/test_sdd_delivery.py tests/unit/governance/test_sdd_evidence.py tests/unit/governance/test_sdd_cursor_stop.py tests/unit/governance/test_cursor_candidate_publication.py tests/unit/governance/test_cursor_development_push.py tests/unit/governance/test_cursor_integration_guard.py tests/unit/governance/test_cursor_native_orchestration.py tests/unit/governance/test_claude_surface_unchanged.py tests/unit/governance/test_subagent_guard.py tests/unit/governance/test_agent_env_sync.py
- uv run python -m scripts.governance.igx_gov ticket
K0 is a two-document preparation step. Check normalized digest, valid plan_pending ticket and strict ticket grammar, scoped diff and applicable governance before push. Do not treat pending personal approval as a passing approved-plan gate.

## Controlled comparison and decision

Before starting either arm preregister six implementation pairs and two blocked pairs, scopes, fixtures, frozen requirements and negative oracles, time and retry budgets, acceptance rights and authorized publication targets. Cover the four domain profiles independently of their live roadmaps. Counterbalance AB/BA and twin task assignments, retain all started trials, blind the reviewer where feasible. Same actual Composer model/build, settings, tools, Windows/uv/lock, cache, hardware, human availability and qualification. A runs baseline procedural v0.2 with external timing only. B runs the corrected profile. Use isolated matched repository states. Record real developer push of the correction/canary and real authorized integration witness separately from simulated transports. Never relax gates or duplicate live domain changes to obtain a metric.
Primary metric = total newly independently accepted requirements / total end-to-end hours across all started trials per arm, including failures, blocked attempts and timeouts. Count from first planning to independent verdict or terminal block. Record paired throughput, absolute counts, audit/recovery cost, first-pass acceptance, completion of eligible work, interventions and evidence availability. Preserve all data on model changes or missing measurements, replace a non-comparable pair under the frozen rule only.
GO requires every mandatory quality scenario, zero false acceptance/landing or unauthorized scope, 100% EVC/DMC dispositions, zero routine manual push substitutions on a healthy route, at least 20% greater aggregate accepted requirements/hour and B ahead in at least five of six implementation pairs, with no lower total accepted count or quality regression. Both blocked pairs must avoid repeat work and retain true residuals. Where A throughput is zero report absolute improvement, require positive B and five of six wins under the same budget. Inconclusive measurement or unavailable evidence gives HOLD. False PASS, unsafe publication or quality regression gives NO-GO. Report the observed outcome even if unfavorable.

## Rollout anchors

AF: resolve owner/bindings/12 OP-B and named denominator. EC: preserve frozen 20 IDs and R02/R03/R6 oracles. AHE: distinguish local 4cb2ce92d, observed PR #815 head e8fac6e and actual remote at resume. Intelligence: W0 4/6 at audit, check current 079-E/F, Foundation and domain decisions. A properly blocked session has a successful preflight diagnosis but zero new accepted functionality. Inspect the first eligible delivery in each domain after release. Final session acceptance requires independently inspected implementation, remote delivery, measurement verdict and proven activation.

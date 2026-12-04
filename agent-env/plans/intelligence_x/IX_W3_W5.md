# INTELLIGENCE-X W3-W5 (planning, collaboration, tools/context/resources) — launch-ready package plans

Status: DRAFT orchestration aid; MP wins on conflict. Approves nothing, opens no gate, adds no scope. Planning only (2026-12-04).

Abbreviations. `MP` = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md`; `REG` = `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md`; `HUB` = `agent-env/plans/INTELLIGENCE_X_EXECUTION_PLAN.md`; `ROLE` = `governance/agent-control-plane/role_registry.yaml`; `FX` = `coordination/README.md`. Cites are `FILE:line`, read against the current files. For package P with heading line H the MP fields sit at: objective H+4, architecture refs H+6, owner H+8, supporting owners/mechanisms H+10, dependencies H+12, implementation scope H+16, exclusions H+18, outputs H+20, acceptance H+22, positive H+24, negative H+26, rollback H+32, evidence H+34, atomic obligations H+36, closure H+38, W1 refinement H+40 (verified for W3-01..W5-07; exceptions noted per package).

`V-CMDS` (one `uv` per step, never parallel): `uv run python scripts/governance/plan_digest.py <plan>`; `uv run python scripts/governance/verify_plan_approval.py`; `uv run python scripts/governance/verify_ticket_lifecycle.py`; `uv run python -m scripts.governance.igx_gov ticket`.

**Hub defaults DEC-22..DEC-29 (HUB section 8) supersede any contrary wording in this file:** DEC-22 package acceptance = Operator after independent audit; DEC-23 gate/ENV records under `docs/project/maintainers/qualification/intelligence_x/gates/`; DEC-24 W1 ticket-only, W2+ product paths need a SPEC with independent-pass:pre; DEC-25 G6 or `independent-quality-auditor` (fresh session) required for T-IGX-129-A and every T-IGX-130-*; DEC-26 130-F = Operator decision record, W9-08 publishes the gate record and completes AC-14; DEC-27 MP section 8 rows govern AC attribution; DEC-28 GATE-II-ENTERPRISE uses W8-side AC-10 evidence, W9-04 completes AC-10; DEC-29 live calls only via existing configured providers, budget in the ticket. Where a package below says "proper authority", "UNKNOWN" record path or "see Open items" for these topics, the matching default applies.

`COMMON-W2PLUS` (applies to all 20 packages, stated once to keep bullets short; each package still repeats what is package-specific):
- Package acceptance needs its own prerequisites accepted with actual evidence and "proper authority" (identity unnamed, MP:156); wave exit is not an input to a package (MP:156, closure field H+38). No gate replaces ticket approval (MP:156).
- Hard precondition of every `Approved:` line: the W1-07 refinement record for the package is accepted (HUB section 8 DEC-13). Before it, any plan here is scoping only. W1-07 binds owner paths, reuse disposition, prerequisites, write-set, tests, thresholds, approval route and rollback (MP:H+40; MP:220).
- Upstream state at 2026-12-04: no ticket T-IGX-122..130 exists (glob of `governance/tickets` found none); all GATE-II-* NOT_REACHED (REG:22-27); REG rows II-W3-01..II-W5-07 are "Pending W1 / Open" (REG:66-85). Ready now: NO for all 20 packages.
- Held-out discipline (MP:3364): W2-W8 use only development, tuning and wave populations; no final W9 tasks, answers, oracle details or task-level outcomes in implementer context. W1-05 binds custody (DEC-18); W1-07 locks manifests before judged implementation.
- Environment freeze (core rules, Environment C10/C15): no Docker migration, new vendor integrations or production configuration; any need is an Operator decision, escalate.
- Executable only inside an approved worktree `<parent>/_wt/intergrax/<slug>` (`/igx-worktree`); one active implementation SPEC per roadmap (FX:16); orchestrator never commits (ROLE:26); implementer commits only on its worktree branch with `Ref: governance/tickets/<ticket>.md` (ROLE:42); push, PR, merge are human.
- Role chain: `orchestrator` scaffolds ticket and FX SPEC (Coordinator mapping per DEC-17) -> `igx-architect` writes plan + digest -> Operator `Approved:` line (CONDITIONAL is not Approved) -> `igx-implementer` -> `igx-reviewer` (read-only, not G6, ROLE:51-55) -> `independent-quality-auditor` in a fresh session (ROLE:64-69, `declares_g6_pass: false`) -> acceptance by proper authority -> human push/PR/merge. G6 is not referenced in the W3-W5 package blocks (MP:1020-1858); applicability per package UNKNOWN (DEC-10).
- Standard escalation triggers (core rules, Autonomy): unplanned architecture; scope, cost or reversibility decision; plan/rules/code contradiction; forbidden action; missing access. Escalate in one batched message; never ask whether to continue.

---

## W3 - Planning (6 packages)

- Entry: `ENTRY-W3` = EXIT-W2 (MP:148, MP:1058, MP:3433). Decision ticket: none; W3 entry is a wave exit, not a GATE-II-* record. The EXIT-W2 recording form is UNKNOWN (only EXIT-W9 has a named owner, MP:3419, DEC-09); recommendation (UNVERIFIED): record it as a checkpoint in the W2-06 ticket per the exit-evidence template W1-07 defines (DEC-15). Upstream decision tickets: T-IGX-129-A (ENV-QUALIFIED), T-IGX-130-B (GATE-II-ARCH).
- Exit node: `EXIT-W3` = W3-01..06 (MP:3434). Feeds ENTRY-W4 (MP:3435) and GATE-II-CORE (MP:3449); produced-by row II-W3-06 (MP:3234).
- Wave-level preconditions: EXIT-W2 accepted (all of W2-01..06, MP:3432); W3-01 explicit dep W2-01..06 (MP:1032). W3-03..06 have no direct W2 package edge; the wave entry covers it (HUB W3). W1 must have documented the Foundation availability for W3: "Existing NexusPlan/version and cognition carriers, validation and lifecycle for plan revisions" (MP:85); an absent mandatory prerequisite blocks the package (MP:80). Wave outcome (MP:46): dynamic decomposition, dependency validation, plan repair, preservation of valid work, cross-plane cognition, stagnation detection, measured planning overhead; invalid plans are not executed; a wrong assumption can be repaired on held-out tasks.
- Execution order (serial; one active SPEC, one uv/pytest at a time): W3-01 -> W3-02 -> W3-03 -> W3-04 -> W3-05 -> W3-06. Rationale: MP:3462 puts W3-01->02->03->04 on the structural path and W3-04 unlocks W4-07 (MP:1536) and W6-04 (MP:1998); W3-05 needs only W3-01 and W3-06 needs only W3-02, so either may move earlier without breaking an edge (logical lanes: 02, 05, 06 after 01; 03 after 02; 04 after 03).
- Wave exit evidence checklist (templates and thresholds UNKNOWN until W1-07, DEC-15): (a) six package acceptance records with raw evidence per package field H+34; (b) II-AC-03 evidence set W3-01..04 (MP:3240) and the W3-06 contribution to II-AC-07 (MP:3244); (c) wave-held-out disjointness proof for W3-03 (MP:1124, MP:3364); (d) atomic obligations closed at the W3 implementation level: II-OPR-06.02, 05.03, 06.03, 05.02, 03.04, 06.13 (qualification packages named per package below); (e) integrated wave evidence per the W1-07 template; (f) REG rows updated only through an approved ticket scope (HUB section 4 step 10).

### II-W3-01 — Improve Nexus plan generation (MP:1020)

- Ticket / plan file / worktree slug: T-IGX-122-A (reservation; re-check free at scaffold) / `governance/tickets/plans/PLAN_T-IGX-122-A.md` / `ii-w3-01`.
- Entry checks: ENTRY-W3 open (EXIT-W2). Explicit deps W2-01, W2-02, W2-03, W2-04, W2-05, W2-06 accepted with evidence (MP:1032). Extra: W1-07 record accepted (DEC-13); sealed baseline task types and plan-quality baseline exist from W1-05/W1-06 (the objective names "sealed baseline task types", MP:1024; the baseline artifact itself is UNVERIFIED until W1); W1 verified existing NexusPlan/validators, typed cognition and the W2 slice (MP:1034).
- Objective: Improve existing Nexus plan proposals on sealed baseline task types (MP:1024), using eligible capabilities, dependencies, expected evidence and bounded resource estimates (MP:1036).
- Deliverables / evidence (MP:1040, MP:1054): matched plan-quality trials, proposed/accepted plan records, latency and fallback counts; plus exact reviewed source/candidate identity, actual review or test procedure, result and limitations.
- Acceptance criteria: 1. Measurable improvement on baseline plan cases (MP:1042); threshold UNKNOWN until W1-07. 2. Positive: plan correctness improves without losing criteria, permissions or budget compliance (MP:1044). 3. Negative: reject unqualified capability, invalid graph and claiming improvement from easy tasks only (MP:1046). 4. Closure: prerequisites accepted, evidence reviewed by proper authority, wave exit gate not an input (MP:1058).
- Traceability: refs II-02, II-OPR-02, II-AC-03; final acceptance II-AC-03 (MP:1026); MP:3127 (II-02 row), MP:3176, MP:3240 (II-AC-03); II-OPR-02 and II-OPR-05/06 membership: II-OPR-02 only (MP:3151). Atomic: none direct ("No direct II-OPR sub-obligation", MP:1056).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, from MP:1030): Cognition, NexusPlan validators and routing.
- Verification: V-CMDS; test command bound by W1-07 (UNKNOWN until accepted). Independence: `igx-reviewer` diff review; `independent-quality-auditor` fresh session; matched trials judged against the W1-locked baseline, not by the implementer; external party none named.
- Agents and authority: `igx-implementer` (worktree `ii-w3-01`); `igx-reviewer`; `independent-quality-auditor`; Operator approves the plan digest; acceptance by proper authority (unnamed, MP:156); gate opening: none (Operator opens only GATE-II-*, T-IGX-079-G DEC-01).
- Exclusions (MP:1038): no competing owner/runtime, unauthorized side effect, unapproved frozen-contract change or premature certification. Rollback (MP:1052): planner drift may degrade reliable deterministic cases; retain previous qualified strategy. Escalation triggers: standard set; improvement shown only on easy tasks; baseline absent or not sealed; deterministic case regresses. Lane: first, alone (HUB W3).

### II-W3-02 — Iterative plan validation and repair (MP:1062)

- Ticket / plan file / worktree slug: T-IGX-122-B / `governance/tickets/plans/PLAN_T-IGX-122-B.md` / `ii-w3-02`.
- Entry checks: ENTRY-W3 open. Explicit dep W3-01 accepted (MP:1074). Extra: W1-07 record accepted (DEC-13); validators and Execution admission paths verified by W1 (MP:1076).
- Objective: Perform bounded repair of invalid structured plans and choose configured valid fallback or explicit stop (MP:1066, MP:1078).
- Deliverables / evidence (MP:1082, MP:1096): invalid-plan fixtures, repair attempt history, validation and fallback verdicts; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Invalid plan rejected; bounded repair and valid fallback behavior (MP:1084). 2. Positive: recoverable malformed plan becomes valid before admission within limits (MP:1086). 3. Negative: reject executing an invalid plan, weakening validation, unlimited repair loops (MP:1088). 4. Atomic II-OPR-06.02 oracle: inject invalid plan; detect by validation rejecting shape, cycle, dependency or evidence rules; recover by bounded repair, valid configured fallback or typed stop; stop when repair budget is exhausted; reject executing the invalid graph or weakening the validator; evidence: rejection reason and proposal identity (MP:3328).
- Traceability: refs II-02, II-OPR-02, II-OPR-06, II-AC-03; final acceptance II-AC-03, II-AC-07 (MP:1068); II-02 row MP:3127; II-AC-03 MP:3240; atomic II-OPR-06.02 (MP:1098; implementation here, qualification II-W9-03, MP:3328); II-OPR-06 row MP:3155.
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1072): Cognition validators and Execution admission.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; II-OPR-06 rows also require W6-01 classification and W6-02 recovery ownership checks (MP:3264) at later qualification, not here.
- Agents and authority: as W3-01.
- Exclusions (MP:1080): as W3-01 common text. Rollback (MP:1094): repair may hide invalid semantics; revert repair strategy and keep validator strict. Escalation triggers: standard set; any change that relaxes an existing validator; repair loop without a numeric bound (bound is a W1-07 threshold, UNKNOWN). Lane: after W3-01; then with 03, 05, 06 (HUB W3).

### II-W3-03 — Dynamic decomposition (MP:1104)

- Ticket / plan file / worktree slug: T-IGX-122-C / `governance/tickets/plans/PLAN_T-IGX-122-C.md` / `ii-w3-03`.
- Entry checks: ENTRY-W3 open. Explicit dep W3-02 accepted (MP:1116). Extra: W1-07 record accepted (DEC-13); W1-05 four-population manifests and custody sealed, W1-07 locked them (MP:3364; DEC-18); a wave-qualification population exists and is disjoint from the final W9 population; an independent rubric owner is named in the ticket before `Approved:` (MP:1124; DEC-10; identity UNKNOWN).
- Objective: Decompose unseen objectives into capability-oriented steps, inputs, outputs, dependencies and evidence without a complete manual graph (MP:1108, MP:1120).
- Deliverables / evidence (MP:1124, MP:1138): wave-held-out decomposition proposals disjoint from the final W9 population, independent rubric and dependency validation; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Unseen goal decomposed without complete manual graph (MP:1126). 2. Positive: novel goal covers all required work and valid order with reasonable resource estimates (MP:1128). 3. Negative: reject missing criterion, invented capability, cyclic dependency or unjustified decomposition; reject final W9 population exposure or equivalent task reuse (MP:1130). 4. Use wave qualification only under MP section 9; verify disjointness and no final reveal (MP:1132). 5. A leak or overlap invalidates affected evidence: preserve the failure, stop the claim, require an independently re-sealed disjoint set and rerun, no selective retuning (MP:3364).
- Traceability: refs II-02, II-OPR-02, II-OPR-06, II-AC-03; final acceptance II-AC-03 (MP:1110); II-02 row MP:3127; II-AC-03 MP:3240; REF-II-02 (MP:3227); II-OPR-06 row lists W3-03 (MP:3155). Atomic: none direct (MP:1140).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1114): NexusPlan, catalog and planner.
- Verification: V-CMDS; test command bound by W1-07. Independence: independent rubric party (identity UNKNOWN; name in the ticket before `Approved:`, DEC-10); `igx-reviewer`; `independent-quality-auditor` fresh session checks disjointness and no-final-reveal. Disjointness test at acceptance (DEC-18).
- Agents and authority: as W3-01; custody party per W1-05 binding; no agent may read the final W9 population.
- Exclusions (MP:1122). Rollback (MP:1136): over-decomposition increases cost or loses scope; retain validated previous plan method. Escalation triggers: standard set; any contact with the final W9 population or an equivalent task; rubric party not named; semantic-equivalence check fails. Lane: after W3-02; with 05, 06 (HUB W3).

### II-W3-04 — Dependency and ordering revision (MP:1146)

- Ticket / plan file / worktree slug: T-IGX-122-D / `governance/tickets/plans/PLAN_T-IGX-122-D.md` / `ii-w3-04`.
- Entry checks: ENTRY-W3 open. Explicit dep W3-03 accepted (MP:1158). Extra: W1-07 record accepted (DEC-13); canonical version control of plan revisions verified by W1 (MP:85, MP:1178). Cross-wave note: W4-07 depends on this package (MP:1536) and W6-04 depends on it (MP:1998); keep the accepted evidence reusable for both.
- Objective: Version accepted and proposed topology and dependency revisions; invalidate affected artifacts and settle or cancel affected active nodes through owners (MP:1150, MP:1162).
- Deliverables / evidence (MP:1166, MP:1180): before/after graph, invalidation map, version/authorization checks and receipts; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Valid revision preserves unaffected work; stale/cyclic revision denied (MP:1168). 2. Positive: preserve unaffected verified work, re-admit changed effects, enforce remaining budget (MP:1170). 3. Negative: reject stale/cyclic revision, orphan evidence, overwriting active nodes and unapproved permission change (MP:1172). 4. II-OPR-05.03 oracle: correlate accepted/rejected revisions and invalidation, no overwrite of history; evidence revision lineage (MP:3317). 5. II-OPR-06.03 oracle: inject stale plan revision; detect by version/conflict check; recover by discarding the stale proposal and submitting a fresh one if authorized; stop by keeping the accepted revision active; reject overwriting an accepted active node (MP:3329).
- Traceability: refs II-02, II-OPR-02, II-OPR-06, II-AC-03, II-INV-03, II-OPR-05; final acceptance II-AC-03, II-AC-07 (MP:1152); II-INV-03 row (MP:3140); II-02 row MP:3127; II-AC-03 MP:3240; atomic II-OPR-05.03, II-OPR-06.03 (MP:1182; implementation here, qualification II-W9-03).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1156): Orchestration, Execution, Cognition and proof lineage.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01.
- Exclusions (MP:1164). Rollback (MP:1178): concurrent revisions may duplicate effects; restore the prior accepted revision only through canonical version control and reconcile active work. Escalation triggers: standard set; a revision path that bypasses Execution admission; frozen-contract change needed for versioning. Lane: after W3-03; with 05, 06 (HUB W3). Critical for W4-07 and W6-04.

### II-W3-05 — Three-plane cognition integration (MP:1188)

- Ticket / plan file / worktree slug: T-IGX-122-E / `governance/tickets/plans/PLAN_T-IGX-122-E.md` / `ii-w3-05`.
- Entry checks: ENTRY-W3 open. Explicit dep W3-01 accepted (MP:1200). Extra: W1-07 record accepted (DEC-13); typed cognition carriers for strategic, agent-step and tool planes identified by W1 (MP:1204, MP:85).
- Objective: Bind strategic, agent-step and tool cognition feedback via existing typed carriers while maintaining distinct decision owners (MP:1192, MP:1204).
- Deliverables / evidence (MP:1208, MP:1222): three-plane trace of structured proposals, feedback, reasons and accepted revisions; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Typed cross-plane feedback and evidence, no owner conflation (MP:1210). 2. Positive: local evidence challenges strategy without granting authority or micromanaging tool execution (MP:1212). 3. Negative: reject direct topology mutation by child, untrusted prompt as policy and private reasoning capture (MP:1214). 4. II-OPR-05.02 oracle: record typed choice and reasons, not private reasoning; reject untrusted instruction as authority; evidence decision record and negative trace (MP:3316).
- Traceability: refs II-03, II-OPR-02, II-OPR-06, II-OPR-05; final acceptance II-AC-07 (MP:1194); II-03 row (MP:3128); atomic II-OPR-05.02 (MP:1224; implementation here, qualification II-W9-03, MP:3316); II-OPR-05 row MP:3154.
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1198): Nexus, UAEP, ToolRuntime and Decision System.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01.
- Exclusions (MP:1206). Rollback (MP:1220): cross-plane authority conflation; remove new wiring while retaining existing typed boundaries. Escalation triggers: standard set; any design that lets a child mutate topology or lets text act as policy; storing private reasoning. Lane: after W3-01; with 02..04, 06 (HUB W3).

### II-W3-06 — Non-progress detection (MP:1230)

- Ticket / plan file / worktree slug: T-IGX-122-F / `governance/tickets/plans/PLAN_T-IGX-122-F.md` / `ii-w3-06`.
- Entry checks: ENTRY-W3 open. Explicit dep W3-02 accepted (MP:1242). Extra: W1-07 record accepted (DEC-13); progress projection from W2-04 available as W2 evidence (the atomic oracle needs "progress projection", MP:3339).
- Objective: Detect repeated unproductive plans, tool attempts and absence of criterion progress; distinguish slow valid work from stagnation (MP:1234, MP:1246).
- Deliverables / evidence (MP:1250, MP:1264): controlled stagnation and slow-success traces, attempt budgets and planning overhead measurements; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Repeated unproductive strategy detected; bounded alternative or stop (MP:1252). 2. Positive: repeated non-progress triggers a bounded permitted alternative or precise stop; slow productive work continues (MP:1254). 3. Negative: reject endless replanning, identical retries and premature stopping of productive work (MP:1256). 4. II-OPR-03.04 oracle: measure proposal through accepted plan including repairs; reject omitted failed attempts; evidence planning spans (MP:3288). 5. II-OPR-06.13 oracle: inject stalled workflow; detect repeated attempts with no change in verified progress; recover by bounded strategy change or stop; stop when bounded alternatives are exhausted; reject infinite identical retries or endless replanning; evidence attempt history and progress projection (MP:3339).
- Traceability: refs II-02, II-OPR-02, II-OPR-03, II-OPR-05, II-OPR-06, II-AC-07; final acceptance II-AC-07, II-AC-11 (MP:1236); II-02 row MP:3127; II-AC-07 MP:3244; atomic II-OPR-03.04 (qualification II-W9-04), II-OPR-06.13 (qualification II-W9-03) (MP:1266).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1240): Execution, diagnostics and Cognition.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01.
- Exclusions (MP:1248). Rollback (MP:1262): false stagnation can stop valid work; revert threshold/profile under existing version control. Escalation triggers: standard set; stagnation threshold not locked by W1-07 (UNKNOWN); diagnostics that change execution state (MP:3154 says diagnostics must not). Lane: after W3-02; with 03..05 (HUB W3).

---

## W4 - Collaboration (7 packages)

- Entry: `ENTRY-W4` = EXIT-W2 + EXIT-W3 (MP:149, MP:1310, MP:3435). Decision ticket: none (wave exit, not a GATE-II-* record). Upstream: T-IGX-129-A, T-IGX-130-B; EXIT-W3 recording form UNKNOWN (see W3).
- Exit node: `EXIT-W4` = W4-01..07 (MP:3436). Feeds GATE-II-CORE (MP:3449); produced-by row II-W4-07 (MP:3234).
- Wave-level preconditions: EXIT-W3 accepted in full. W4-01 has no package edge to W3; it is held by the wave entry only (MP:1284; HUB W4); the W3 revision proof precedes W4 (MP:1286). W1 must have documented the Foundation availability for W4: "Agent assembly/catalog, topology, scoped context and deliberation; minimum parent budget, cancellation and concurrency admission already available for W4-07" (MP:86). **DEC-04 applies to W4-07 and W5-07** (see the W4-07 and W5-07 packages): W1-07 binds canonical Budget owner paths; if W5-07 enhancement is required for W4-07, an approved split/resequence is obtained BEFORE W4, never declaring a future-wave prerequisite satisfied (MP:86). Wave outcome (MP:50): an agent does not execute work by calling another agent; qualification includes communication overhead and redundant work.
- Execution order (serial): W4-01 -> W4-02 -> W4-03 -> W4-04 -> W4-05 -> W4-06 -> W4-07. W4-07 depends only on W3-04 and W4-02 (MP:1536) and may move earlier once DEC-04 is settled; it is placed last because its DEC-04 amendment may take longest (plan choice, not an MP rule). Logical lanes (HUB W4): 02 and 06 after 01/02; 03 after 02; 04 after 03; 05 after 04; 07 with 03..06.
- Wave exit evidence checklist (templates and thresholds UNKNOWN until W1-07, DEC-15): (a) seven package acceptance records; (b) II-AC-04 evidence set W4-01..07 plus mandatory sub-obligation II-OPR-02.03 (MP:3241); (c) correlated agent and tool selection evidence for II-OPR-05.04 produced for the agent half here (combined only at qualification, MP:3354); (d) Budget-owned receipts for W4-07 (MP:1544); (e) communication overhead and duplicate-work measurements (MP:1544); (f) DEC-04 amendment record or W1-07 statement that no split is needed; (g) integrated wave evidence per the W1-07 template; (h) REG rows updated only through approved ticket scope.

### II-W4-01 — Capability-based agent selection (MP:1272)

- Ticket / plan file / worktree slug: T-IGX-123-A / `governance/tickets/plans/PLAN_T-IGX-123-A.md` / `ii-w4-01`.
- Entry checks: ENTRY-W4 open (EXIT-W2 + EXIT-W3). Explicit deps W2-01, W2-02, W2-03, W2-04, W2-05, W2-06 accepted (MP:1284). Extra: W1-07 record accepted (DEC-13); W1 verified catalog, assembly, topology, context, decision and minimum aggregate resource controls (MP:1286).
- Objective: Select heterogeneous eligible agent definitions by capability, role, trust, permissions, availability and profile (MP:1276, MP:1288).
- Deliverables / evidence (MP:1292, MP:1306): selection fixture with catalog candidates, selected roles and rejected alternatives; chosen/rejected candidates with eligibility, selection reason and distinct admission evidence (II-OPR-05.04), combined only at qualification; actual admission trace correlated to goal/plan.
- Acceptance criteria: 1. Eligible heterogeneous roles selected; unqualified agent refused (MP:1294). 2. Positive: admitted roles jointly cover the objective; unavailable or unsuitable agents excluded (MP:1296). 3. Negative: reject unqualified agent, arbitrary import, treating role as principal or visibility as admission (MP:1298). 4. II-OPR-05.04 oracle: identify chosen and rejected candidates with qualification and reason, no implicit grant; both W4-01 agent and W5-01 tool evidence are required to satisfy the composite oracle (MP:3318, MP:3354).
- Traceability: refs II-04, II-OPR-02, II-AC-04, II-OPR-05; final acceptance II-AC-04, II-AC-09 (MP:1278); II-04 row MP:3129; MP:3182; II-AC-04 MP:3241; atomic II-OPR-05.04 (MP:1308; implementation here, qualification II-W9-03).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1282): Agent assembly, catalog, Governance.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w4-01`).
- Exclusions (MP:1290). Rollback (MP:1304): bad selection creates privilege or competence gaps; retain configured qualified team. Escalation triggers: standard set; a new agent import path or vendor integration (environment freeze); role treated as principal. Lane: first (HUB W4).

### II-W4-02 — Delegation and responsibility hierarchy (MP:1314)

- Ticket / plan file / worktree slug: T-IGX-123-B / `governance/tickets/plans/PLAN_T-IGX-123-B.md` / `ii-w4-02`.
- Entry checks: ENTRY-W4 open. Explicit dep W4-01 accepted (MP:1326). Extra: W1-07 record accepted (DEC-13) and it binds the owner path of the `ExecutionAuthorityPolicy` and Governance checkpoints (not named by path in MP, MP:1330, MP:1324; UNKNOWN until W1-07).
- Objective: Map delegation to accepted topology, canonical child admission, scope, task and execution identities (MP:1318); each child request passes the non-disableable configured ExecutionAuthorityPolicy checkpoint before admission; Governance decisions stay separate; default strict strategy when none is explicitly configured (MP:1330).
- Deliverables / evidence (MP:1334, MP:1348): parent/child admission records and delegation graph with denied cases; exact policy identity/configuration/default, request and resolution, admit/deny and checkpoint invocation traces with negative bypass evidence.
- Acceptance criteria: 1. Canonical child admission, scope and identity tests (MP:1336). 2. Positive: child receives authority resolved by the configured policy (strict narrowing by default), bounded budget and causal identity; exercise implicit DefaultStrictAuthorityPolicy (None versus empty scopes, immediate-parent comparison), allow and deny under configured policy; prove the actual ChildAuthorityResolution is causally bound to admission (MP:1338). 3. Negative: reject direct agent invocation, forged parent, scope or authority propagation outside the resolved authorization (MP:1340). 4. Negative: reject missing/bypassed checkpoint, invalid or unresolvable configured policy, forged resolution and unauthorized effects; do not treat lack of explicit configuration as denial or require a new custom strategy (MP:1340, MP:1342).
- Traceability: refs II-04, II-OPR-02, II-AC-04; final acceptance II-AC-04 (MP:1320); II-04 row MP:3129; MP:3183; II-AC-04 MP:3241. Atomic: none direct (MP:1350). Related invariant II-INV-02 (every child execution passes canonical admission) is traced to W2-02 (MP:3139).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1324): Orchestration, Execution and Governance; ExecutionAuthorityPolicy and Governance, with Execution as admission owner.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; bypass negatives are mandatory and must be shown by raw traces.
- Agents and authority: as W3-01 chain (worktree `ii-w4-02`).
- Exclusions (MP:1332). Rollback (MP:1346): delegation bypass; remove the new topology route and preserve canonical child admission. Escalation triggers: standard set; checkpoint made optional or disableable; policy owner path unresolved. Lane: after W4-01; then 03, 06 (HUB W4).

### II-W4-03 — SharedTaskContext and artifact cooperation (MP:1356)

- Ticket / plan file / worktree slug: T-IGX-123-C / `governance/tickets/plans/PLAN_T-IGX-123-C.md` / `ii-w4-03`.
- Entry checks: ENTRY-W4 open. Explicit dep W4-02 accepted (MP:1368). Extra: W1-07 record accepted (DEC-13); tenant/ACL fixtures from the W1 baseline workload set available.
- Objective: Share permitted artifacts through existing SharedTaskContext and context owners with goal/task/revision provenance (MP:1360, MP:1372).
- Deliverables / evidence (MP:1376, MP:1390): producer/consumer artifact trace and tenant/ACL fixtures; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Scoped artifact reuse without cross-tenant leakage (MP:1378). 2. Positive: authorized downstream agent reads a relevant current artifact with provenance (MP:1380). 3. Negative: reject stale, foreign-tenant or unauthorized reference and mutation of the authoritative source (MP:1382).
- Traceability: refs II-05, II-OPR-02, II-OPR-05, II-AC-04; final acceptance II-AC-04 (MP:1362); II-05 row MP:3130; MP:3184; II-AC-04 MP:3241; II-OPR-05 row MP:3154. Atomic: none direct (MP:1392).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1366): Context, Memory, evidence and Nexus.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w4-03`).
- Exclusions (MP:1374). Rollback (MP:1388): leakage or stale artifacts corrupt outcomes; revoke affected sharing and retain scoped stores. Escalation triggers: standard set; any cross-tenant read observed; a new shared store proposed (duplicate owner). Lane: after W4-02; with 06, 07 (HUB W4).

### II-W4-04 — Typed questions, answers and handoffs (MP:1398)

- Ticket / plan file / worktree slug: T-IGX-123-D / `governance/tickets/plans/PLAN_T-IGX-123-D.md` / `ii-w4-04`.
- Entry checks: ENTRY-W4 open. Explicit dep W4-03 accepted (MP:1410). Extra: W1-07 record accepted (DEC-13).
- Objective: Bind typed questions, answers, critique and handoffs to admitted participants, correlation and accepted revision (MP:1402, MP:1414).
- Deliverables / evidence (MP:1418, MP:1432): message lifecycle and replay/ordering trace with recipient scope checks; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Causal, scoped communication; replay/stale message negative tests (MP:1420). 2. Positive: question/evidence exchange and handoff integrate without direct tool execution (MP:1422). 3. Negative: reject duplicate/stale/foreign message and permission-bearing message content (MP:1424).
- Traceability: refs II-05, II-OPR-02, II-OPR-05, II-AC-04, II-INV-05; final acceptance II-AC-04 (MP:1404); II-INV-05 row MP:3142; II-05 row MP:3130; MP:3185; II-AC-04 MP:3241; REF-II-05 (MP:3230). Atomic: none direct (MP:1434).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1408): Nexus coordination, SharedTaskContext, Governance.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w4-04`).
- Exclusions (MP:1416). Rollback (MP:1430): replay may duplicate work; withdraw the unsafe protocol extension and reconcile admitted tasks. Escalation triggers: standard set; message content that carries permissions; agent-to-agent execution path found. Lane: after W4-03; with 06, 07 (HUB W4).

### II-W4-05 — Conflict and disagreement resolution (MP:1440)

- Ticket / plan file / worktree slug: T-IGX-123-E / `governance/tickets/plans/PLAN_T-IGX-123-E.md` / `ii-w4-05`.
- Entry checks: ENTRY-W4 open. Explicit dep W4-04 accepted (MP:1452). Extra: W1-07 record accepted (DEC-13); Decision Deliberation and Verification mechanisms verified by W1 (MP:86 "deliberation"). Cross-wave note: W6-07 depends on this package (MP:2124).
- Objective: Use Decision Deliberation and Verification to reconcile competing admissible evidence, preserving disagreement and evidence (MP:1444, MP:1456).
- Deliverables / evidence (MP:1460, MP:1474): conflict fixture, adjudication record, final accepted or unresolved verdict; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Conflicting evidence resolved or explicitly escalated (MP:1462). 2. Positive: correct resolution or precise escalation when evidence cannot justify selection (MP:1464). 3. Negative: reject convenient majority vote without proof and suppressing contrary evidence (MP:1466). 4. II-OPR-06.09 oracle: inject contradictory evidence; detect two admissible artifacts disagreeing on a material fact; recover by resolving from evidence or escalating explicitly; stop by escalating or stopping rather than guessing; reject choosing the convenient result without a recorded reason; evidence both artifacts and the verdict or escalation (MP:3335).
- Traceability: refs II-05, II-OPR-02, II-OPR-05, II-AC-04, II-OPR-06; final acceptance II-AC-04, II-AC-07 (MP:1446); II-05 row MP:3130; MP:3186; II-AC-04 MP:3241; REF-II-05 (MP:3230); atomic II-OPR-06.09 (MP:1476; implementation here, qualification II-W9-03).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1450): Decision System, evidence and domain acceptance.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; adjudicator identity for the conflict fixture UNKNOWN (name in ticket if a party beyond the existing Decision System is required, DEC-10).
- Agents and authority: as W3-01 chain (worktree `ii-w4-05`).
- Exclusions (MP:1458). Rollback (MP:1472): false consensus; retain all competing artifacts and revert the unqualified evaluator strategy. Escalation triggers: standard set; a vote-based resolution without proof; contrary evidence dropped. Lane: after W4-04; with 06, 07 (HUB W4).

### II-W4-06 — Dynamic team replacement (MP:1482)

- Ticket / plan file / worktree slug: T-IGX-123-F / `governance/tickets/plans/PLAN_T-IGX-123-F.md` / `ii-w4-06`.
- Entry checks: ENTRY-W4 open. Explicit deps W4-01 and W4-02 accepted (MP:1494). Extra: W1-07 record accepted (DEC-13).
- Objective: Replace a failed or unavailable role with a qualified alternative through existing assembly and topology authority; settle the old assignment (MP:1486, MP:1498).
- Deliverables / evidence (MP:1502, MP:1516): failure and replacement trace, unchanged scope and attempt ownership receipts; reviewed source identity, procedure, result, limitations.
- Acceptance criteria: 1. Qualified substitute, unchanged authority, no duplicate running work (MP:1504). 2. Positive: replacement completes required work without concurrent duplicate execution (MP:1506). 3. Negative: reject unauthorized replacement, stale assignment and loss of valid artifacts (MP:1508). 4. II-OPR-06.04 oracle: inject failed agent; detect an unavailable participant or failed local work; recover by a qualified substitute under the same authority, or typed stop; stop that assignment when no qualified substitute exists; reject spawning an unauthorized agent or duplicate running work; evidence failure class, original assignment, substitute identity (MP:3330).
- Traceability: refs II-04, II-OPR-02, II-OPR-05, II-OPR-06, II-AC-04; final acceptance II-AC-04, II-AC-07 (MP:1488); II-04 row MP:3129; MP:3187; II-AC-04 MP:3241; atomic II-OPR-06.04 (MP:1518; implementation here, qualification II-W9-03).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1492): Assembly, Orchestration, Execution lifecycle.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session. II-OPR-06 rows also require W6-01/W6-02 ownership checks at later qualification (MP:3264).
- Agents and authority: as W3-01 chain (worktree `ii-w4-06`).
- Exclusions (MP:1500). Rollback (MP:1514): duplicate active agent effects; cancel or reconcile the prior assignment before replacement. Escalation triggers: standard set; replacement needs authority beyond the original; prior assignment cannot be proven settled. Lane: after W4-01 and W4-02; with 03..05, 07 (HUB W4).

### II-W4-07 — Local blocker isolation and safe parallelism (MP:1524)

- Ticket / plan file / worktree slug: T-IGX-123-G / `governance/tickets/plans/PLAN_T-IGX-123-G.md` / `ii-w4-07`.
- Entry checks: ENTRY-W4 open. Explicit deps W3-04 and W4-02 accepted (MP:1536); W3-04 is the cross-wave edge. Extra: W1-07 record accepted (DEC-13). **DEC-04 (W4-07 versus W5-07), adopted default:** the W1-07 record for this package must (a) bind the canonical Budget subsystem owner paths used for RunBudget enforcement, reservations, accounting, consumption, release and reconciliation (not named by path in MP, MP:1540; UNKNOWN until W1-07); (b) state that the minimum parent budget, cancellation and concurrency admission needed for W4-07 already exist (MP:86); (c) if W5-07 enhancement is required for W4-07, an approved split/resequence amendment, without renumbering, must exist before the W4 batch starts (MP:86; MP:3415). W4-07 must never be treated as satisfied by the future W5-07 (MP:86). If (b) or (c) is missing the package is BLOCKED and escalated to the Operator; do not scaffold an `Approved:` line.
- Objective: Isolate blocked branches and schedule independent work with bounded fan-out/fan-in, cancellation, dependency and existing aggregate limits (MP:1528); reuse the canonical Budget subsystem; Execution coordinates, Capacity owns infrastructure admission and AW owns the worker envelope (MP:1540).
- Deliverables / evidence (MP:1544, MP:1558): concurrent graph traces, independent completion, cancellation and parent allocation observations; communication overhead and duplicate-work measurement; Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- Acceptance criteria: 1. Unrelated work continues; dependencies, cancellation and aggregate limits respected (MP:1546). 2. Positive: unrelated branch continues, dependent branch waits, shared limits remain enforced, results merge by criteria; required reservation authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement across admitted work under declared scope (MP:1548). 3. Negative: reject dependency violation, unbounded fan-out, starvation, leaked reservations and duplicate merge effects (MP:1550). 4. Negative: reject admission without bounded reservation, competing ledger, or inconsistent worker/context counters used as canonical accounting (MP:1550, MP:1552). 5. Atomic oracles: II-OPR-02.03 independent admitted heterogeneous roles cooperate, direct invocation rejected (MP:3281; qualification II-W8-07); II-OPR-03.05 orchestration overhead versus matched baseline (MP:3289; II-W9-04); II-OPR-03.13 duplicate work classified (MP:3297; II-W9-04); II-OPR-04.07 bounded fan-out/fan-in respecting concurrency cap, dependencies and merge, no duplicate effects (MP:3307; II-W8-01).
- Traceability: refs II-05, II-OPR-02, II-OPR-03, II-OPR-04, II-OPR-05, II-OPR-06, II-AC-04; final acceptance II-AC-04, II-AC-10, II-AC-11 (MP:1530); II-05 row MP:3130; MP:3188; II-AC-04 MP:3241; atomic II-OPR-02.03, 03.05, 03.13, 04.07 (MP:1560). Overlap partner: II-W5-07 (II-12 row, MP:3137; II-INV-09, MP:3146).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1534): Nexus, Execution, capacity and existing budget mechanisms; Budget canonical accounting and enforcement owner, Execution coordinates, Capacity and AW retain scoped envelopes. DEC-04 boundary with W5-07: the split of aggregate-limit responsibilities is UNKNOWN until W1-07; the MP wording of both packages is near-identical (compare MP:1548 and MP:1842), and cancellation appears in this package's acceptance (MP:1546) while atomic II-OPR-04.12 cancellation propagation is implemented by W5-07 (MP:3312). The W1-07 record must name which concurrency scope W4-07 declares and which W5-07 extends.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; Budget receipts reviewed against the canonical Budget owner, not worker or context counters.
- Agents and authority: as W3-01 chain (worktree `ii-w4-07`); an approved split/resequence amendment (if needed) is an Operator decision, not an agent action.
- Exclusions (MP:1542): no competing owner/runtime (a second ledger is explicitly negative, MP:1550). Rollback (MP:1556): race and overcommit; revert the affected scheduling policy and drain/reconcile admitted work safely. Escalation triggers: standard set; DEC-04 items (a)-(c) missing; need for W5-07 behavior; Budget owner path ambiguous or duplicate ledger discovered. Lane: with 03..06 (HUB W4); schedule after DEC-04 is settled.

---

## W5 - Tools, context, and resources (7 packages)

- Entry: `ENTRY-W5` = GATE-II-CORE (MP:123, MP:150, MP:1604, MP:3437). Decision ticket: T-IGX-130-C (see "Gate tickets"). Nothing in W5 may start before the Operator records the GATE-II-CORE decision.
- Exit node: `EXIT-W5` = W5-01..07 (MP:3438). Feeds ENTRY-W6 (MP:3439) and GATE-II-ADAPTIVE (MP:3450); produced-by row II-W5-07 (MP:3235).
- Wave-level preconditions: GATE-II-CORE decision recorded by the Operator (MP:156; T-IGX-079-G DEC-01); W5-01 additionally needs all 13 W3/W4 packages accepted (MP:1578; read as package edges only, DEC-16). W1 must have documented the Foundation availability for W5: "ToolRuntime, UCL, memory, model routing and aggregate reservation/settlement owner paths" (MP:87). Wave outcome (MP:54): permitted tool selection, sequence composition, result verification, authorized alternatives, dynamic context distribution, evidence-preserving compaction, qualified model routing, aggregate resource accounting; efficiency that weakens quality or safety is not acceptance. **DEC-04 applies to W5-07** (see package).
- Execution order (serial): W5-01 -> W5-02 -> W5-03 -> W5-04 -> W5-05 -> W5-06 -> W5-07. W5-01 is the gateway; W5-02, 03, 04, 06, 07 depend only on W5-01 and W5-05 on W5-04 (MP:1620, 1662, 1704, 1746, 1788, 1830), so only 05-after-04 is a fixed order; W5-07 sits last so the DEC-04 outcome and W4-07 acceptance are available (plan choice).
- Wave exit evidence checklist (templates and thresholds UNKNOWN until W1-07, DEC-15): (a) seven package acceptance records; (b) II-AC-05 set W5-01..03 (MP:3242) and II-AC-06 set W5-04..05 (MP:3243); (c) W5-06 and W5-07 contributions to II-AC-07/10/11 (MP:3194, 3195); (d) canonical model/tool invocation counts across W5-01/02/03/06 with workload denominator for II-OPR-03.11 (MP:3295, 3354); (e) Budget-owned receipts for W5-07 (MP:1838); (f) DEC-04 consistency check against the W4-07 evidence (no competing ledger); (g) integrated wave evidence per the W1-07 template; (h) REG rows updated only through approved ticket scope.

### II-W5-01 — Tool selection quality (MP:1566)

- Ticket / plan file / worktree slug: T-IGX-124-A / `governance/tickets/plans/PLAN_T-IGX-124-A.md` / `ii-w5-01`.
- Entry checks: ENTRY-W5 = GATE-II-CORE decision recorded (T-IGX-130-C). Explicit deps W3-01..06 and W4-01..07 all accepted (MP:1578). Extra: W1-07 record accepted (DEC-13); W1 verified tool/runtime, UCL, Memory, routing and aggregate accounting paths and qualified W3/W4 contracts (MP:1580); locked rubric and distractor sets from W1-05 (MP:1590; content UNVERIFIED until W1).
- Objective: Rank goal-relevant permitted tools using qualified catalog/profile criteria and existing tool cognition (MP:1570, MP:1582).
- Deliverables / evidence (MP:1586, MP:1600): adjudicated selection trials with distractors, refusal and abstention counts; chosen/rejected candidates with eligibility, reason and distinct admission evidence (II-OPR-05.04); actual admission trace correlated to goal/plan; canonical model/tool invocation counts for the domain including retry/repair/verification with workload denominator (II-OPR-03.11).
- Acceptance criteria: 1. Accuracy and permitted-candidate measurements (MP:1588); thresholds UNKNOWN until W1-07. 2. Positive: appropriate permitted tool or justified abstention selected, measured against the locked rubric (MP:1590). 3. Negative: reject unauthorized tool selection as executable, invalid modality and hidden vendor choice (MP:1592). 4. Composite oracles: II-OPR-05.04 requires both W4-01 agent and W5-01 tool evidence (MP:3318, MP:3354); II-OPR-03.11 is reconciled across W5-01/02/03/06 (MP:3295); II-OPR-06.11 unavailable permitted capability: detect an allowed capability that cannot be bound; recover by deferring or using an independently permitted alternative; stop inside the autonomy envelope; reject importing or activating an unqualified implementation (MP:3337).
- Traceability: refs II-03, II-06, II-OPR-02, II-AC-05, II-OPR-03, II-OPR-05, II-OPR-06; final acceptance II-AC-05, II-AC-07 (MP:1572); II-03 row MP:3128; II-06 row MP:3131; MP:3189; II-AC-05 MP:3242; REF-II-01 (MP:3226); atomic II-OPR-06.11, II-OPR-03.11, II-OPR-05.04 (MP:1602; qualification II-W9-03 for 06.11 and 05.04, II-W9-04 for 03.11).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1576): Tools, skills, MCP, catalog and Governance.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; "adjudicated" trials need an adjudicator whose identity is UNKNOWN (name in ticket, DEC-10).
- Agents and authority: as W3-01 chain (worktree `ii-w5-01`). Gate opening: none; this package is gated by Operator-opened GATE-II-CORE.
- Exclusions (MP:1584). Rollback (MP:1598): selection bias can enable unsafe tools; retain the qualified selector configuration. Escalation triggers: standard set; GATE-II-CORE not recorded; any new vendor or tool integration (environment freeze); selection that makes a denied tool executable. Lane: gateway, first (HUB W5).

### II-W5-02 — Intelligent tool operation composition (MP:1608)

- Ticket / plan file / worktree slug: T-IGX-124-B / `governance/tickets/plans/PLAN_T-IGX-124-B.md` / `ii-w5-02`.
- Entry checks: ENTRY-W5 open (GATE-II-CORE recorded). Explicit dep W5-01 accepted (MP:1620). Extra: W1-07 record accepted (DEC-13).
- Objective: Compose dependency-valid tool sequences and safe batches with preconditions, deadlines, idempotency and individual admission (MP:1612, MP:1624).
- Deliverables / evidence (MP:1628, MP:1642): sequence graph, per-invocation receipts and bounded concurrency trace; canonical model/tool invocation counts with workload denominator (II-OPR-03.11).
- Acceptance criteria: 1. Dependency-valid, bounded sequences and batches (MP:1630). 2. Positive: independent calls may run in parallel; dependent effects wait for validated inputs (MP:1632). 3. Negative: reject forbidden operation hidden in a batch, unsafe parallel effects and invalid argument propagation (MP:1634). 4. II-OPR-03.11 contribution: count all calls including repair and verification relative to baseline, flag waste (MP:3295).
- Traceability: refs II-06, II-OPR-02, II-AC-05, II-OPR-03; final acceptance II-AC-05 (MP:1614); II-06 row MP:3131; MP:3190; II-AC-05 MP:3242; atomic II-OPR-03.11 (MP:1644; supplementary producer, primary implementation W5-06, qualification II-W9-04, MP:3295, MP:3354).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1618): ToolRuntime, UAEP and effect lifecycle.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w5-02`).
- Exclusions (MP:1626). Rollback (MP:1640): batch partial failure may obscure effects; settle individual receipts and revert the composition policy. Escalation triggers: standard set; a batch path that skips individual admission. Lane: after W5-01; parallel with 03, 04, 06, 07 (HUB W5).

### II-W5-03 — Result verification and alternatives (MP:1650)

- Ticket / plan file / worktree slug: T-IGX-124-C / `governance/tickets/plans/PLAN_T-IGX-124-C.md` / `ii-w5-03`.
- Entry checks: ENTRY-W5 open. Explicit dep W5-01 accepted (MP:1662). Extra: W1-07 record accepted (DEC-13).
- Objective: Verify results with schema, deterministic invariants, sources or receipts (MP:1654); choose independently permitted alternatives on recoverable failure (MP:1666).
- Deliverables / evidence (MP:1670, MP:1684): malformed-result fixtures, validation decisions and alternative invocation receipts; canonical model/tool invocation counts with workload denominator (II-OPR-03.11).
- Acceptance criteria: 1. Incorrect results rejected; permitted alternative recovers (MP:1672). 2. Positive: bad output rejected, permitted alternative produces an oracle-valid result (MP:1674). 3. Negative: reject fabricated success, blind retry of unknown external effect and unauthorized fallback (MP:1676). 4. II-OPR-06.08 oracle: inject malformed tool result; detect schema/invariant/receipt failure; recover by rejecting and using a permitted alternative when semantics and policy allow; stop the step when none exists; reject treating the malformed payload as success; evidence tool call identity and validation failure (MP:3334). 5. II-OPR-03.11 contribution (MP:3295).
- Traceability: refs II-06, II-OPR-02, II-OPR-05, II-OPR-06, II-AC-05, II-OPR-03; final acceptance II-AC-05, II-AC-07 (MP:1656); II-06 row MP:3131; MP:3191; II-AC-05 MP:3242; REF-II-02 (MP:3227); atomic II-OPR-06.08, II-OPR-03.11 (MP:1686; qualification II-W9-03 and II-W9-04).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1660): Tools, ERL and Decision Verification.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session. II-OPR-06 rows also require W6-01/W6-02 checks at later qualification (MP:3264).
- Agents and authority: as W3-01 chain (worktree `ii-w5-03`).
- Exclusions (MP:1668). Rollback (MP:1682): false result acceptance propagates downstream; fail closed and restore the prior validator. Escalation triggers: standard set; fallback not independently permitted; retry of an effect of unknown status. Lane: after W5-01; parallel with 02, 04, 06, 07 (HUB W5).

### II-W5-04 — Dynamic context distribution (MP:1692)

- Ticket / plan file / worktree slug: T-IGX-124-D / `governance/tickets/plans/PLAN_T-IGX-124-D.md` / `ii-w5-04`.
- Entry checks: ENTRY-W5 open. Explicit dep W5-01 accepted (MP:1704). Extra: W1-07 record accepted (DEC-13); UCL, Memory and RAG paths verified by W1 (MP:1706).
- Objective: Distribute goal and task context per agent with scoped retrieval, references, freshness and token constraints (MP:1696, MP:1708).
- Deliverables / evidence (MP:1712, MP:1726): context assembly manifests and scoped retrieval/denial traces.
- Acceptance criteria: 1. Relevant, scoped per-agent context and references (MP:1714). 2. Positive: relevant required evidence available to each role without unnecessary sensitive data (MP:1716). 3. Negative: reject foreign tenant, stale references, untrusted instructions as authority and over-budget context (MP:1718). 4. II-OPR-01.04 oracle: resolve authorized versioned inputs; stale/foreign ref rejected; evidence context manifests (MP:3271).
- Traceability: refs II-07, II-OPR-02, II-OPR-05, II-AC-06, II-OPR-01; final acceptance II-AC-06 (MP:1698); II-07 row MP:3132; MP:3192; II-AC-06 MP:3243; atomic II-OPR-01.04 (MP:1728; implementation here, qualification II-W8-07, MP:3271).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1702): Context Engineering, UCL, Memory and RAG.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w5-04`).
- Exclusions (MP:1710). Rollback (MP:1724): context leakage or loss; revert the assembly policy and preserve original source records. Escalation triggers: standard set; any cross-tenant retrieval; new context store proposed. Lane: after W5-01; parallel; W5-05 follows (HUB W5).

### II-W5-05 — Evidence-preserving compaction (MP:1734)

- Ticket / plan file / worktree slug: T-IGX-124-E / `governance/tickets/plans/PLAN_T-IGX-124-E.md` / `ii-w5-05`.
- Entry checks: ENTRY-W5 open. Explicit dep W5-04 accepted (MP:1746). Extra: W1-07 record accepted (DEC-13); the "locked quality bound" and matched uncompacted baseline come from W1 (MP:1758; value UNKNOWN until W1-07).
- Objective: Compact working context using existing owners while preserving provenance, criterion evidence, uncertainty and required references (MP:1738, MP:1750).
- Deliverables / evidence (MP:1754, MP:1768): matched compact/uncompacted trials, token counts, source recovery and oracle comparisons.
- Acceptance criteria: 1. Lower token cost without required evidence loss (MP:1756). 2. Positive: token use decreases within the locked quality bound; necessary evidence remains recoverable (MP:1758). 3. Negative: reject a lossy summary replacing authoritative facts or removing mandatory contradictory evidence (MP:1760). 4. II-OPR-03.10 oracle: count total input/output and retries versus matched workload, no hidden context costs; evidence token ledger (MP:3294).
- Traceability: refs II-07, II-OPR-02, II-OPR-03, II-OPR-05, II-AC-06; final acceptance II-AC-06, II-AC-11 (MP:1740); II-07 row MP:3132; MP:3193; II-AC-06 MP:3243; atomic II-OPR-03.10 (MP:1770; qualification II-W9-04, MP:3294).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1744): UCL, Memory and evidence retention.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w5-05`).
- Exclusions (MP:1752). Rollback (MP:1766): silent evidence loss; retain originals, disable the unqualified compaction profile. Escalation triggers: standard set; token saving that needs a quality-bound change after results are seen (no result-based threshold changes, MP:3364). Lane: after W5-04 (HUB W5).

### II-W5-06 — Task-appropriate model routing (MP:1776)

- Ticket / plan file / worktree slug: T-IGX-124-F / `governance/tickets/plans/PLAN_T-IGX-124-F.md` / `ii-w5-06`.
- Entry checks: ENTRY-W5 open. Explicit dep W5-01 accepted (MP:1788). Extra: W1-07 record accepted (DEC-13); model routing and profile owner paths verified by W1 (MP:87, MP:1790); the environment freeze forbids new vendor integrations (core rules C10/C15), so routing targets only already-available profiles unless the Operator decides otherwise.
- Objective: Route models by eligible profile, task complexity, quality, availability and cost (MP:1780); prove replaceability without hidden fallback (MP:1792).
- Deliverables / evidence (MP:1796, MP:1810): profile-matched trials, routing decisions, quota/failure traces and cost-quality comparison; canonical model/tool invocation counts with workload denominator (II-OPR-03.11).
- Acceptance criteria: 1. Profile-driven model selection; replaceability and cost/quality evidence (MP:1798). 2. Positive: permitted alternate profile meets declared quality; deterministic path unaffected by an unavailable model when applicable (MP:1800). 3. Negative: reject hardcoded vendor, unqualified fallback or silent permission expansion (MP:1802). 4. II-OPR-06.01 oracle: inject unavailable model; detect no qualified model or unreachable selection; recover by another qualified profile or the authorized deterministic path; stop or wait when neither remains; reject hardcoding a vendor or bypassing profile policy; evidence routing decision, profile identity, error class (MP:3327). 5. II-OPR-03.11 primary implementation: count all calls including repair and verification, reconcile model and tool counts across W5-01/02/03/06 (MP:3295, MP:3354).
- Traceability: refs II-12, II-OPR-02, II-OPR-03, II-OPR-05, II-INV-11, II-OPR-06; final acceptance II-AC-07, II-AC-11 (MP:1782); II-12 row MP:3137; II-INV-11 row MP:3148; MP:3194; atomic II-OPR-03.11, II-OPR-06.01 (MP:1812; qualification II-W9-04 and II-W9-03).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1786): LLM adapters, routing, AHI and policy.
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session.
- Agents and authority: as W3-01 chain (worktree `ii-w5-06`).
- Exclusions (MP:1794). Rollback (MP:1808): routing may change cost or accuracy; roll back the versioned profile. Escalation triggers: standard set; a new vendor or provider integration required; fallback that expands permissions. Lane: after W5-01; parallel (HUB W5).

### II-W5-07 — Aggregate cost and execution budget (MP:1818)

- Ticket / plan file / worktree slug: T-IGX-124-G / `governance/tickets/plans/PLAN_T-IGX-124-G.md` / `ii-w5-07`.
- Entry checks: ENTRY-W5 open. Explicit dep W5-01 accepted (MP:1830). Extra: W1-07 record accepted (DEC-13). **DEC-04 (W4-07 versus W5-07), adopted default:** (a) the W1-07 record binds the canonical Budget subsystem owner paths (MP:1834; UNKNOWN until W1-07) and states the W4-07/W5-07 boundary; (b) W4-07 must already be accepted (EXIT-W4 is part of GATE-II-CORE, MP:3449), so this package builds on, and must not duplicate, the W4-07 Budget reuse; (c) any split or resequence is an approved amendment without renumbering (MP:86; MP:3415), recorded before this package's `Approved:` line. If the W1-07 record does not say what W5-07 adds beyond W4-07, the package is BLOCKED and escalated to the Operator.
- Objective: Enforce shared parent cost/time/token/attempt allocations across concurrent children (MP:1822); reserve, settle and reconcile through existing owners, reusing the canonical Budget subsystem; Execution coordinates, Capacity owns infrastructure admission, AW owns the worker envelope (MP:1834).
- Deliverables / evidence (MP:1838, MP:1852): concurrent ledger traces, reservations and actuals, failure/cancel/deadline and restart cases; Budget-owned reservation/consumption/settlement receipts and Execution admission correlation under actual concurrency scope.
- Acceptance criteria: 1. Concurrent reservations enforce parent limits and deadlines (MP:1840). 2. Positive: conservation holds; unused allocation releases once; no work beyond the remaining budget or deadline; required reservation authorized before child admission; authoritative Budget receipts conserve parent allocation and settlement under declared scope (MP:1842). 3. Negative: reject double release, race overcommit, counter reset on delegation and late work after cancellation (MP:1844). 4. Negative: reject admission without bounded reservation, competing ledger, or inconsistent worker/context counters used as canonical accounting (MP:1844, MP:1846). 5. Atomic oracles: II-OPR-03.12 cost per verified goal including all attempts and recovery, zero-success denominator explicit (MP:3296; II-W9-04); II-OPR-04.12 cancellation propagation, stop new admissions and settle allocations and in-flight effects (MP:3312; II-W8-02); II-OPR-05.08 actual costs and failed attempts associated with the admitted goal (MP:3322; II-W9-04); II-OPR-06.12 exhausted budget: checkpoint and explicit disposition, stop, never raise the budget or reset counters via delegation (MP:3338; II-W8-02).
- Traceability: refs II-12, II-OPR-02, II-OPR-03, II-OPR-04, II-OPR-05, II-INV-09, II-OPR-06; final acceptance II-AC-07, II-AC-10, II-AC-11 (MP:1824); II-12 row MP:3137; II-INV-09 row MP:3146; MP:3195; atomic II-OPR-03.12, 04.12, 05.08, 06.12 (MP:1854). Overlap partner: II-W4-07 (MP:1560).
- Write-set: Bound by W1-07 refinement record for this package. Candidate owner areas (UNVERIFIED, MP:1828): Execution, capacity, AW budgets and accounting; Budget canonical owner. Boundary with W4-07: UNKNOWN until W1-07 (see W4-07 write-set note).
- Verification: V-CMDS; test command bound by W1-07. Independence: `igx-reviewer`; `independent-quality-auditor` fresh session; ledger conservation checked against the canonical Budget owner under real concurrency (no mocks as proof).
- Agents and authority: as W3-01 chain (worktree `ii-w5-07`); any freeze lift for concurrency infrastructure is an Operator decision (DEC-07 concerns W8; here only in-freeze concurrency is assumed, UNVERIFIED).
- Exclusions (MP:1836): no competing owner/runtime or second ledger. Rollback (MP:1850): accounting inconsistency can overspend; deny new reservations, reconcile the ledger and restore the safe policy. Escalation triggers: standard set; DEC-04 items (a)-(c) missing; duplicate ledger or counter found; overlap with W4-07 changes W4-07 accepted behavior (requalification needed). Lane: after W5-01; parallel (HUB W5).

---

## Gate tickets

### T-IGX-130-C - GATE-II-CORE decision record (reservation; re-check free at scaffold)

- Purpose: documentary decision record by which the Operator opens or declines `GATE-II-CORE` (W2-W4 qualified: goal execution, cognition and team collaboration integrated, MP:123). `ENTRY-W5` = GATE-II-CORE (MP:3437). It is a decision record, not a 70th package and not a renumbering (MP:3415). Plan file `governance/tickets/plans/PLAN_T-IGX-130-C.md`; no product worktree (documentary only), slug `ii-gate-core` if a worktree is used for the doc edit.
- Preconditions (all must hold before the record may be written): EXIT-W2, EXIT-W3, EXIT-W4 accepted (MP:3449): W2-01..06, W3-01..06, W4-01..07 each accepted with actual evidence and proper authority (MP:3432, 3434, 3436). T-IGX-130-B (GATE-II-ARCH) and T-IGX-129-A (ENV-QUALIFIED) already recorded. W1-07 exit-evidence template and thresholds defined (DEC-15). DEC-04 outcome recorded (W4-07 accepted without relying on W5-07). Wave exit gate is never an input to a package producing it (MP:156), so no package waits on this record except W5.
- Evidence package ("Integrated goal, plan, and team evidence", MP:3234; final acceptance II-AC-02, II-AC-03, II-AC-04, MP:3234, MP:3239-3241): assembled and attested by the gate evidence owner named in MP section 8 for this gate, Execution / Cognition / Orchestration (MP:3234; T-IGX-079-G DEC-01; MP:156). Contents: the three wave exit checklists above (W2 from IX_W0_W2.md), the produced-by packages W2-06, W3-06, W4-07 (MP:3234), and the integrated-wave evidence per the W1-07 template. The evidence owner is a role, not a named person: identity UNKNOWN.
- Decision authority: the Operator is the sole opening authority of every GATE-II-* gate (MP:156; T-IGX-079-G DEC-01). No agent opens the gate; no ticket approval or other gate substitutes (MP:156). The Operator's `Approved:` line on the plan digest and the gate decision itself are separate acts.
- Independent verification: independent verification of the evidence is stated for FOUNDATION-ACCEPTED (T-IGX-079-G DEC-12) but not for GATE-II-CORE; the adopted default (DEC-10) is `independent-quality-auditor` in a fresh session verifying the evidence package before the Operator decides (UNVERIFIED application to this gate). G6 applicability UNKNOWN.
- Write-set: `governance/tickets/T-IGX-130-C.md`, `governance/tickets/plans/PLAN_T-IGX-130-C.md`, and the register gate row `GATE-II-CORE` (REG:24) only under an authorized scope (HUB section 4 step 10); no product path (`intergrax/`, `agents/`, `applications/`, `scripts/`). The record location convention follows T-IGX-079-G DEC-12 (decision ticket) - applying it to GATE-II-CORE is UNVERIFIED.
- Verification: V-CMDS; no test command (documentary); raw evidence locators and exact SHAs recorded in the ticket; one `uv` at a time.
- Lifecycle: plan_pending -> Operator `Approved:` bound to the digest -> plan_approved -> evidence assembly -> independent verification -> Operator decision recorded -> closed (state names follow T-IGX-079-G lifecycle; the gate-record states are UNVERIFIED).
- Effects: only after the recorded decision may W5-01 receive an `Approved:` line and an FX SPEC. W5-01..07 `Approved:` lines still need their own tickets (no gate replaces ticket approval, MP:156). The overlap of W5-01's explicit edges (all 13 W3/W4 packages, MP:1578) with the gate adds the integrated wave evidence and the Operator decision; it is read as package edges only (DEC-16).
- Rollback: if the decision is declined or the evidence found inadequate, ENTRY-W5 stays closed and the register row stays NOT_REACHED; the procedure to reverse a recorded opening is UNKNOWN (escalate).
- Escalation triggers: standard set; any EXIT-W2/3/4 evidence missing or unaccepted; evidence owner not named; DEC-04 unresolved; attempt to treat an agent attestation as the Operator decision.
- Agents and authority: `orchestrator` scaffolds the ticket and routes evidence (no commit); `igx-architect` writes the plan; `igx-reviewer` and `independent-quality-auditor` verify; the Operator decides; humans push and merge.

---

## Open items

Items on acceptance authority, record location, routing, G6 and live providers are resolved by HUB DEC-22..DEC-29 (see top of file).

1. RESOLVED: HUB section 10 (launch readiness, ticket reservations, stages L0-L10) now exists.
2. RESOLVED: HUB MP cites at or after line 3260 were renumbered +1 on 2026-12-04.
3. All write-sets, test commands, thresholds, owner paths (including the canonical Budget subsystem and the ExecutionAuthorityPolicy, MP:1330, 1540, 1834) are UNKNOWN until the W1-07 refinement records are accepted.
4. "Proper authority" for package acceptance and for the EXIT-W2/W3/W4 recordings is not named in MP:156; the EXIT-W* recording form is UNKNOWN (only EXIT-W9 has an owner, DEC-09).
5. DEC-04 boundary between W4-07 and W5-07 (which concurrency scope each declares, who owns cancellation propagation) cannot be resolved from MP; only W1-07 and the Operator can.
6. Identities of the independent rubric party (W3-03), the adjudicators (W4-05, W5-01) and any external party are UNKNOWN; DEC-10 requires naming them in the ticket before `Approved:`.
7. G6 applicability to W3-W5 packages is UNKNOWN (G6 is not referenced in MP:1020-1858).
8. The sealed baseline plan-quality artifact for W3-01 and the locked rubric/distractor sets for W5-01 are expected from W1-05/W1-06 but their content is UNVERIFIED.
9. T-IGX-130-C lifecycle states, record location and independent-verification requirement for GATE-II-CORE are inferred from T-IGX-079-G and DEC-10, not stated in MP (UNVERIFIED); the reversal procedure for a recorded gate opening is UNKNOWN.
10. Ticket numbers T-IGX-122..124 and 130-C (renumbered from 106..108 and 114-C) were free at 2026-12-04 under their former numbers by glob of `governance/tickets`; re-check at scaffold (glob of the whole tickets tree timed out once, the narrowed patterns returned none).

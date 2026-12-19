# Adaptive Harness Evolution — Requirements Traceability

**Roadmap:** [ADAPTIVE_HARNESS_EVOLUTION.md](ADAPTIVE_HARNESS_EVOLUTION.md) · **State:** [AHE_EXECUTION_REGISTER.md](AHE_EXECUTION_REGISTER.md) · **Archive:** [AHE_HISTORICAL_RECORDS.md](AHE_HISTORICAL_RECORDS.md)
**Baseline:** `2f24e3782b4235bf31318957131e948ca3049a60`

This document maps requirements; it creates none. The canonical source governs where wording differs.

Abbreviations: **AHE-A** = AHE architecture satellite; **AS** = ADAS architecture satellite; **PS** = ADAS plan satellite; **AH** = AHI architecture; **HUB** = AHI plan; **EP** = `agent-env/plans/archive/AHE_ROADMAP_EXECUTION_PLAN.md`; **RM1.3** = roadmap revision 1.3.

## 1. Mapping granularity and result

| Set | Granularity | Result |
|---|---|---|
| Roadmap 1.3 packages, deliverables, acceptance, wave exits, gates | Item by item | 9/9 waves, 44/44 packages, 8/8 gates (§8) |
| Mandatory ADAS plan obligations (00–50, 70, 90) | Item by item | 83 (00: 6, 10: 14, 20: 12, 30: 11, 40: 10, 50: 8, 70: 12, 90: 10) (§3) |
| AHE architecture | By section | §2 |
| ADAS architecture requirements without a complete plan row | Item by item as found | §4 |
| ADAS principles, closeout, AHI integrity obligations | Item by item | §5 |
| Operator decisions | Item by item | §6 |
| W1 and W2 plans, W1 correction specifications | By observable requirement | §7.1, §7.2 |
| EP, including OQ-01–28 and LG-01–16 | By obligation group; every OQ and LG classified | §7.3, §7.4 |

The AHE and ADAS architecture documents are mapped by section, not sentence by sentence. Every obligation in them stays binding through roadmap §4 whether or not it is repeated.

## 2. AHE architecture

| Original requirement | Canonical source | Roadmap package | Owner | Acceptance criterion | Evidence / residual |
|---|---|---|---|---|---|
| Capability vectors | AHE-A §5.3 | All waves (§2.1) | ADAS | Wave exits §12 | See register |
| Adaptive lifecycle | AHE-A §5.4 | W1–W6 (§2.2) | ADAS; Execution; Evaluation | §12 | W1 covers the bounded LAB subset |
| Five separate states | AHE-A §5.4; AHE-A §5.10 item 6 | All waves (§2.3) | ADAS; Governance | Wave exits §12; invariant negative tests (§5) | Selection outcome is not a candidate status; no new requirement |
| Configuration surfaces | AHE-A §5.5 | W1, W2, W5-04 (§2.4) | ADAS; capability owners | Admitted per wave only | W2: two surfaces |
| Propose–Probe–Compose | AHE-A §5.6 | W2-01–05 | ADAS | W2 exit | W2-02–05 open |
| Selection | AHE-A §5.7 | W1-04, W3-01–04 | ADAS; Evaluation | W3 exit | Open |
| Experience | AHE-A §5.8 | W4-01–05 (§7.4) | Memory; ADAS | W4 exit | Open |
| Resources | AHE-A §5.9 | W1, W5-01–05 (§7.3) | Execution; ADAS | W5 exit | Aggregate durable accounting unproven |
| Invariants | AHE-A §5.10 | All (§5) | All | Negative tests per package | Partial LAB evidence |
| Gates and AHI limitations | AHE-A §5.11, §5.12 | W6-01–06 (§7.6, §13) | AHI; Governance | W6 exit | AHI obligations open |
| Intelligence mapping II-W7-01–06 | AHE-A §5.13 | W8-02 | Intelligence | Each row cites W7 evidence | Open |
| Scenario Factory use | AHE-A §5.14 | W8-03, W8-04 | Scenario owners | No duplicate harness | Open |
| Research reference limits | AHE-A §5.15 | Exclusions §3 | — | No superiority claim | — |
| Reuse matrix AHE-R01–R23 | AHE-A §5.16 | All | Named owners | REUSE, WIRING, EXTEND, NEW | Pinned at `a4ff0130` |
| Contract names and package layout | AHE-A §5.17, §5.20, §5.21 | W1-01 | ADAS | §7.2 | Delivered, acceptance pending |
| Responsibility boundaries | AHE-A §5.18 | §6 | All | Owner acceptance | OD-AHE-02 |
| W1 loop, gate, limits, strategy, evaluator, selection, controller | AHE-A §5.19, §5.24–§5.29 | W1-02–04 | ADAS | W1 binding detail §9 | Integrated, acceptance pending |
| Archive and scope binding | AHE-A §5.22, §5.23 | W1-01 (§7.1, §7.2) | ADAS | Scoped reads, append-only, restart | Residuals in register |
| W1 behavioral witness | AHE-A §5.30 | W1-05 | ADAS; Execution | Positive and ten negatives | Partially argued rather than witnessed |
| Obligation status vocabulary | AHE-A §5.31 | §11 | ADAS | Six statuses | — |

## 3. ADAS plan obligations (item by item)

Acceptance text is copied from PS. AHI-ADAS-60 and 80 are optional and not mandatory AHE scope.

| Original requirement | Canonical source | Roadmap package | Owner | Acceptance criterion | Evidence / residual |
|---|---|---|---|---|---|
| 00.1 Add ADAS architecture satellite | PS:182 | AHE-W0-01 | ADAS (AHI) | Satellite exists and declares canonical AHI placement | ADAS plan status: Done |
| 00.2 Add canonical ADAS section to AHI hub | PS:183 | AHE-W0-01 | ADAS (AHI) | Hub links to satellite and states non-detached placement | ADAS plan status: Done |
| 00.3 Add Phase AHI-ADAS to plan hub | PS:184 | AHE-W0-01 | ADAS (AHI) | Plan hub lists phases AHI-ADAS-00 through AHI-ADAS-90 | ADAS plan status: Done |
| 00.4 Add ADR-ADAPT-002 | PS:185 | AHE-W0-01 | ADAS (AHI) | ADR accepted; rejects separate layer and Tier-3-only alternatives | ADAS plan status: Done |
| 00.5 Add enterprise contract/evidence/retention/active-registration detail | PS:186 | AHE-W0-01 | ADAS (AHI) | Satellite includes §13.0, §13.7, §19.1, §22.1 | ADAS plan status: Done |
| 00.6 Add implementation plan satellite | PS:187 | AHE-W0-01 | ADAS (AHI) | This document exists and mirrors ADAS architecture phases | ADAS plan status: Done |
| 10.1 Package skeleton `intergrax/runtime/adaptive/agent_design_search` | PS:203 | AHE-W1-01 | ADAS (AHI) | Importable package; no runtime side effects; `test_q16_import_side_effects_isolated` | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.2 `AdasOperationalEnvelope` | PS:204 | AHE-W1-01 | ADAS (AHI) | Schema version, audit IDs, approval IDs, trace/correlation, hashes, risk, retention fields | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.3 `AgentDesignObjective` | PS:205 | AHE-W1-01 | ADAS (AHI) | Tenant-scoped objective with baseline, target capability, budgets, approval mode | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.4 `AgentDesignSearchRun` | PS:206 | AHE-W1-01 | ADAS (AHI) | Search lifecycle record with generated candidates, costs, status, stop reason | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.5 `AgentCandidateDraft` | PS:207 | AHE-W1-01 | ADAS (AHI) | Typed draft + `test_draft_w1_absent_scaffold_fields`; **not** scaffold materialization (**AHI-ADAS-20**) | ADAS plan status: **LAB configuration-only delivered** / scaffold execution **not in B01** / acceptance **PENDING**. Formal W1 acceptance open |
| 10.6 `AgentCandidateRecord` + `AgentCandidateStatus` | PS:208 | AHE-W1-01 | ADAS (AHI) | `validate_w1_candidate_record_state`; promotion routing deferred (**AHI-ADAS-70+**) | ADAS plan status: **LAB delivered** / promotion lifecycle execution **not in B01** / acceptance **PENDING**. Formal W1 acceptance open |
| 10.7 `AgentCandidateEvaluationResult` | PS:209 | AHE-W1-01 | ADAS (AHI) | Evaluation contract fields; evaluator runner deferred (**AHI-ADAS-30**) | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.8 `AgentCandidateEvidenceBundle` | PS:210 | AHE-W1-01 | ADAS (AHI) | `compute_evidence_bundle_digest`, `verify_evidence_bundle_digest`; promotion evidence deferred | ADAS plan status: **LAB seal + digest delivered** / promotion-grade bundle assembly **not in B01** / acceptance **PENDING**. Formal W1 acceptance open |
| 10.9 `AgentDesignArchive` protocol | PS:211 | AHE-W1-01, AHE-W2-04 | ADAS (AHI) | Append, get, list by tenant/objective/status/lineage; no cross-tenant list by default | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.10 In-memory archive | PS:212 | AHE-W1-01, AHE-W2-04 | ADAS (AHI) | `InMemoryAgentDesignArchive` — tenant isolation and append-only semantics | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.11 SQLite archive | PS:213 | AHE-W1-01, AHE-W2-04 | ADAS (AHI) | `SQLiteAgentDesignArchive(db_path: Path)` — explicit caller path; **no** enforced LAB directory; production persistence residual | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.12 Archive lineage queries | PS:214 | AHE-W1-01, AHE-W2-04, AHE-W4-01 | ADAS (AHI) | Parent/child lineage in archive stores; later lifecycle query surfaces deferred | ADAS plan status: **LAB lineage delivered** / promotion lifecycle queries **not in B01** / acceptance **PENDING**. Formal W1 acceptance open |
| 10.13 Package exports | PS:215 | AHE-W1-01 | ADAS (AHI) | `__init__.py` exports contracts and stores | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 10.14 Unit tests for contracts and archive | PS:216 | AHE-W1-01 | ADAS (AHI) | `test_contracts.py`, `test_archive.py`, `test_sqlite_archive.py` — 359 tests @ `88b85392559783666c97878d6b620de7dc66517f` (**REPORTED / NOT_INDEPENDENTLY_VERIFIED**) | ADAS plan status: Delivered (W1-B01 LAB) / acceptance **PENDING**. Formal W1 acceptance open |
| 20.1 `AgentScaffoldBridge` protocol/facade | PS:239 | AHE-W2 (deferred) | ADAS (AHI) | Converts `AgentCandidateDraft` to existing scaffold invocation model | ADAS plan status: DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2). Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.2 Sandbox materialization path | PS:240 | AHE-W2 (deferred) | ADAS (AHI) | Candidate output under `build/adaptive_harness/agent_design_search/candidates/<candidate_id>` | ADAS plan status: DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2). Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.3 Scaffold pattern validation | PS:241 | AHE-W2 (deferred) | ADAS (AHI) | Allows only known scaffold/cognitive patterns unless registry declares extension | ADAS plan status: DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2). Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.4 Scaffold output manifest | PS:242 | AHE-W2 (deferred) | ADAS (AHI) | Captures files, hashes, contract ref, prompt refs, smoke test refs | ADAS plan status: DEFERRED_WITH_REASON (scaffold; OD-AHE-W2 D-2). Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.5 `AgentStaticGate` | PS:243 | AHE-W1-02, AHE-W2-01, AHE-W2-02 | ADAS (AHI) | Runs before evaluation; failed candidates archived with reason | ADAS plan status: IMPLEMENTED_PENDING_QUALIFICATION (configuration-only) / acceptance **PENDING** |
| 20.6 AgentContract validation | PS:244 | AHE-W2 (deferred) | ADAS (AHI) | Contract exists, schema valid, risk and max steps declared | ADAS plan status: NOT_STARTED (contract drafts are rejected, not validated). Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.7 Capability validation | PS:245 | AHE-W2-01 | ADAS (AHI) | Capability IDs are syntactically valid and allowed for objective | ADAS plan status: PARTIALLY_SATISFIED (declared capabilities rejected only) / acceptance **PENDING**. Configuration surfaces only |
| 20.8 Forbidden import/path checks | PS:246 | AHE-W2-01 | ADAS (AHI) | Blocks `applications.*`, runtime edits, direct PolicyEngine bypass, forbidden file paths | ADAS plan status: NOT_STARTED. Configuration part only; file/path part deferred (D-2) |
| 20.9 Tool policy validation | PS:247 | AHE-W2-01 | ADAS (AHI) | Candidate declares allowed/forbidden tools and no unmanaged tool access | ADAS plan status: PARTIALLY_SATISFIED (declared tool policy rejected only) / acceptance **PENDING**. Configuration surfaces only |
| 20.10 Smoke test presence check | PS:248 | AHE-W2 (deferred) | ADAS (AHI) | Generated candidate has smoke test or documented evaluation stub | ADAS plan status: NOT_STARTED. Deferred by D-2 (scaffold materialization); un-deferring is reserved (roadmap §14.2) |
| 20.11 Static gate result model | PS:249 | AHE-W1-02, AHE-W2-01, AHE-W2-04 | ADAS (AHI) | Structured result can be embedded into evidence bundle | ADAS plan status: IMPLEMENTED_PENDING_QUALIFICATION / acceptance **PENDING** |
| 20.12 Unit tests for bridge/gate | PS:250 | AHE-W1-05, AHE-W2-01 | ADAS (AHI) | Unsafe candidate fixtures rejected; safe scaffolded fixture passes | ADAS plan status: PARTIALLY_SATISFIED (`test_static_gate.py` only) / acceptance **PENDING**. Scaffold half deferred (D-2) |
| 30.1 `AgentCandidateEvaluator` facade | PS:272 | AHE-W1-03, AHE-W3-01 | ADAS; Evaluation | Runs candidate evaluation after static gate only | ADAS plan status: PARTIALLY_SATISFIED / acceptance **PENDING** |
| 30.2 Baseline runner adapter | PS:273 | AHE-W1-03, AHE-W3-01 | ADAS; Evaluation | Resolves baseline agent/candidate/current profile for comparison | ADAS plan status: PARTIALLY_SATISFIED (no production root execution port) / acceptance **PENDING** |
| 30.3 Candidate runner adapter | PS:274 | AHE-W1-03 | ADAS; Execution | Runs scaffolded candidate in isolated evaluation host | ADAS plan status: PARTIALLY_SATISFIED (configuration arm only; no scaffolded candidate) / acceptance **PENDING**. Configuration-only candidate runner; scaffolded runner deferred (D-2) |
| 30.4 Golden scenario adapter | PS:275 | AHE-W3-01, AHE-W3-03, AHE-W3-04 | ADAS; Evaluation | Candidate and baseline evaluated on same golden set | ADAS plan status: NOT_STARTED (dataset not consulted) |
| 30.5 Negative/adversarial scenario adapter | PS:276 | AHE-W3-01, AHE-W3-03, AHE-W3-04 | ADAS; Evaluation | Captures negative and adversarial pass rates | ADAS plan status: NOT_STARTED (rates synthesized) |
| 30.6 Cost/latency/token collection | PS:277 | AHE-W3-01, AHE-W5-01, AHE-W5-05 | ADAS; Evaluation; Execution | Metrics align with `HarnessOutcomeSignal` fields | ADAS plan status: PARTIALLY_SATISFIED / acceptance **PENDING** |
| 30.7 `compute_agent_candidate_utility()` | PS:278 | AHE-W1-04, AHE-W3-01, AHE-W5-02 | ADAS; Evaluation | Computes `U_agent` with quality/cost/latency/HITL/regression/complexity/novelty/transfer terms | ADAS plan status: PARTIALLY_SATISFIED (`compute_utility` reused; `compute_agent_candidate_utility` absent) / acceptance **PENDING** |
| 30.8 Evidence bundle assembly for evaluation | PS:279 | AHE-W1-04, AHE-W4-01 | ADAS (AHI) | Evaluation, static gate, cost/security results can be sealed | ADAS plan status: PARTIALLY_SATISFIED (no objective or dataset digest) / acceptance **PENDING**. Plan status text is stale on digests (C-8); register §4 |
| 30.9 Archive write after evaluation | PS:280 | AHE-W1-04, AHE-W4-02 | ADAS (AHI) | Candidate record updated with result, utility delta, failure reasons | ADAS plan status: PARTIALLY_SATISFIED (candidate snapshots archived; candidate execution failure or incomplete accounting returns a failed run with no further archive write) / acceptance **PENDING** |
| 30.10 Evaluation report CLI/helper | PS:281 | AHE-W3-04 | ADAS (AHI) | Prints best/worst candidates, deltas, cost summary, gate failures | ADAS plan status: NOT_STARTED |
| 30.11 Unit/integration tests | PS:282 | AHE-W1-05, AHE-W3-04 | ADAS (AHI) | Candidate vs baseline delta deterministic on fixtures | ADAS plan status: PARTIALLY_SATISFIED (evaluator and bridge unit tests) / acceptance **PENDING** |
| 40.1 `AgentDesignSearchController` | PS:304 | AHE-W1-02, AHE-W2-03, AHE-W2-04 | ADAS (AHI) | Executes objective → candidate → scaffold → gate → eval → archive loop | ADAS plan status: PARTIALLY_SATISFIED (no scaffold step) / acceptance **PENDING** |
| 40.2 `AgentDesignContext` | PS:305 | AHE-W2-01, AHE-W4-04 | ADAS (AHI) | Carries tenant, objective, baseline, archive history, budget, hooks | ADAS plan status: NOT_STARTED |
| 40.3 `AgentDesignSearchPolicy` | PS:306 | AHE-W1-03, AHE-W2-02, AHE-W2-03, AHE-W5-01 | ADAS; Execution | max iterations/candidates/costs/no-improvement/complexity enforced | ADAS plan status: PARTIALLY_SATISFIED (budget, deadline and cancel admission; no no-improvement or complexity limits) / acceptance **PENDING** |
| 40.4 Stop conditions | PS:307 | AHE-W2-03, AHE-W5-03 | ADAS (AHI) | Stops on budget, max candidates, no improvement, repeated gate failure, operator cancel | ADAS plan status: PARTIALLY_SATISFIED (budget, deadline, cancel, incomplete accounting) / acceptance **PENDING** |
| 40.5 Ranking and selection | PS:308 | AHE-W2-05, AHE-W3-04 | ADAS (AHI) | Ranks by utility delta with cost/regression penalties; preserves rejected candidates | ADAS plan status: PARTIALLY_SATISFIED (single-candidate comparative selection) / acceptance **PENDING** |
| 40.6 Search result model | PS:309 | AHE-W1-04, AHE-W2-04, AHE-W2-05 | ADAS (AHI) | Contains generated IDs, best candidate, stop reason, costs, report refs | ADAS plan status: PARTIALLY_SATISFIED (`AgentDesignSearchRun`; no separate result model) / acceptance **PENDING** |
| 40.7 `AgentDesignStrategy` protocol | PS:310 | AHE-W2-02, AHE-W4-04 | ADAS (AHI) | Strategy returns `AgentCandidateDraft`, never writes files directly | ADAS plan status: IMPLEMENTED_PENDING_QUALIFICATION / acceptance **PENDING** |
| 40.8 `RuleBasedVariantStrategy` | PS:311 | AHE-W1-02, AHE-W2-02 | ADAS (AHI) | Deterministic baseline strategy for tests and first MVP | ADAS plan status: IMPLEMENTED_PENDING_QUALIFICATION / acceptance **PENDING** |
| 40.9 `MetaAgentSearchStrategy` stub | PS:312 | AHE-W2-02 (tracked) | ADAS (AHI) | Interface only; no autonomous MAS agent yet | ADAS plan status: NOT_STARTED. Not implemented; W2 is rule-based only (D-3); no later delivering wave is decided |
| 40.10 Controller tests | PS:313 | AHE-W1-05, AHE-W2-03, AHE-W2-05 | ADAS (AHI) | Search flow archives every candidate and respects stop conditions | ADAS plan status: PARTIALLY_SATISFIED (controller and policy unit tests) / acceptance **PENDING** |
| 50.1 `AgentDesignHook` protocol | PS:335 | AHE-W4-01 | ADAS (AHI) | Hooks support search start, candidate generated, scaffolded, gate, eval, archive, rank, promotion request, stop | ADAS plan status: Planned |
| 50.2 Hook dispatcher | PS:336 | AHE-W4-01 | ADAS (AHI) | Ordered hook calls; structured failures; hooks cannot bypass gates | ADAS plan status: Planned |
| 50.3 Custom evaluator hook | PS:337 | AHE-W4-05 | ADAS (AHI) | Adds evaluator output but cannot mark unsafe candidate safe | ADAS plan status: Planned |
| 50.4 Custom ranker hook | PS:338 | AHE-W4-05 | ADAS (AHI) | Can adjust ranking within policy constraints | ADAS plan status: Planned |
| 50.5 `AgentDesignEvent` model | PS:339 | AHE-W4-01 | ADAS (AHI) | Event includes event_id, timestamp, tenant_id, objective_id, search_run_id, candidate_id, correlation_id, trace_id, actor | ADAS plan status: Planned |
| 50.6 Event emitter adapter | PS:340 | AHE-W4-01 | ADAS (AHI) | Reuses existing observability/event spine where possible | ADAS plan status: Planned |
| 50.7 Lifecycle event coverage | PS:341 | AHE-W4-01, AHE-W6-03, AHE-W6-05 | ADAS (AHI) | Emits events for search, candidate, promotion, verification, rollback milestones | ADAS plan status: Planned |
| 50.8 Hook/event tests | PS:342 | AHE-W4-01 | ADAS (AHI) | Hook failures safe-default to reject/archive or stop search | ADAS plan status: Planned |
| 70.1 `AgentCandidatePromotionRequest` | PS:389 | AHE-W6-01, AHE-W6-02 | ADAS; AHI; Governance | Captures candidate, evidence bundle, requested promotion modes, approver, rollback plan | ADAS plan status: Planned. Blocked for production by AHI integrity obligations |
| 70.2 Promotion gate adapter | PS:390 | AHE-W6-01, AHE-W6-02 | ADAS; AHI; Governance | Requires static gate, evaluation, archive, evidence bundle, approval by default | ADAS plan status: Planned. Blocked for production by AHI integrity obligations |
| 70.3 Shadow registration bridge | PS:391 | AHE-W6-03 | ADAS; AHI; Governance | Candidate can be routed to shadow evaluation without production traffic | ADAS plan status: Planned |
| 70.4 Canary allocation bridge | PS:392 | AHE-W6-03 | ADAS; AHI; Governance | Tenant allowlist / traffic percentage; no default broad rollout | ADAS plan status: Planned |
| 70.5 Human approval store/link | PS:393 | AHE-W6-01 | ADAS; AHI; Governance | Approval record included in evidence bundle | ADAS plan status: Planned |
| 70.6 Active registration mode A - registry pointer | PS:394 | AHE-W6-04 | ADAS; AHI; Governance | Active registry entry points to candidate/package ref; rollback pointer preserved | ADAS plan status: Planned |
| 70.7 Active registration mode E - tenant/application binding | PS:395 | AHE-W6-04 | ADAS; AHI; Governance | Binding links objective/candidate to tenant/application scope | ADAS plan status: Planned |
| 70.8 Optional modes B–D declarations | PS:396 | AHE-W6-01 | ADAS; AHI; Governance | Contract version, routing profile, materialization require explicit mode selection | ADAS plan status: Planned. Modes B–D are declarations only |
| 70.9 Rollback pointer model | PS:397 | AHE-W6-05 | ADAS; AHI; Governance | Previous active registration snapshot restored on failure | ADAS plan status: Planned |
| 70.10 Candidate verification target | PS:398 | AHE-W6-05 | ADAS; AHI; Governance | Verification loop can compare promoted candidate vs baseline | ADAS plan status: Planned |
| 70.11 Rollback integration | PS:399 | AHE-W6-05 | ADAS; AHI; Governance | Verification failure triggers rollback request and archives result | ADAS plan status: Planned |
| 70.12 Promotion tests | PS:400 | AHE-W6-05, AHE-W6-06 | ADAS; AHI; Governance | Cannot promote without approval/evidence/static gate/eval; rollback restores prior pointer | ADAS plan status: Planned |
| 90.1 Retention policy enforcement | PS:446 | AHE-W4-05, AHE-W6-06 | ADAS (AHI) | Archive respects `retention_policy`, risk class, tenant policy | ADAS plan status: Planned |
| 90.2 PII/secret scanning | PS:447 | AHE-W4-05, AHE-W6-06 | ADAS (AHI) | Scan on archive write, bundle seal, export; block/redact unsafe data | ADAS plan status: Planned |
| 90.3 Legal hold support | PS:448 | AHE-W4-05, AHE-W6-06 | ADAS (AHI) | Prevents compaction/purge while hold active | ADAS plan status: Planned |
| 90.4 Tenant deletion / purge workflow | PS:449 | AHE-W4-05, AHE-W6-06 | ADAS (AHI) | Tombstone + async purge with legal-hold exceptions | ADAS plan status: Planned |
| 90.5 Cross-tenant isolation tests | PS:450 | AHE-W4-05, AHE-W6-06 | ADAS (AHI) | No archive/evidence/search leakage across tenants | ADAS plan status: Planned |
| 90.6 Budget exhaustion tests | PS:451 | AHE-W5-01, AHE-W6-06 | ADAS; Execution | Search stops deterministically and archives stop reason | ADAS plan status: Planned |
| 90.7 Static gate bypass tests | PS:452 | AHE-W6-06 | ADAS (AHI) | Malicious candidates cannot pass via hooks/strategy | ADAS plan status: Planned |
| 90.8 Evidence export | PS:453 | AHE-W6-06 | ADAS (AHI) | Tenant-scoped export of sealed bundles and lineage | ADAS plan status: Planned |
| 90.9 Security review checklist | PS:454 | AHE-W6-06 | ADAS (AHI) | Checklist covers policy bypass, tool access, secrets, network, tenant isolation | ADAS plan status: Planned |
| 90.10 Closeout report | PS:455 | AHE-W6-06, AHE-W8-05 | ADAS (AHI) | ADAS enterprise readiness report under `build/adaptive_harness/agent_design_search` | ADAS plan status: Planned. Program closure §15 |

## 4. ADAS architecture requirements without a complete plan row

These are existing requirements in AS, not new commitments. PS has no or only a partial task row for them.

| Original requirement | Canonical source | Roadmap package | Owner | Acceptance criterion | Evidence / residual |
|---|---|---|---|---|---|
| ProcessPatternMiner as an objective source | AS:453-482 | W4-04 | ADAS; AHI | Per AS | No plan row |
| Operator override / request human review hook | AS:1021-1057 | W4-01, W6-01 | ADAS; Governance | Hook cannot bypass gates | No plan row |
| No hidden network access | AS:1352 | W2-01, W6-06 | ADAS | Rejection tested | No plan row |
| Rejected and rolled-back records not silently deleted within retention | AS:1217 | W4-05, W6-06 | ADAS | Retention test | No plan row |
| Failure handling: approval timeout, rollback failure, archive write failure | AS:1461-1486 | W6-01, W6-05, W1-01 | ADAS; Governance | Safe default (§7.5) | Partial |
| Operational envelope in six record types | AS:732 | W1-01 | ADAS | Per AS | Partial |
| Event fields including baseline agent and task class | AS:1065-1092 | W4-01 | ADAS | Required fields present | 50.5 omits two |
| Promotion thresholds | AS:1141-1149 | W6-01, W6-02 | ADAS; Governance | Per AS | Partial; no values set here |
| Separate shadow, canary and production approvals | AS:1282-1294 | W6-01, W6-03 | Governance | Per AS | Partial |
| Verification window and rollback triggers | AS:694-700, 1327-1335 | W6-05 | ADAS; AHI | Per AS | Partial |
| Maximum runtime cost regression and stop conditions | AS:1400-1416 | W5-01, W5-03 | ADAS; Execution | Per AS | Partial |
| Static checks: scenario mapping, prompt assets, schema | AS:1235-1238 | W2-01 | ADAS | Per AS | Partial |
| Per-run report and objective approval trace | AS:1423-1455 | W3-04, W6-01 | ADAS; Governance | Per AS | Partial |
| Retention per objective and compaction | AS:1210-1212 | W4-05, W6-06 | ADAS | Per AS | Partial |

## 5. ADAS principles, closeout and AHI integrity obligations

| Original requirement | Canonical source | Roadmap package | Owner | Acceptance criterion | Evidence / residual |
|---|---|---|---|---|---|
| Extend AHI; no parallel governance, scaffold, evaluation registry, policy engine or tracing | PS §3.1–3.3, §4 | All (§3, §6) | ADAS | No competing implementation | Ongoing |
| No direct production mutation | PS §3.4 | §5 invariant 9 | ADAS | Negative test | Ongoing |
| Evidence over declaration | PS §3.5 | W6-02, §11 | ADAS | Sealed evidence bundle | W1 LAB bundle only |
| Human approval by default for production promotion | PS §3.6 | W6-01 (§7.6) | Governance | Fails closed | Open |
| Tenant isolation by default | PS §3.7 | All (§7.1) | ADAS | Cross-tenant negatives | W1 LAB only |
| Budget before autonomy | PS §3.8 | W1, W2-02, W5-01 | ADAS; Execution | Budget policy before multiple candidates | W1 policy exists |
| Static gate before evaluation | PS §3.9 | W1-02, W2-01 | ADAS | Rejected candidates never run | Delivered for config |
| Verification before success | PS §3.10 | W6-05 | ADAS; AHI | Verification window passed | Open |
| Closeout: 10–70 complete; archive, gate, evaluation, bundle export, approval, rollback, hooks, optional Tier-2 MAS, lab wiring only, hardening | PS §9 | §15 closing paragraph; W6-06, W8-05 | ADAS | PS §9 criteria 1–11 | Open. Criterion 1 includes AHI-ADAS-60, which is optional (contradiction C-7) |
| Out of scope: RL training, fine-tuning, production mutation, runtime writes, high-risk auto-promotion, unsanitized cross-tenant learning, standalone layer | PS §4 | §3 | ADAS | Not delivered | — |
| AHI-PROMOTION-AUTHORITY-INTEGRITY | HUB:117-149; AH:787-825 | W6-01 | AHI | §7.6 | ACCEPTED / PLANNED |
| AHI-EVIDENCE-QUALIFICATION-INTEGRITY | HUB; AH | W6-02 | AHI | §7.6 | ACCEPTED / PLANNED |
| AHI-ACTIVATION-CONSISTENCY-INTEGRITY | HUB; AH | W6-04, W6-05 | AHI | §7.6 | ACCEPTED / PLANNED |

## 6. Operator decisions

| Decision | Source | Roadmap location | Owner | Effect kept | Residual |
|---|---|---|---|---|---|
| OD-AHE-01 | RM1.3 decision register | Header, §14.1 | Operator | Approves revision 1.3 only | Revision 2.0 not covered |
| OD-AHE-02 | RM1.3 boundary table | §6, §14.1 | Operator | Boundaries | — |
| OD-AHE-03 | T-IGX-093-A | §14.1 | Operator | W1-B01 scope, no promotion | — |
| OD-AHE-04 | PLAN_T-IGX-093-B | §14.1; archive Part B | Operator | Exception for four commits only | Not extended |
| OD-AHE-05 | T-IGX-093-B | §14.1 | Operator | Variant A; INTERNAL classification of LAB archive | — |
| OD-AHE-07 | T-IGX-093-C | §14.1; archive | Operator | Coverage only | — |
| OD-AHE-08 | T-IGX-093-D | §10, §12 W1, §14.1 | Operator | W1-02–05 LAB; W1-01 acceptance before closure | Formal acceptance open |
| OD-AHE-W1-CLOSURE-01 | T-IGX-093-A | §14.1; archive | Operator | Publication and recovery only | — |
| OD-AHE-W1-DELIVERY-RECOVERY-01 | T-IGX-093-D | §14.1; archive | Operator | Delivery mode, gates kept | — |
| OD-AHE-W2 option A, staged | T-IGX-105-A | §9 W2, §10 | Operator | Staged config-only LAB; later stages after preceding acceptance and W1 formal acceptance | Open |
| D-1 → D-1′ | PLAN_T-IGX-105-A §1 | §9 W2 | Operator (D-1); coordinating session under OP-5 (D-1′) | `merge_strategy`, `max_parallel_nodes` ∈ {1,2,4} | — |
| D-2 | same | §9 W2 | Operator | Scaffold deferred | Reserved |
| D-3 | same | §9 W2 | Operator | Deterministic rule-based proposals only; no model calls | — |
| D-4 | same | §9 W2 | Operator | ≤3 candidates (2+1), ≤4 roots, 1 iteration, width 2, finite tokens, cost, deadline | — |
| OP-4 | PLAN_T-IGX-105-A §1.2 | §14.1 | Operator | Record of W2 decision | — |
| OP-5 | PLAN_T-IGX-105-A §1.3 | §14.1 | Operator | Planning only; defaults grant no authority | — |
| F-AHE-01 waiver | RM1.3 | §13 AHE-G0; archive | Operator | Original scope only | Not extended |

D-4 and the other W2 numbers limit one product search at runtime. They are not limits on development sessions, agents or tickets.

## 7. W1 and W2 plans, execution plan

Approved plans and the W1 correction specifications are sources of the product, compatibility and qualification contracts below, not of orchestration. EP is a planning record.

### 7.1 W1 contracts and regression behavior

| Original requirement | Source | Roadmap package | Disposition |
|---|---|---|---|
| LAB, config-only, 1 candidate, 1 iteration, 2 roots | PLAN_T-IGX-093-A | W1-02, W1-03 | Roadmap §9 W1 |
| Approval reference from a caller grants no authority | PLAN_T-IGX-093-A | W1-01 | Roadmap §7.1, invariant 11 |
| Deeply immutable sealed SHA-256 bundles; scoped reads; append-only; no lineage cycles; no purge or migration in W1 | PLAN_T-IGX-093-A | W1-01 | AHE-A §5.22; §7.2 |
| Unknown consumption never zero | PLAN_T-IGX-093-A; EP W3, W5 | W1, W3-01, W5 | §7.3 |
| Cancelled search selects and seals nothing; baseline dispatch and dataset mismatch rejected before dispatch; unmeasured tokens or uncovered category block selection; selection needs positive delta not below the minimum; admission context authoritative | T-IGX-135-A | W1-03, W1-04 | AHE-A §5.28, §5.29; §7.3. Per-scenario inputs are not delivered (register) |
| Canonical metric names preserved; identity invariants hold across snapshots | PLAN_T-IGX-093-A | W1-01, W1-04 | §9 W1 |
| Package import causes no provider call, execution dispatch, promotion or database initialization; existing tests are not weakened | PLAN_T-IGX-093-A | W1-01 | §9 W1 |
| Regression families: focused ADAS unit and integration; adjacent adaptive runtime; experiment workflow and persistence; evaluation and comparative evidence; execution budget (61 modules) | T-IGX-093-D test contract; OD-AHE-08 | W1-05 | §9 W1. Results are state, see register |
| Baseline accounting failure is failed (not cancelled or completed) with one real root, abstention, accounting reason and baseline identity | AHE-0004 R01 | W1-03 | §9 W1 preserved behavior |
| Candidate accounting failure never looks successful: two distinct roots, failed, abstention, references kept | AHE-0004 R02 | W1-03 | §9 W1 |
| Search-wide observations and dispatch count stay truthful after a second-arm failure; no third admission, no synthetic debit | AHE-0004 R03 | W1-03 | §9 W1 |
| Fully evidenced behavior unchanged: selected evidence survives restart, exact accounting, abstention distinct from failure, caps, no promotion | AHE-0004 R04; AHE-0005 R05 | W1-03–05 | §9 W1 |
| Cancellation after the baseline stays cancelled and keeps baseline evidence; no candidate dispatch | AHE-0005 R01 | W1-03 | §9 W1 |
| Deadline, budget, ledger or unknown-accounting admission rejection is failed with its reason, not cancelled; truthful references | AHE-0005 R02, R03 | W1-03 | §9 W1 |
| Arm, proposal and bridge failures end failed with truthful references and accounting; a ledger failure keeps its cause as exception type name only, no message | AHE-0005 R06 and architecture contract | W1-03 | AHE-A §5.25, §5.29; §9 W1 |
| No sealed evidence bundle on any failure or rejection path | AHE-0005 R02 and architecture contract | W1-03 | §9 W1 |
| No selected or falsely evaluated successful snapshot and no sealed successful cost claim after a candidate accounting failure | AHE-0004 R02 | W1-03 | §9 W1 |
| Every §5.30 row has a witness test, a cited AHE-0004 test or a written certifier argument | AHE-0005 R04 | W1-05 | §9 W1 witness |

### 7.2 Approved W2 plan

| Original requirement | Source | Roadmap package | Disposition |
|---|---|---|---|
| W2 models separate; W1 digests and rows unchanged | T-IGX-132-A | W2 | §9 W2 |
| Trusted-evidence delta reaches effective configuration before use | PLAN_T-IGX-105-A | W2 | §9 W2 |
| ADAS-only change; no new engine, budget or promotion authority; D-4 caps | PLAN_T-IGX-105-A §4 | W2 | §9 W2; §5 |
| Tenant and workspace isolation negatives and W6-control negatives (foreign scope, poisoned draft, gate bypass) without claiming AHI-ADAS-90; no ADAS phase closed by W2 | PLAN_T-IGX-105-A §4 | W2 | §9 W2; §3 of this document |
| Domain delta rejected for another task class or foreign tenant; a domain change cannot be declared invariant; excluded surface rejected with a structured rule ID | PLAN_T-IGX-105-A §5 W2-01 | W2-01 | §9 W2 |
| Distinct candidates up to the cap; duplicate and baseline-equivalent not proposed; over-cap rejected; each gated, rejections archived; `max_parallel_nodes` outside {1,2,4}, boolean or unset rejected | PLAN_T-IGX-105-A §5 W2-02 | W2-02 | §9 W2. AHI-ADAS-40.9 stays unimplemented and tracked |
| Per-arm reservation and reconciliation; parallel reservations never exceed the aggregate | PLAN_T-IGX-105-A §5 W2-03, §6 | W2-03 | §9 W2 |
| One unknown-accounting arm blocks new admission; AHE-0004 R01–R04 integrity generalized to N arms, never weakened | PLAN_T-IGX-105-A §5 W2-03 | W2-03 | §9 W2; §7.3 |
| Comparability binding (task input, dataset, model settings, per-arm envelope) fails closed; distinct root IDs, no shared state | PLAN_T-IGX-105-A §5 W2-03 | W2-03 | §9 W2 |
| Sequential and parallel execution yield equivalent evidence | PLAN_T-IGX-105-A §5 W2-03 | W2-03 | §9 W2 |
| Cancellation or deadline stops dispatch and keeps dispatched references; repeated gate failure stops; no-improvement stop deterministic only (value-based is W5) | PLAN_T-IGX-105-A §5 W2-03 | W2-03, W5 | §9 W2 |
| Per-arm child grants, serial reconciliation, only trial execution parallel, no ledger change; concurrent durable-ledger use needs the owner | PLAN_T-IGX-105-A §6 | W2-03 | Reservation rule in §9 W2 and owner boundary in §6; the grant mechanism stays with the plan |
| Same-field conflict, unevaluated or unsupported parent, cross-tenant, cross-objective or cross-baseline parents rejected | PLAN_T-IGX-105-A §5 W2-04 | W2-04 | §9 W2 |
| Composite digest order-independent with new identity; multi-parent lineage immutable, acyclic, scope-bound, survives restart; single-parent lineage kept | PLAN_T-IGX-105-A §5 W2-04 | W2-04 | §9 W2 |
| Composite needs its own validation and evaluation; parent success does not transfer | PLAN_T-IGX-105-A §5 W2-05 | W2-05 | §9 W2 |
| Ranking keeps rejected candidates and abstains; regressing composite rejected (best single or baseline kept); exhausted budget means no composite selection; reuses `AgentCandidateEvaluator` | PLAN_T-IGX-105-A §5 W2-05 | W2-05 | §9 W2; reuse of Evaluation in §6 |
| Positive witness: propose, probe, compose, select, restart | PLAN_T-IGX-105-A §5 W2-05 | W2-05 | §9 W2 qualification |
| Separate W2 models; W1 models gain no fields; composite parents in an additive SQLite side table without altering existing tables; W1 databases readable | PLAN_T-IGX-105-A §7 | W2-04 | §9 W2 compatibility |
| W1 profile behavior, serialized records, bundle digests and SQLite archive rows readable and identical; W1 tests not weakened or deleted | PLAN_T-IGX-105-A §4, §7 | W2 | §9 W2; §9 W1 |
| Stage entry conditions: AHE-0004 acceptance first; formal W1 acceptance before multiple-candidate search and composition | PLAN_T-IGX-105-A §8; OD-AHE-W2 | W2 | §10 |
| Batch names, other entry checks (F-AHE-05, R-10 and R-11 judgements, cancel residual) and proposed test node names | PLAN_T-IGX-105-A §5, §8 | — | Staging and proposals; the delta-reaches-configuration witness is kept (§9 W2) |
| Tenant-isolation verdict on multi-parent lineage; CI run collecting ADAS tests or recorded acceptance of replay evidence; execution-budget set without narrowing; regression CI and enterprise audit; independent certification of the W2 exit | PLAN_T-IGX-105-A §8, §9 | W2 | §9 W2 qualification; §11 |

### 7.3 Execution plan, waves W3–W8

| Original requirement | Source | Roadmap package | Disposition |
|---|---|---|---|
| W3: same golden set for both arms; mandatory failure not offset by utility; real evaluation run references; order invariance; abstain on insufficient evidence; tie keeps baseline | EP §2.3 | W3-01–04 | Covered by AHE-A §5.7, §5.28 and §5, §7.3 |
| W3: sealed blinding map; proposer does not assess own candidate | EP §2.3 | W3-02, W3-03 | Planning proposal; origin-blind assessment is binding, these mechanisms are not |
| W4: provenance required; no permission from experience; explicit write failure; unverified outcome not trusted; stale, poisoned, counterexample, deletion, legal hold, secrets | EP §2.4 | W4-01–05 | §7.4, §7.5, AHI-ADAS-90 |
| W5: proposal and assessment calls charged; deterministic stop; no expansion beyond authorized aggregate or on unknown accounting; recommendation is not activation | EP §2.5 | W5-01–05 | §7.3, §2.3 |
| W5: zero successes reported as undefined cost | EP §2.5 | W5-05 | Planning proposal |
| W6: no self-approval; no external effect in shadow; CAS and fencing; idempotent activation; rollback and restart lineage; tenant-scoped export | EP §2.6 | W6-01–06 | §5, §7.6, AHI-ADAS-70, 90 |
| W6: canary tenant allow-list; no default broad rollout | EP §2.6 | W6-03 | Follows AS canary requirements; named mechanisms are planning proposals |
| W7: pinned protocol, holdout unreadable by search, negative results kept, product fix restarts affected arms | EP §2.7 | W7-01–06 | Protocol pinning, holdout and negative findings are binding (§9, §12); the restart rule is a planning proposal |
| W7: real root execution composition | EP §2.7; PLAN_T-IGX-105-A | W7 | §10, §14.2 |
| W8: stable public surface, old records readable, consumers import no private module | EP §2.8 | W8-01 | "Stable contracts" binding; test names are proposals |
| Proposed write sets, test names, gate commands, 33 batches, effort table | EP | — | Not requirements (archive Part C) |

### 7.4 Classification of OQ-01–28 and LG-01–16 (EP §3, §4)

All OQ rows are `ADOPTED (OP-5)` planning defaults that grant no authority; LG rows are sentence templates, not recorded authorizations. The classification adds no normative force: a binding item binds only through the other source named.

**1. Binding product requirements**

| ID | Content | Binding through |
|---|---|---|
| OQ-05 | Witness gaps for §5.30 | AHE-A §5.30; AHE-0005 R04 |
| OQ-06 | Real root composition before W7 (the W1 remediation split is staging) | §10 W7; register R-11 |
| OQ-07 | New digests must not alter W1 digests | PLAN_T-IGX-105-A §4, §7 |
| OQ-08 | CI collects ADAS tests, or replay evidence is formally accepted | PLAN_T-IGX-105-A §9 |
| OQ-10 | `max_parallel_nodes` values {1,2,4} | Superseded by the approved W2 plan and D-1′ |
| OQ-12 | Separate W2 models, additive persistence | PLAN_T-IGX-105-A §7 |
| OQ-13 | Per-arm reservation within the existing budget authority; ledger change needs its owner (the grant mechanism stays with the plan) | PLAN_T-IGX-105-A §6 |
| OQ-16 | AHI-ADAS-60 and 80 outside mandatory scope | ADAS plan mandatory set; roadmap §3 |
| OQ-20 | ADAS holds references, Memory holds knowledge | AHE-A; §6, §7.4 |
| OQ-26 | Consumer owners write consumer code | AHE-A; §6, §10 W8 |
| OQ-27 | Regression inventory is never narrowed | OD-AHE-08; PLAN_T-IGX-105-A §9 |

**2. Authorization constraints in force** — the decision stays with the named owner or the Operator and none of these is recorded as given by the template.

| ID | Decision required | In force through |
|---|---|---|
| OQ-18 | Live model assessment needs spend authorization (the deterministic LAB assessor is a proposal) | Cost escalation rule of `agent-env/rules/intergrax-core.md` |
| OQ-23 | No production canary or activation | OD-AHE-08, OD-AHE-W2; roadmap §14.2 |
| OQ-24 | W7 thresholds need Architect approval (the 60-task draft is a proposal) | Roadmap §14.2 |
| LG-04 | Commissioning of the independent certifier | Roadmap §14.2 |
| LG-06 | G6/IIAC verdict authority | Roadmap §14.2 |
| LG-07 | F-AHE-08 disposition | Roadmap §14.2 |
| LG-08 | Disposition of the `96079e545` metadata noncompliance | Roadmap §14.2 |
| LG-11 | Memory persistence and trusted publication | Roadmap §14.2 |
| LG-12 | AHI integrity obligations and shared-path changes | Roadmap §14.2 |
| LG-13 | Frozen benchmark protocol and spend ceiling | Roadmap §14.2; spend: cost escalation rule of `agent-env/rules/intergrax-core.md` |
| LG-14 | Consumer-owner authorization and program acceptance | Roadmap §14.2 |
| LG-15 | Gate acceptance G2–G7 | Roadmap §12, §13 |
| LG-16 | Execution-owner ticket for the real root composition (R-11) | Roadmap §14.2 |

**3. Unapproved technical proposals**

| ID | Proposal |
|---|---|
| OQ-15 | Scaffold deferral through W8 (D-2 defers it for W2 only) |
| OQ-17 | Model-driven proposal off through W6 (binding for W1 and W2 only, by their own scope) |
| OQ-19 | Blinding map custody in the ADAS archive |
| OQ-21 | Placement of hooks and events across batches |
| OQ-22 | Strict W4-then-W5 order |
| OQ-25 | W7 harness location |

**4. Historical orchestration instructions**

| ID | Instruction | What survives, from other sources |
|---|---|---|
| OQ-01 | Replay mode after rebase | Certification on the exact candidate stays (§11) |
| OQ-02 | CP03 partial handling | A partial result is not a PASS |
| OQ-03 | Ticket split for owner fixes | Owner boundaries stay (§6) |
| OQ-04 | Batch for the cancel residual | The cancel behavior itself is binding (§9 W1) |
| OQ-09 | W1 audit profile | Verdict authority is LG-06 |
| OQ-11 | Publication mode | — |
| OQ-14 | One ADAS sub-phase per PR | — |
| OQ-28 | Certification cadence | Independent certification itself is binding (§11, §12) |
| LG-01 | Owner fixes for 11 failing nodes | No waiver or test weakening |
| LG-02 | Launch of W1-B03 | — |
| LG-03 | CI ticket launch | CI collection: OQ-08; existing tests are not weakened (§9 W1) |
| LG-05 | Per-candidate push, PR and merge sentence | Current publication rules are those of the Execution Environment |
| LG-09 | Plan digest approval per W2 batch | Staged entry conditions stay (OD-AHE-W2, §10) |
| LG-10 | Digest and batch authorization per wave | No wave is authorized by the roadmap; each needs its own authority |

## 8. Roadmap 1.3 to 2.0

| Revision 1.3 content | Revision 2.0 location |
|---|---|
| W0–W8 package tables | §9, text unchanged except the status word "pending" removed from AHE-W0-01 (status is in the register) |
| Wave exit sentences | §12, extended only with requirements already recorded (W1-01 formal acceptance, W2 witness, independent acceptance) |
| Gates AHE-G0–G7 | §13; status in register |
| No closure section; definition of done | §15 restates §11–§13; it adds no criterion |
| W6 security note; W7 pilot proposal | §9 W6, §9 W7 |
| ADAS traceability matrix, W1 boundary | §3 here; §9 |
| Execution rules and definition of done | §11; procedure in archive Part C |
| Status, decisions, qualification, waiver, noncompliance, findings, W1 contract, SHA bindings, publication units | Archive Part A verbatim; current state in register |

## 9. Contradictions found, not resolved

| ID | Contradiction |
|---|---|
| C-1 | AS §30 sub-identifiers differ from PS for phases 00 and 50–90; AS:1553 makes PS authoritative only for 10–40 |
| C-2 | PS:154 maps the evidence bundle to 70.6, while 70.6 is active registration mode A |
| C-3 | HUB:94 contains a broken link |
| C-4 | AS:956 uses a `VERIFIED` state absent from the status enum |
| C-5 | AS:1849, AHE-A and PS:58 differ on the pre-implementation audit state |
| C-6 | AH:827 calls ADAS planned while AH:758 records a LAB subset |
| C-7 | PS §9 requires phases 10–70 for enterprise readiness although AHI-ADAS-60 is optional |
| C-8 | PS:279 says the evidence bundle has no objective or dataset digest; both are present in code at the baseline |

Resolution belongs to the owners of those documents; none was edited.

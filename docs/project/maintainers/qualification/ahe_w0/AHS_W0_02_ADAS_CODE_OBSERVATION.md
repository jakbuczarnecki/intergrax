# AHS-W0-02: ADAS code-versus-status observation (83 mandatory obligations)

Specification: `docs/project/maintainers/delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md` (AHS-W0-02; contract C-DOC; evidence V-DOC; H3, H4, H8, H14, H15; RC-1, RC-2).

## Binding

- Observed SHA (single SHA for every row): `d977435723d787569f4cf8fb4230946a907b0a7f` (`origin/development` when this file was written). All paths and line numbers below are at that SHA.
- The execution register observes code at `c85c884a1` (RC-2); this file replaces that observation for the 83 obligations only. It changes no register, no status and no specification text.
- This file is evidence for the register owners. It records **no** acceptance and **no** qualification status (H14). Statuses change only when a register owner cites this file (H15).

## Method and limits

- Canonical list: `plans/satellites/AHE_REQUIREMENTS_TRACEABILITY.md` section 3 (TR, copied from the ADAS plan satellite PS). Counted by row id: **83** (00:6, 10:14, 20:12, 30:11, 40:10, 50:8, 70:12, 90:10), equal to specification section 1.12 and AHE-A. No discrepancy in count or in per-phase split. AHI-ADAS-60 and 80 are optional and not in the 83 (TR section 3 preamble).
- "Recorded" is the TR section 3 status column (ADAS plan status), which the register (REG section 1, 3.1, 4) repeats at package level. REG carries no per-obligation status.
- Path prefixes: `P` = `intergrax/runtime/adaptive/agent_design_search`; `UT` = `tests/unit/runtime/adaptive/agent_design_search`; `IT` = `tests/integration/runtime/adaptive/agent_design_search`.
- Wiring: "host" means a caller outside the package in `intergrax/`, `agents/` or `applications/`. Searched with `grep -rn agent_design_search --include=*.py intergrax agents applications`: the only hit outside the package is the path string `intergrax/platform/enterprise_audit/impact_map.py:335` (an impact map, not a caller). Other importers are `scripts/qualification/*` and tests. So **no ADAS symbol has a host caller**; every "in-package" wiring below is LAB wiring only. "Caller" lists the in-package non-test caller.
- Observed codes: `DOC` documentation present; `LAB-WIRED` code present, tested, called by an in-package controller, no host caller; `LAB-UNWIRED` code present and tested, no non-test caller even in-package; `PARTIAL`; `ABSENT` (no symbol found by name search and file read); `DEFERRED` (absent by D-2).
- This is a static observation at one SHA. No test was run for it; "tests" names files that exercise the symbol (found by symbol grep), not pass results.

## Observation table

### Phase 00 (documentation)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 00.1 | `docs/project/architecture/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` | n/a | none | DOC | Done | N |
| 00.2 | `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md:371` section ADAS; line 375 states non-production | n/a | none | DOC | Done | N |
| 00.3 | `docs/project/maintainers/plans/ADAPTIVE_HARNESS_INTELLIGENCE.md:102-111` phases AHI-ADAS-00..90 (60 and 80 included) | n/a | none | DOC | Done | N |
| 00.4 | `docs/project/technical/adr/entries/2026-06-22/ADR-ADAPT-002.md` (Status Accepted; rejects separate layer, lines 35-36 reject Tier-3-only) | n/a | none | DOC | Done | N |
| 00.5 | satellite headings 13.0 (:709), 13.7 (:902), 19.1 (:1204), 22.1 (:1305) in the architecture satellite above | n/a | none | DOC | Done | N |
| 00.6 | `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` | n/a | none | DOC | Done | N |

### Phase 10 (contracts and archive)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 10.1 | `P/__init__.py` (package import) | in-package only; host none | `UT/test_sqlite_archive.py::test_q16_import_side_effects_isolated` | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.2 | `P/contracts.py:450 AdasOperationalEnvelope` | built by `search_controller.py`, `w2_search.py` callers; host none | UT test_contracts, test_static_gate, test_search_controller; IT test_minimum_adaptive_loop | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.3 | `P/contracts.py:786 AgentDesignObjective` (W2 variant :888) | controllers consume; host none | UT test_contracts, test_search_controller, test_w1_audit_witnesses; IT test_minimum_adaptive_loop | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.4 | `P/contracts.py:968 AgentDesignSearchRun` | `search_controller.py` creates; host none | UT test_contracts, test_experience; IT test_minimum_adaptive_loop | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.5 | `P/contracts.py:1058 AgentCandidateDraft` (W2 :1145); `scaffold_pattern: None` fields :1074, :1209 | strategies produce drafts; host none | UT test_contracts, test_static_gate, test_hooks | LAB-WIRED (configuration-only) | LAB configuration-only, scaffold not in B01, acceptance PENDING | N |
| 10.6 | `P/contracts.py:320 AgentCandidateStatus`, `:1191 AgentCandidateRecord`; promotion states exist (`SHADOW`, `CANARY`, `PROMOTED`) and are driven by `promotion_bridge.py:82-84` | archive writes in controllers; promotion by bridge (LAB, no host) | UT test_contracts, test_archive, test_w6_promotion | LAB-WIRED; promotion lifecycle now executable in LAB | LAB delivered, promotion lifecycle execution not in B01 | Y: record states "promotion lifecycle not in B01"; code at this SHA has it (W6, LAB, no host) |
| 10.7 | `P/contracts.py:1436 AgentCandidateEvaluationResult` | built by `candidate_evaluator.py` | UT test_contracts, test_archive, test_w5_stopping_and_economics | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.8 | `P/contracts.py:1899 AgentCandidateEvidenceBundle`, `:2279 compute_evidence_bundle_digest`, `:2159 validate_sealed_terminal_evidence_bundle`; promotion-grade loading `promotion_evidence.py:48 load_promotable_bundle` | controllers seal; bridge loads (LAB) | UT test_contracts, test_archive, test_w1_gap_closure, test_w6_promotion; IT test_w1_section_530_witnesses | LAB-WIRED; promotion-grade assembly partly present | LAB seal+digest delivered, promotion-grade assembly not in B01 | Y: stage-aware promotion evidence loading exists (`promotion_evidence.py`), evidence completeness per stage depends on AHI owner (AHS-XP-05) |
| 10.9 | `P/archive.py:108 AgentDesignArchive` (Protocol) | used by all controllers and bridge | UT test_archive | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.10 | `P/archive.py:481 InMemoryAgentDesignArchive` | tests and LAB wiring only; host none | UT test_archive, test_w2_search | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.11 | `P/sqlite_archive.py:84 SQLiteAgentDesignArchive` | no non-test caller (constructed by callers of the package); host none; STATE-X classification not rechecked here | UT test_sqlite_archive, test_experience; IT test_minimum_adaptive_loop | LAB-UNWIRED (library class) | Delivered LAB, acceptance PENDING | N |
| 10.12 | `P/archive.py:108-183` protocol methods `get_child_candidates`, `get_parent_candidate`, `get_candidate_history`, `get_deployment_history`, `append_deployment_state`; `:247 would_create_lineage_cycle` | controllers and bridge use history; host none | UT test_archive, test_sqlite_archive, test_w6_promotion, test_w6_legacy_data | LAB-WIRED; promotion lifecycle queries exist | LAB lineage delivered, promotion lifecycle queries not in B01 | Y: deployment-history queries now exist |
| 10.13 | `P/__init__.py` exports contracts, archive, hooks, events | n/a | `UT/test_sqlite_archive.py::test_q16_import_side_effects_isolated` (import only) | LAB-WIRED | Delivered LAB, acceptance PENDING | N |
| 10.14 | `UT/test_contracts.py`, `UT/test_archive.py`, `UT/test_sqlite_archive.py` | n/a | those files | LAB-WIRED | Delivered LAB, acceptance PENDING | N |

### Phase 20 (static gate; scaffold deferred)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 20.1 | no `AgentScaffoldBridge` symbol in `P/` | n/a | none | DEFERRED | DEFERRED_WITH_REASON (D-2) | N |
| 20.2 | none (contracts hold `scaffold_output_ref: None`, `contracts.py:1081`) | n/a | none | DEFERRED | DEFERRED_WITH_REASON | N |
| 20.3 | none | n/a | none | DEFERRED | DEFERRED_WITH_REASON | N |
| 20.4 | none | n/a | none | DEFERRED | DEFERRED_WITH_REASON | N |
| 20.5 | `P/static_gate.py:64 AgentStaticGate` (`validate_candidate` :151, `validate_w2_candidate` :244) | callers `search_controller.py:81,264,282`, `w2_search.py`, `composition.py`; host none | UT test_static_gate, test_w2_search, test_search_controller; IT test_minimum_adaptive_loop | LAB-WIRED | IMPLEMENTED_PENDING_QUALIFICATION (configuration-only) | N |
| 20.6 | none; `static_gate.py:204` rejects non-empty `contract_draft`, `prompt_assets`, `tool_policy`, `capabilities` | gate callers as 20.5 | UT test_static_gate | ABSENT (rejection only) | NOT_STARTED | N |
| 20.7 | `P/static_gate.py:204` rejects declared capabilities; `target_capability` binding in baseline checks | gate callers as 20.5 | UT test_static_gate | PARTIAL | PARTIALLY_SATISFIED (rejection only) | N |
| 20.8 | none (no forbidden import or path check) | n/a | none | ABSENT | NOT_STARTED | N |
| 20.9 | `P/static_gate.py:204` rejects declared `tool_policy`; `UT/test_static_gate.py:468` W2 `tool_policy` not admitted | gate callers as 20.5 | UT test_static_gate | PARTIAL | PARTIALLY_SATISFIED (rejection only) | N |
| 20.10 | none | n/a | none | DEFERRED | NOT_STARTED, deferred D-2 | N |
| 20.11 | `P/static_gate.py:43 StaticGateDecision`; `contracts.py:1826 adas_static_gate_verdict` | gate callers as 20.5 | UT test_static_gate | LAB-WIRED | IMPLEMENTED_PENDING_QUALIFICATION | N |
| 20.12 | `UT/test_static_gate.py` only (no bridge tests, bridge absent) | n/a | `UT/test_static_gate.py` | PARTIAL | PARTIALLY_SATISFIED | N |

### Phase 30 (evaluation)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 30.1 | `P/candidate_evaluator.py:75 AgentCandidateEvaluator` | callers `search_controller.py`, `w2_search.py`; host none | UT test_candidate_evaluator, test_w1_audit_witnesses | LAB-WIRED | PARTIALLY_SATISFIED | N |
| 30.2 | `P/experiment_bridge.py:63 AdasRootExecutionPort` (Protocol), `:79 AdasExperimentBridge`; only protocol and test ports (REG R-11); `intergrax/runtime/execution/harness_task_execution_port.py:56` is a different host-task interface | bridge called by controllers; no production root port | UT test_experiment_bridge, test_w1_gap_closure | PARTIAL (no production root port) | PARTIALLY_SATISFIED | N |
| 30.3 | `candidate_evaluator.py` configuration arm via `AdasExperimentBridge` | as 30.2 | UT test_candidate_evaluator, test_experiment_bridge | PARTIAL | PARTIALLY_SATISFIED | N |
| 30.4 | `P/contracts.py:1380 derive_adas_evaluation` reads `dataset.scenarios`; golden = scenarios without negative or adversarial tag; `golden_pass_rate` set from `EvalRun` outcomes | called by `candidate_evaluator.py:207` and sealed-bundle validation | UT test_contracts, test_w1_audit_witnesses (`golden_pass_rate`) | PARTIAL (dataset consulted, rates derived from real eval run) | NOT_STARTED (dataset not consulted) | Y: recorded status is stale; C-8 class (stale plan text) |
| 30.5 | same function: negative and adversarial rates from tagged scenarios; missing mandatory coverage fails the evidence | as 30.4 | UT test_contracts, test_w1_audit_witnesses, test_w5_stopping_and_economics | PARTIAL (rates derived, not synthesized) | NOT_STARTED (rates synthesized) | Y: same as 30.4 |
| 30.6 | `candidate_evaluator.py:169-171` cost, latency, tokens taken only from measured values; unmeasured stays `None` (`:143` test) | as 30.1 | UT test_candidate_evaluator (`test_unmeasured_tokens_stay_unknown_and_prevent_selection`) | PARTIAL (tokens not re-derivable, G-EV) | PARTIALLY_SATISFIED | N |
| 30.7 | `contracts.py:43,1416` reuses `compute_utility`; no `compute_agent_candidate_utility` symbol | as 30.4 | UT test_contracts | PARTIAL | PARTIALLY_SATISFIED (`compute_agent_candidate_utility` absent) | N |
| 30.8 | `contracts.py:1899-2305` objective and dataset digests, bundle digest, `verify_evidence_bundle_digest`; objective and output texts persisted (REG section 4 closed gap) | sealed by controllers | UT test_contracts, test_w1_gap_closure | PARTIAL (digests present; tokens not re-derivable) | PARTIALLY_SATISFIED (no objective or dataset digest) | Y: TR row text stale on digests (already C-8) |
| 30.9 | `archive.append_candidate_snapshot`, sealed bundle append (`archive.py:108-183`) after evaluation in controllers | controllers; host none | UT test_archive, test_search_controller | PARTIAL | PARTIALLY_SATISFIED | N |
| 30.10 | none (no report CLI or helper in `P/`) | n/a | none | ABSENT | NOT_STARTED | N |
| 30.11 | `UT/test_candidate_evaluator.py`, `UT/test_experiment_bridge.py`, `IT/test_minimum_adaptive_loop.py`, `IT/test_w1_section_530_witnesses.py` | n/a | those files | PARTIAL | PARTIALLY_SATISFIED (unit only) | Y: integration tests now exist (W1 loop and 5.30 witnesses) |

### Phase 40 (controller and strategies)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 40.1 | `P/search_controller.py:257 AgentDesignSearchController` (W1), `P/w2_search.py:95 W2DesignSearchController` (W2) | no host caller; no scaffold step | UT test_search_controller, test_search_controller_wiring, test_w2_search; IT test_minimum_adaptive_loop | LAB-UNWIRED to host (class, not constructed in `intergrax/`) | PARTIALLY_SATISFIED | N |
| 40.2 | `P/hooks.py:51 AgentDesignContext` (exported `__init__.py:46`); used only by hook protocol and dispatcher | not constructed by any controller (grep: no controller imports `hooks`) | UT test_hooks | LAB-UNWIRED | NOT_STARTED | Y: model exists, unwired |
| 40.3 | `P/search_policy.py:48 AgentDesignSearchPolicy`; no-improvement limit `P/adaptive_stopping.py:35 INSUFFICIENT_EXPECTED_IMPROVEMENT`, `:89 min_expected_improvement`, `:131 decide_continuation`, `:178 AdasContinuationGate`; complexity limit not found | policy and continuation gate called by `search_controller.py` (W1 only, optional); W2 uses `w2_search.py` accounting without continuation gate | UT test_search_policy, test_w5_stopping_and_economics, test_w5_experiment_budget | PARTIAL (no-improvement limit exists, W1 only; complexity limit absent) | PARTIALLY_SATISFIED (no no-improvement or complexity limits) | Y: no-improvement limit now exists (W5) |
| 40.4 | `adaptive_stopping.py:29 AdasStopReason`; budget, deadline, cancel in `search_policy.py` (`SearchAdmissionOutcome` :30), incomplete accounting in controllers | `search_controller.py` (W1); W2: `w2_search.py:158` `AdasTrialStopped` handling | UT test_search_policy, test_w5_stopping_and_economics, test_search_controller | PARTIAL (more reasons than recorded; W2 lacks continuation gate) | PARTIALLY_SATISFIED | Y (minor): recorded list omits expected-improvement stop |
| 40.5 | `P/candidate_selection.py`, `P/multi_criteria.py` (W3), `search_controller.py` comparative selection | optional in W1 controller; not in W2 controller (REG G-W345) | UT test_adas_w3_selection, test_candidate_evaluator | PARTIAL | PARTIALLY_SATISFIED (single-candidate comparative selection) | Y: multi-criteria selection module exists (W3) but is not in the W2 controller |
| 40.6 | `AgentDesignSearchRun` (`contracts.py:968`); `w2_search.py` result via `self._result`; no separate result model class | n/a | UT test_w2_search | PARTIAL | PARTIALLY_SATISFIED | N |
| 40.7 | `P/strategies.py:31 AgentDesignStrategy` (Protocol), `:53 ExplainingAgentDesignStrategy`; `w2_search.py:74 W2ProposalStrategy` | used by controllers | UT test_strategies, test_w2_search | LAB-WIRED | IMPLEMENTED_PENDING_QUALIFICATION | N |
| 40.8 | `P/strategies.py:66 RuleBasedVariantStrategy`, `:114 RuleBasedW2VariantStrategy`; `experience_strategy.py` wraps them | constructed by LAB callers; host none | UT test_strategies, test_w2_search, test_experience | LAB-WIRED | IMPLEMENTED_PENDING_QUALIFICATION | N |
| 40.9 | no `MetaAgentSearchStrategy` symbol | n/a | none | ABSENT | NOT_STARTED (D-3) | N |
| 40.10 | `UT/test_search_controller.py`, `UT/test_search_controller_gaps.py`, `UT/test_search_controller_wiring.py`, `UT/test_search_policy.py`, `UT/test_w2_search.py` | n/a | those files | PARTIAL | PARTIALLY_SATISFIED | N |

### Phase 50 (hooks and events)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 50.1 | `P/hooks.py:73 AgentDesignHook` Protocol (ten methods incl. `should_stop`), `:99 AgentDesignHookPoint` | **not wired**: no module in `P/` other than `hooks.py` and `__init__.py` imports `hooks`; `search_controller.py` and `w2_search.py` never call a hook; host none | UT test_hooks | LAB-UNWIRED | Planned | Y: code exists, unwired (RC-1) |
| 50.2 | `P/hooks.py:182 AgentDesignHookDispatcher` (ten dispatch methods; fail-closed; hooks cannot bypass a failed gate) | **not wired**: no caller outside tests | UT test_hooks (`test_all_points_proceed_and_call_hooks_in_registration_order`, `test_hook_cannot_bypass_a_failed_gate_or_mutate_the_callers_result`) | LAB-UNWIRED | Planned | Y: code exists, unwired (RC-1) |
| 50.3 | no custom-evaluator hook: `AgentDesignHook` has `on_evaluation_started`, `on_evaluation_completed` (observers only, `hooks.py:78-79`); nothing lets a hook supply an evaluation | n/a | none | ABSENT (observers only) | Planned | N (status agrees, but note observers exist) |
| 50.4 | no custom-ranker hook: only observer `on_candidate_ranked` (`hooks.py:81`) | n/a | none | ABSENT (observer only) | Planned | N |
| 50.5 | `P/events.py:50 AgentDesignEvent`, `:14 AgentDesignEventType` (24 types) | **not wired**: nothing constructs an event outside tests; host none | UT test_events (`test_event_type_is_the_closed_section_17_set`, scope and correlation, identifier validation) | LAB-UNWIRED | Planned | Y: code exists, unwired (RC-1) |
| 50.6 | no event emitter adapter (`events.py` has the model and enum only; no emitter or sink symbol) | n/a | none | ABSENT | Planned | N |
| 50.7 | event types and hook points define the lifecycle (`events.py:14-37`, `hooks.py:99-109`); no emission in any controller; promotion and rollback events exist as types only | not wired | UT test_events (closed set only) | PARTIAL (vocabulary only, zero emission) | Planned | Y: partial vocabulary exists, no coverage by emission |
| 50.8 | `UT/test_hooks.py` (10 tests), `UT/test_events.py` (5 tests) | n/a | those files | PARTIAL (tests of unwired units; no integration test through a controller) | Planned | Y |

### Phase 70 (promotion; all LAB, no host wiring, default authority denies)

Common wiring fact for 70.1-70.12: no host caller exists; `AgentCandidatePromotionBridge` (`P/promotion_bridge.py:109`) is constructed only by tests and by `promotion_rollback_monitor.py` (type reference). The default ports grant nothing (`DenyingPromotionAuthority` `promotion_contracts.py:151`, `NoPromotionEvidence` `:156`; `UT/test_w6_promotion.py::test_default_ports_grant_nothing`). The three AHI integrity obligations stay open (REG section 6). Production use stays prohibited.

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 70.1 | `P/promotion_contracts.py:75 AgentCandidatePromotionRequest`; built by `promotion_bridge.py:123 prepare` | bridge only; host none | UT test_w6_promotion, test_hooks | LAB-UNWIRED | Planned; blocked for production by AHI obligations | Y: code exists |
| 70.2 | `promotion_bridge.py:158 promote` re-reads sealed bundle (`promotion_evidence.py:48,95`), owner attestations, approval and authorization; ports `promotion_contracts.py:139 PromotionAuthorityPort`, `:145 PromotionEvidencePort`; `promotion_owner_adapters.py:58 OwnerPromotionEvidence` | bridge only; production Governance, Evaluation and Execution adapters not wired | UT test_w6_promotion (`test_missing_or_poisoned_evidence_fails_closed`, `test_stages_cannot_be_skipped`), test_w6_gap_closure | LAB-UNWIRED | Planned; blocked | Y: code exists |
| 70.3 | `promotion_bridge.py:76-92` stage SHADOW mapping; `promote` with `PromotionStage.SHADOW` | bridge only | UT test_w6_promotion (`test_full_promotion_and_rollback_preserve_lineage`, `test_new_shadow_restarts_the_deployment_cycle` in test_w6_legacy_data) | LAB-UNWIRED | Planned | Y: code exists |
| 70.4 | `promotion_bridge.py:295 route_canary` using `intergrax/runtime/adaptive/canary_traffic.py` `should_route_canary_traffic` | bridge only; no host calls canary routing (REG section 1) | UT test_w6_promotion (`test_canary_routes_one_version_and_stops_on_revocation`) | LAB-UNWIRED | Planned | Y: code exists |
| 70.5 | `P/promotion_approvals.py:33 SQLitePromotionApprovalStore`, `:25 PromotionApprovalRecordPort`; ADAS-local store, not the Governance-owned durable adapter (AHS-XP-07) | not wired to any Governance owner; host none | UT test_w6_gap_closure (`test_durable_approvals_survive_restart_and_stay_revoked`), test_w6_promotion (`test_approval_must_bind_the_exact_request`) | LAB-UNWIRED (link part present; owner store absent) | Planned | Y: ADAS-side link exists; Governance-owned store absent |
| 70.6 | `P/promotion_registration.py:27 AgentActiveRegistration`, `:64 AgentRegistrationStore`, `:88 SQLiteAgentRegistrationStore`; pointer moves through the AHI profile store compare-and-set (`promotion_bridge.py:388 _pointer`) | bridge only; not connected to the canonical agent registry (REG section 1) | UT test_w6_promotion, test_w6_gap_closure (`test_states_registration_and_workspace_pointer`), test_w6_legacy_data | LAB-UNWIRED | Planned | Y: code exists |
| 70.7 | `promotion_registration.py` scope tuple tenant, workspace, application, objective (`_scope`) with workspace pointer; module header names modes A and E | bridge only; no host reads workspace overrides (REG section 1) | UT test_w6_gap_closure (`test_workspace_pointer_leaves_stored_tenant_pointers_readable`), test_w6_legacy_data | LAB-UNWIRED | Planned | Y: code exists |
| 70.8 | no declaration of modes B-D in `P/` (grep for `mode` in `promotion_*` finds only the A/E docstring) | n/a | none | ABSENT | Planned; declarations only | N |
| 70.9 | `AgentActiveRegistration.rollback_of` (`promotion_registration.py:36-45`), `PromotionOperation` (`promotion_contracts.py:125`), journal `P/promotion_journal.py:20 PromotionOperationJournal`, `:59` in-memory, `:84 SQLitePromotionOperationJournal` | bridge only | UT test_w6_promotion (`test_journal_gives_one_effect_to_one_operation`), test_w6_legacy_data | LAB-UNWIRED | Planned | Y: code exists |
| 70.10 | `promotion_rollback_monitor.py:38 ActivationHealthSignal`, `:54 ActivationHealthPort`, `:60 rollback_trigger_for`; no separate "verification target" model; health source not wired (REG section 1) | monitor not scheduled by any host | UT test_w6_gap_closure (`test_rollback_monitor`) | PARTIAL | Planned | Y: monitor exists; no verification-target model |
| 70.11 | `promotion_bridge.py:226 rollback`, `promotion_rollback_monitor.py:83 AdasRollbackMonitor.check` | not scheduled by a host | UT test_w6_promotion (`test_rollback_needs_scope_authorization_evidence_and_lineage`), test_w6_gap_closure (`test_rollback_monitor_does_not_bypass_authorization`), test_w6_legacy_data | LAB-UNWIRED | Planned | Y: code exists |
| 70.12 | `UT/test_w6_promotion.py` (14 tests), `UT/test_w6_gap_closure.py` (7), `UT/test_w6_legacy_data.py` (8) | n/a | those files | PARTIAL (LAB unit tests; no production-adapter or integration test) | Planned | Y |

### Phase 90 (hardening)

| Id | Existence evidence | Wiring | Tests | Observed | Recorded | Mismatch |
|---|---|---|---|---|---|---|
| 90.1 | none; only `retention_policy` field on the envelope (`contracts.py:471`), baseline retention provenance (`contracts.py:752`) and experience retention duration (`experience_memory.py:118`, Memory-backed) | no enforcement code | none | ABSENT (fields only) | Planned | N |
| 90.2 | none (no PII or secret scan in `P/`) | n/a | none | ABSENT | Planned | N |
| 90.3 | none | n/a | none | ABSENT | Planned | N |
| 90.4 | none (no purge or tenant-deletion workflow in `P/`) | n/a | none | ABSENT | Planned | N |
| 90.5 | no dedicated suite; isolation witnesses exist: `UT/test_adas_w3_selection.py:338`, `UT/test_sqlite_aggregate_accounting.py:154`, `UT/test_static_gate.py:125,456`, `UT/test_experience.py:275`, `UT/test_w1_audit_witnesses.py:395`, `IT/test_minimum_adaptive_loop.py:587,1041` | n/a | those tests | PARTIAL (scattered, not a suite) | Planned | Y |
| 90.6 | `UT/test_search_policy.py:160 test_budget_exhaustion_blocks_second_root`, `UT/test_w5_experiment_budget.py:99`, `IT/test_minimum_adaptive_loop.py:650,732` | tests of `search_policy.py` and `experiment_budget.py` | those tests | PARTIAL (tests exist, not as a hardening suite) | Planned | Y |
| 90.7 | no dedicated static-gate bypass suite; closest: `UT/test_hooks.py:264 test_hook_cannot_bypass_a_failed_gate_or_mutate_the_callers_result` (hooks unwired); `UT/test_static_gate.py` rejection tests | n/a | those tests | PARTIAL | Planned | Y |
| 90.8 | none (no evidence export symbol; bundles are sealed and digest-verified only) | n/a | none | ABSENT | Planned | N |
| 90.9 | none (no ADAS security review checklist document found under `docs/project/maintainers/qualification/`; not found by name search) | n/a | none | ABSENT | Planned | N |
| 90.10 | none (program closure is AHS-W8-05, not started) | n/a | none | ABSENT | Planned; Program closure section 15 | N |

## Summary of observed vs recorded

- Rows: 83. Counted from the table's Observed column (first code of each cell): `DOC` 6, `LAB-WIRED` 18, `LAB-UNWIRED` 15, `PARTIAL` 24, `ABSENT` 15, `DEFERRED` 5 (sum 83). No row is observed as production-wired; no row has a host caller.
- Mismatch rows (flag `Y`, 30 of 83): 10.6, 10.8, 10.12, 30.4, 30.5, 30.8, 30.11, 40.2, 40.3, 40.4, 40.5, 50.1, 50.2, 50.5, 50.7, 50.8, 70.1-70.7, 70.9-70.12, 90.5, 90.6, 90.7.
- Out-of-list findings relevant to the same register:
  - REG section 5 says the STATE-X closed-world gate reports `sqlite_experience_store.py` as unclassified ("not rechecked here"). At this SHA the file is classified `non_authoritative_projection` in `tests/qualification/state_x/_state_x_explicit_mechanism_classifications.py:2157`; `sqlite_aggregate_accounting.py` at `:500`; `w2_store.py` at `:2178`.
  - `sqlite_aggregate_accounting.py:76 SQLiteAdasAggregateAccounting` and `experiment_budget.py:85 AdasAggregateAccountingPort` exist (REG section 6: price source and Execution authority missing; unchanged).
  - `w2_search.py:95 W2DesignSearchController` takes `accounting: AdasReservingAccountingPort` (:106) but has no continuation gate or experience publication (REG G-W345 unchanged).

## Status proposals for register owners (H15)

Proposals only. Nothing here changes any status; the register owners decide (H14). Each proposal cites this file at SHA `d977435723d787569f4cf8fb4230946a907b0a7f`.

| Proposal | Rows | Proposed wording of the recorded status | Evidence class |
|---|---|---|---|
| P-1 | 50.1, 50.2, 50.5 | "Implemented in LAB (PR #1180), not wired to a host consumer; pending qualification" in place of "Planned" | code exists, tested in isolation, zero callers (RC-1) |
| P-2 | 50.7, 50.8 | "Partially satisfied: vocabulary and unit tests only; no emission" | partial |
| P-3 | 50.3, 50.4, 50.6 | keep "Planned"; add "observer hooks only; no custom evaluator or ranker hook; no emitter" | agrees with code |
| P-4 | 70.1-70.7, 70.9, 70.11 | "Implemented in LAB (W6), not wired to a host, production authority and evidence ports deny by default; blocked for production by AHI integrity obligations" in place of "Planned" | code exists, tested, no host caller (REG G-EXT) |
| P-5 | 70.10, 70.12 | "Partially satisfied": monitor and LAB tests exist; no verification-target model; no integration test | partial |
| P-6 | 70.8, 90.1-90.4, 90.8-90.10 | keep "Planned" | absent |
| P-7 | 30.4, 30.5 | replace "NOT_STARTED" by "PARTIALLY_SATISFIED (dataset consulted; rates derived from the real eval run)" | stale text (C-8 class) |
| P-8 | 30.8 | remove the "no objective or dataset digest" clause (already C-8) | stale text |
| P-9 | 30.11 | add "integration tests exist (W1 loop, 5.30 witnesses)" | tests exist |
| P-10 | 40.2 | "Partially satisfied: model exists in `hooks.py`, no controller constructs it" in place of "NOT_STARTED" | code exists, unwired |
| P-11 | 40.3, 40.4, 40.5 | note the no-improvement stop (W5, W1 controller only) and the W3 selection modules (optional in W1 controller, absent from W2 controller); complexity limit remains absent | code exists |
| P-12 | 10.6, 10.8, 10.12 | drop "not in B01" qualifiers or restate them as "present in W6 LAB code, not accepted" | code exists |
| P-13 | 90.5, 90.6, 90.7 | "Partially satisfied: scattered witnesses (listed); no dedicated hardening suite" | tests exist |
| P-14 | REG section 5 STATE-X line | restate: `sqlite_experience_store.py` is classified `non_authoritative_projection` (cited path), recheck by the owner | stale text |

No proposal moves any obligation to an accepted, qualified or certified state; nothing here is a qualification result.

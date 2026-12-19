# AHE Roadmap - Launch-Ready Execution Plan (W1 closure to W8)

Status: **PLAN ONLY**. Not a ticket, SPEC, approval, enrollment or execution authorization. No implementation, commit, test or `uv` command was run to produce it.
Basis date: 2026-12-04. Static reading of the main checkout (`6554751a6`) and cited artifacts. `origin/development` has moved (`ed7322dc8` seen in worktree `ahe-w2-prep`); re-pin every SHA at SPEC time.
Authority: roadmap and ADAS plan satellite stay authoritative; this plan proposes batches. W2 detail is owned by ticket `T-IGX-105-A` and `governance/tickets/plans/PLAN_T-IGX-105-A.md` (session `ahe-w2-prep`, uncommitted at reading time).

## Sources and abbreviations

| Key | Path |
|-----|------|
| RM | `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` |
| ARCH | `docs/project/architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md` |
| ADAS | `docs/project/maintainers/plans/satellites/ADAPTIVE_HARNESS_INTELLIGENCE_agent_design_search.md` |
| DOS | `.tmp/session/ahe-orch/w1-dossier/` (`matrix.md`, `residuals.md`, `certification-commission.md`; pin `0f842fab6`) |
| DEC | `.tmp/session/ahe-orch/decisions.md` |
| W2P | `agent-env/plans/AHE_W2_CONTRACT_PROPOSAL.md`; successor `governance/tickets/plans/PLAN_T-IGX-105-A.md` |
| S4 | `coordination/adaptive-harness-evolution/0004-accounting-failure-terminal-integrity/SPEC.md` |
| VR | `.tmp/session/AHE-0004-verify/verifier-receipt.json` |
| `P/` | `intergrax/runtime/adaptive/agent_design_search/` |
| `U/` | `tests/unit/runtime/adaptive/agent_design_search/` |
| `I/` | `tests/integration/runtime/adaptive/agent_design_search/` |
| `A/` | `intergrax/runtime/adaptive/` |

DEC/DOS/VR/proposal sources are session evidence outside version control at the time of publication.

## 0. State snapshot

| Item | State | Evidence |
|------|-------|----------|
| W0 | CLOSED; AHE-G0 `ACCEPTED_WITH_HISTORICAL_WAIVER` | RM:197, RM:272-274 |
| W1 products | B01 integrated, B02/B03 integrated through `d20a3eac1`; phase and wave NOT_CLOSED | RM:296; DOS residuals R-09 |
| W1 formal acceptance | PENDING; G6/IIAC not commissioned; mandatory before W1 closure | RM:39-40, RM:52; DOS R-01, R-13 |
| AHE-0004 | Candidate `5ba7fe447` / tree `085a94e6f`; verifier PARTIAL, `publication_permitted=false`; R01-R04, CP01, CP02, CP04 PASS; CP03 PARTIAL (commit/push hooks not replayable) | VR; DEC FACT-2 |
| AHE-0004 blocker | `od-ahe-61-module:pre` FAIL, 11 of 1062 nodes, none candidate-caused; Operator option A: owning domains fix nodes 1-10 (and node 11, not covered by `llm-ollama`); no waiver, no successor SPEC | DEC OP-2, FACT-1; `.tmp/session/AHE-0004-verify/fail11.txt` |
| Verifier residual | Cancel after baseline root drops `baseline_ref` and `resource_accounting` (called R-14 in DEC; not dossier R-14) | DEC "RESIDUAL R-14" |
| Admission-rejection branches | `search_controller.py` branches left unchanged (decision D3), not covered by AHE-0004 | `.tmp/session/AHE-0003/classification.md` "Residual (D3)" |
| W2 | OD-AHE-W2 option A (staged); D-1' = orchestration key `max_parallel_nodes` with finite ADAS allow-list; D-2 scaffold deferred; D-3 rule-based only; D-4 LAB caps <=3 candidates, <=4 root executions, 1 iteration, width 2 | DEC OP-4, D-1' |
| W2 ticket | `T-IGX-105-A` committed on branch `ahe-w2-prep` `5cb7401f6` (tree `779d1d703`, unpushed); plan digest `a8c8de6c...3b30`; D-1' recorded with allow-list {1,2,4}; B01 no longer blocked on D-1; Approved line pending (LG-09) | `PLAN_T-IGX-105-A.md` sections 1.3, 2 |
| W2-W8 execution | NOT authorized | RM:50, RM:242, RM:671 |
| Open W1 governance | F-AHE-08 formal reconciliation NOT_CLOSED; `96079e545` DISPOSITION_PENDING | RM:259, RM:122-131 |
| CI | Red at dossier pin; no push CI runs any ADAS test | DOS R-07, R-08 |

## 1. Critical path and dependency graph

```mermaid
flowchart TD
  X[External owner fixes: 11 failing nodes] --> C01[W1-B02 AHE-0004 rebase, replay, publish, accept]
  C01 --> W1C[W1-B03 residual correction and witnesses]
  W1C --> CI[W1-B04 CI collects ADAS and CI green]
  C01 --> W2B1[W2-B01 contracts and candidates]
  CI --> CERT[W1-B06 independent certification]
  DOC[W1-B05 documentation reconciliation] --> CERT
  CERT --> ACC[W1-B07 formal W1 acceptance: AHE-G1 closed, AHE-G2]
  ACC --> W2B2[W2-B02 search]
  W2B1 --> W2B2 --> W2B3[W2-B03 compose and verify]
  W2B3 --> W3[W3 B01-B03] --> G3((AHE-G3))
  G3 --> W4[W4 B01-B04] --> W5[W5 B01-B03] --> G4((AHE-G4))
  G4 --> W6[W6 B01-B05] --> G5((AHE-G5))
  G5 --> W7[W7 B01-B04] --> G6((AHE-G6))
  G6 --> W8[W8 B01-B04] --> G7((AHE-G7))
```

| AHE gate | Meaning (RM:197-206) | Passes at | Depends on |
|----------|----------------------|-----------|------------|
| AHE-G1 | W1 contract, ticket, scope authorization | Already `ACCEPTED_SCOPED` (RM:198); evidence closed at W1-B07 | LG-01..LG-05 |
| AHE-G2 | Executable bounded LAB adaptive loop | W1-B07 | W1-B02..B06 |
| AHE-G3 | PPC and selection qualification | End of W3 | W2 exit, W3 exit |
| AHE-G4 | Trusted experience and resource optimization | End of W5 | W4, W5 |
| AHE-G5 | Enterprise governed evolution | End of W6 | AHI integrity obligations (ARCH:311-321) |
| AHE-G6 | Independent behavioral qualification | End of W7 | Frozen benchmark (LG-13) |
| AHE-G7 | Consumer adoption and final acceptance | End of W8 | External owners (LG-14) |

AHE gates are program milestones, not DevOS G0-G6, IIAC or FRZ (RM:206).

Critical path: owner fixes -> AHE-0004 -> W1 certification and acceptance -> W2-B02/B03 -> W3 -> W4 -> W5 -> W6 -> W7 -> W8. Only W2-B01 can run before W1 acceptance. One active implementation SPEC per roadmap (W2P section 6); documentation publications and external-owner tickets can proceed beside it.

## 2. Waves

### 2.0 Common batch rules

- Scope: product code stays in `P/` unless a batch says otherwise; ADAS is the canonical runtime owner (ARCH:412-452); no new AHE package, engine, evaluator, archive, budget, memory, approval or promotion authority (ARCH:47-49).
- Tiers: `intergrax/` never imports `agents/` or `applications/`.
- Write sets below are **proposed**; the batch SPEC pins exact paths. A needed path outside them is an owner escalation.
- Compatibility: records are frozen contracts; new waves add separate models or additive side tables, existing W1 rows and digests unchanged (`P/sqlite_archive.py:32-57`, `P/contracts.py:23`).
- Test nodes are proposed names. RED = fails on its stated assertion on unchanged product source (no bare import/collection error). GREEN = passes on the frozen candidate. KEEP = green before and after. Standing KEEP set **K0**: all of `U/`, `I/test_minimum_adaptive_loop.py` unchanged, AHE-0004 R01-R04 nodes (S4:34-37), and every earlier wave's nodes.
- Every batch: tenant/workspace isolation negatives (RM:674) and W6-control negatives (RM:627).
- Documentation (roadmap register, ADAS status rows) is a separate documentation publication, never mixed with product (avoids F-AHE-08, RM:259).

**Gate set S** (File Exchange 1.5; commands at S4:46-57; run serially, one pytest at a time):

| Gate | Content |
|------|---------|
| `focused-adas:pre` | `U/` plus every module in `I/` |
| `adjacent-adaptive:pre` | `tests/unit/runtime/adaptive/` ignoring ADAS, count separate |
| `experiment-pdc:pre` | Experiment, persistence, evaluation, comparative commands of the `T-IGX-093-D` Test contract |
| `od-ahe-61-module:pre` | 61-module inventory of OD-AHE-08, or the successor restated by the wave plan with no narrowing |
| `ruff:pre`, `pyright:pre`, `compileall:pre` | On `P/` and touched tests, plus any extra touched package |
| `plan-digest:pre` | `scripts/governance/plan_digest.py` on the wave plan |
| `ticket-governance:pre` | `uv run --no-sync python -m scripts.governance.igx_gov ticket`, smoke and hooks |
| `independent-pass:pre` | Fresh verifier session, same candidate SHA and tree |
| `regression-ci:post`, `enterprise-audit:post` | On the published candidate; a skip is not PASS (S4:56) |
| `independent-certification:post` | Distinct auditor and certifier roles; no self-certification (S4:67) |

Additional for every batch: changed-file inventory, tenant isolation verdict, CI evidence that ADAS nodes were actually collected (RM:683-696, DOS R-08).

### 2.1 W1 closure

Packages: AHE-W1-01..05 (RM:280-286). Obligations: AHI-ADAS-10.1-10.14 and selected 20/30/40 (RM:145-150; ADAS:191-215). Wave exit: RM:288.

| Batch | Content | Proposed write set | Entry | Exit |
|-------|---------|--------------------|-------|------|
| W1-B01 | Owner fixes of the 11 failing nodes, one ticket per owning domain | None in AHE. Owners: nexus budget/deadline (node 1); STATE-X long-running notification (2-5); NPSC-5E frozen suites (6); background execution/evaluation contract (7); execution/decision orchestration recovery (8-9); execution runtime/checkpoint (10); node 11 `ScenarioRuntimeComposition.orchestration` (scenario runtime owner, DEC FACT-1) | LG-01 | All 11 nodes green on `development` |
| W1-B02 | AHE-0004: rebase candidate, re-take witnesses, full verifier replay, publish, REPORT, acceptance | S4 five paths only (S4:26): `P/search_policy.py`, `P/search_controller.py`, `U/test_search_policy.py`, `U/test_search_controller.py`, `I/test_minimum_adaptive_loop.py`; report path S4:71 | B01 | AHE-0004 ACCEPTED |
| W1-B03 | Corrective: cancel-after-baseline evidence loss; admission-rejection branches (D3); R-10 witness gaps | `P/search_controller.py`, `P/search_policy.py` only if needed; `U/test_search_controller.py`, `U/test_search_policy.py`, `I/test_minimum_adaptive_loop.py` (added nodes) | B02 accepted; LG-02 | Residual closed; each DOS matrix MISSING/PARTIAL row has a node or a recorded certifier argument |
| W1-B04 | CI: collect ADAS unit and integration nodes on push; record CI green | `.github/workflows/unit-tests.yml` (platform CI owner ticket) | LG-03 | R-07 green or owner-dispositioned; R-08 closed |
| W1-B05 | Documentation reconciliation (R-14, status drift RM:17, 241-242, 522, 538; ADAS 20/30/40 status; 10.x numbering) | RM, ADAS, ARCH 5.20 (documentation publication only) | B02 | One consistent status |
| W1-B06 | Independent W1 certification per DOS `certification-commission.md`, re-pinned `S_CERT` | None (read-only audit) | B02-B05; LG-04, LG-06 | Findings and scoped verdict |
| W1-B07 | Formal acceptance record; W1-B01-D, F-AHE-08, `96079e545` dispositions | Documentation records only | B06; LG-05, LG-07, LG-08 | W1 CLOSED; AHE-G2 |

Tests:
- B02: RED/GREEN/KEEP exactly S4:34-39. KEEP full S4 gate list.
- B03 RED/GREEN: `U/test_search_controller.py::test_cancel_after_baseline_keeps_baseline_ref_and_accounting`; `U/test_search_controller.py::test_admission_rejection_keeps_truthful_evidence`; R-10 nodes named from DOS `matrix.md` sections 2, 3, 5 in the SPEC (8 arm conditions of ARCH 5.30, integration negatives N01-N03, N05, N07, N09). A witness-only node that is already green is recorded as witness, not as RED.
- B04: KEEP K0; oracle = a push run log listing ADAS node IDs.

Gates: B02 S (S4:43). B03 S. B04 platform CI gates plus `ticket-governance`, `independent-pass`. B05 documentation governance and `ticket-governance`. B06 replay per commission section 4. B07 `file_exchange_accept.py` where a SPEC exists (`coordination/README.md` flow step 6).

Authorization: LG-01..LG-08. Existing authority for B02 is `T-IGX-093-D` digest `2cd224c4...`, OD-AHE-08 (S4:15); B03 needs it confirmed to cover the paths or a new ticket.

Risks: owner fixes have no AHE-controlled schedule; each `development` change voids witnesses; certifier may judge R-11 (no production `AdasRootExecutionPort`; evaluator synthesizes references, `P/experiment_bridge.py:38`, `P/candidate_evaluator.py:55-56,84-93`) or R-12 (no objective/dataset digest, `P/contracts.py` bundle from :1541) as remediation, reopening contracts; the profile resolver does not apply `merge_strategy`, the W1 change surface (`A/profile_orchestration_resolver.py:19-36`; read by `P/static_gate.py:94`) - declare this to the certifier.

### 2.2 W2 - Propose-Probe-Compose (summary; detail in `PLAN_T-IGX-105-A.md`)

Packages AHE-W2-01..05 (RM:563-567). Obligations: AHI-ADAS-20.5/20.7/20.9/20.11, 40.1-40.8, 40.10 extensions; 40.9 tracked unimplemented (D-3); 20.1-20.4, 20.6, 20.8 (file part), 20.10, scaffold half of 20.12 `DEFERRED_WITH_REASON` (D-2).

| Batch | Packages | Proposed write set | Representative nodes (full list: W2 plan section 5) | Entry | Exit |
|-------|----------|--------------------|-----------------------------------------------------|-------|------|
| W2-B01 | 01, 02 | `P/contracts.py`, `P/static_gate.py`, `P/strategies.py`, `P/__init__.py`; `U/test_contracts.py`, `U/test_static_gate.py`, `U/test_strategies.py` | RED `test_w2_domain_delta_cannot_be_declared_invariant`, `test_w2_proposes_distinct_candidates_up_to_cap`; KEEP `test_w1_profile_records_validate_unchanged`, `test_no_proposal_when_max_candidates_not_one` | AHE-0004 accepted; W2 plan updated for D-1'; LG-09 | Scoped, distinct, gated candidates on two surfaces |
| W2-B02 | 03 | `P/search_policy.py`, `P/search_controller.py`, `P/experiment_bridge.py`, `P/contracts.py`, `P/__init__.py`; 3 unit modules; new `I/test_propose_probe_compose.py` | RED `test_w2_parallel_reservations_never_exceed_aggregate`, `test_w2_trials_isolated_distinct_root_ids_no_shared_state` | B01 accepted; W1 formal acceptance; LG-09 | Comparable isolated trials within aggregate budget |
| W2-B03 | 04, 05 | new `P/composition.py`, `P/contracts.py`, `P/archive.py`, `P/sqlite_archive.py`, `P/static_gate.py`, `P/search_controller.py`, `P/candidate_evaluator.py`, `P/__init__.py`; new `U/test_composition.py`, `U/test_archive.py`, `U/test_sqlite_archive.py`, `U/test_candidate_evaluator.py`, `U/test_search_controller.py`, `I/test_propose_probe_compose.py` | RED `test_same_field_conflict_rejected`, `test_composite_never_selected_without_own_evaluation`, `test_positive_witness_propose_probe_compose_select_and_restart` | B02 accepted | W2 exit (RM:569) |

Gates: S per batch; `focused-adas` includes both integration modules (W2 plan section 9). Budget concurrency: reserve per arm through `grant_child_budget`, reconcile serially (port without concurrency semantics, `intergrax/contracts/execution_budget_ledger_port.py:41-72`; W2 plan section 6).
Risks: K-1/K-2 second surface now rests on `max_parallel_nodes` (contract bound 1..256, `intergrax/contracts/host_profile_slices.py:213`; applied at `A/profile_orchestration_resolver.py:22-24`) - weak "design" value, and in a LAB test-owned root port it may not change behaviour: require a witness that the applied value reaches execution configuration. `max_parallel_nodes` (candidate configuration) is distinct from search parallel width (D-4). W1 certification findings may force rework of B01.

### 2.3 W3 - Evaluation and candidate selection

Packages AHE-W3-01..04 (RM:577-582). Obligations: AHI-ADAS-30.1-30.2, 30.4-30.11 extensions (ADAS:268-278); 30.3 scaffolded runner stays deferred with D-2 (configuration-only candidate runner only); 40.5 ranking. ARCH 5.7 (ARCH:179-196).

| Batch | Packages | Proposed write set | RED/GREEN (KEEP = K0) |
|-------|----------|--------------------|------------------------|
| W3-B01 evidence-backed evaluation | 01 (+R-11) | `P/candidate_evaluator.py`, new `P/evaluation_port.py` (adapter to existing `intergrax/eval/eval_comparison.py` and `intergrax/experiments/workflow.py:129` `ExperimentSession`), `P/contracts.py`, `P/experiment_bridge.py`, `P/__init__.py`; `U/test_candidate_evaluator.py`, new `U/test_evaluation_port.py`, new `I/test_candidate_evaluation_flow.py` (ADAS gate, ADAS:284) | `test_evaluation_requires_real_eval_run_reference`; `test_same_golden_set_for_baseline_and_candidate`; `test_mandatory_criterion_failure_not_offset_by_utility`; `test_missing_cost_or_latency_is_unknown_not_zero`; `test_negative_scenario_pass_rate_recorded` |
| W3-B02 blinded and open-ended | 02, 03 | new `P/blinding.py`, new `P/rubric_assessment.py` (advisory port), `P/contracts.py`, `P/candidate_evaluator.py`, `P/archive.py`, `P/__init__.py`; new `U/test_blinding.py`, new `U/test_rubric_assessment.py` | `test_blinded_packet_hides_origin_and_arm`; `test_blinding_map_is_sealed_until_verdict`; `test_blinding_preserves_evaluated_content`; `test_rubric_verdict_cannot_override_deterministic_failure`; `test_rubric_without_independent_evidence_is_insufficient`; `test_proposer_cannot_assess_own_candidate` |
| W3-B03 selection robustness | 04, 30.10, 40.5 | `P/candidate_evaluator.py`, `P/search_controller.py`, `P/contracts.py`, new `P/report.py` (pure helper), `P/__init__.py`; `U/test_candidate_evaluator.py`, new `U/test_report.py`, `I/test_candidate_evaluation_flow.py` | `test_selection_invariant_under_candidate_order`; `test_insufficient_evidence_abstains`; `test_tie_falls_back_to_baseline`; `test_no_acceptable_candidate_outcome`; `test_rejected_candidates_preserved_in_ranking` |

Gates: S + `candidate-evaluation-flow:pre` (`I/test_candidate_evaluation_flow.py`) + ruff/pyright on any touched `intergrax/eval` consumer.
Entry: W2 exit accepted; LG-10 (W3). Exit: RM:582; AHE-G3 record after independent certification.
Risks: Evaluation owns evaluation semantics (ARCH:56) - ADAS only adapts, any `intergrax/eval` or `intergrax/experiments` change is an owner escalation; reuse existing `intergrax/runtime/adaptive/utility.py` before adding utility math; model judges add provider spend and non-determinism.

### 2.4 W4 - Experience and continual improvement

Packages AHE-W4-01..05 (RM:590-594). Obligations: extensions of AHI-ADAS-10 (10.12), 30 (30.8, 30.9), 40 (40.2, 40.7), 50.1-50.8, 90.1-90.5, 90.7 (RM:153). ARCH 5.8 (ARCH:200-222). Memory owns retention and retrieval (ARCH:57, 218-220).

| Batch | Packages | Proposed write set | RED/GREEN (KEEP = K0) |
|-------|----------|--------------------|------------------------|
| W4-B01 identity, events, hooks | 01; 50.1, 50.2, 50.5-50.7 | new `P/experience.py` (references only), new `P/hooks.py`, new `P/events.py` (adapter to existing event spine), `P/contracts.py`, `P/search_controller.py`, `P/__init__.py`; new `U/test_experience.py`, `U/test_hooks.py`, `U/test_events.py` (ADAS:339-340) | `test_experience_requires_scope_provenance_outcome_refs`; `test_experience_confers_no_execution_permission`; `test_hook_cannot_bypass_gate`; `test_hook_failure_defaults_to_reject_or_stop`; `test_event_carries_tenant_run_candidate_correlation` |
| W4-B02 persistence | 02 | new `P/experience_port.py` + adapter over existing Memory (`intergrax/memory/procedural_memory_service.py:74`); `P/__init__.py`; new `U/test_experience_port.py`, new `I/test_experience_reuse.py`. Memory durability change: Memory-owner ticket | `test_experience_survives_restart`; `test_cross_tenant_retrieval_denied`; `test_failed_or_unverified_outcome_not_published_as_trusted`; `test_write_failure_is_explicit` |
| W4-B03 applicability and proposal improvement | 03, 04 | new `P/applicability.py`, `P/strategies.py`, `P/contracts.py`, `P/search_controller.py`; new `U/test_applicability.py`, `U/test_strategies.py`, `I/test_experience_reuse.py` | `test_stale_experience_excluded`; `test_out_of_task_class_experience_excluded`; `test_ranking_deterministic`; `test_prior_verified_experience_changes_proposal_on_distinct_task`; `test_proposal_records_used_experience_refs`; `test_no_experience_equals_baseline_strategy` |
| W4-B04 knowledge quality and custom hooks | 05; 50.3, 50.4; 90.1-90.4 | `P/applicability.py`, `P/experience_port.py`, `P/hooks.py`, `P/archive.py`, `P/sqlite_archive.py`; new `tests/security/runtime/adaptive/agent_design_search/test_experience_quality.py` | `test_poisoned_experience_rejected`; `test_counterexample_suppresses_reuse`; `test_deleted_experience_not_retrievable`; `test_legal_hold_blocks_purge`; `test_secret_in_experience_blocked`; `test_custom_hook_cannot_mark_unsafe_safe` |

Gates: S + `hooks-events:pre` + `experience-reuse:pre` + `security-adas:pre` (from B04).
Entry: AHE-G3; LG-10 (W4); LG-11 for any trusted experience publication. Exit: RM:596 (measurable reuse across distinct tasks, LAB).
Risks: procedural memory persistence limitation (ARCH:311-323) blocks durability claims; poisoning; Intelligence II-W7-03 consumer mapping is evidence only, not their acceptance (ARCH:330-338).

### 2.5 W5 - Adaptive resource optimization

Packages AHE-W5-01..05 (RM:604-608). Obligations: AHI-ADAS-30.6, 30.7, 40.3, 40.4, 90.6 extensions (RM:154). ARCH 5.9 (ARCH:226-261). No independent budget authority (RM:610).

| Batch | Packages | Proposed write set | RED/GREEN (KEEP = K0) |
|-------|----------|--------------------|------------------------|
| W5-B01 aggregate budgets and stopping | 01, 03 | `P/search_policy.py`, `P/search_controller.py`, `P/contracts.py`; `U/test_search_policy.py`, `U/test_search_controller.py`, new `tests/security/runtime/adaptive/agent_design_search/test_budget_exhaustion.py` | `test_wall_time_cost_token_execution_limits_hard`; `test_proposal_and_assessment_calls_charged_to_aggregate`; `test_stop_is_deterministic_at_each_limit`; `test_stop_reason_archived` |
| W5-B02 bounded adaptive experimentation | 02 | new `P/allocation.py`, `P/search_policy.py`, `P/contracts.py`; new `U/test_allocation.py` | `test_extra_experiment_requires_positive_expected_value`; `test_recommendation_never_exceeds_authorized_aggregate`; `test_unknown_accounting_forbids_expansion`; `test_allocation_decision_reproducible` |
| W5-B03 optimization and economics | 04, 05 | new `P/recommendation.py`, new `P/economics.py`, `P/static_gate.py`, `P/contracts.py`, `P/report.py`; new `U/test_recommendation.py`, `U/test_economics.py`, `I/test_resource_optimization.py` | `test_recommendation_limited_to_admitted_capabilities`; `test_tool_recommendation_cannot_expand_permissions`; `test_recommendation_is_not_activation`; `test_cost_per_verified_success_excludes_unverified`; `test_zero_success_reports_undefined_not_zero` |

Gates: S + `security-adas:pre`.
Entry: W4 exit; LG-10 (W5). Exit: RM:610; AHE-G4 record.
Risks: resource budget ownership (ARCH:60) - reuse `intergrax/contracts/execution_budget_ledger_port.py:41-72` and `A/cost_normalization.py`; durable ledger concurrency is untested (W2 plan section 6); model/tool surfaces need a resolver that actually applies them (only three keys applied today, `A/profile_orchestration_resolver.py:19-36`) - profile owner ticket may be needed before B03.

### 2.6 W6 - Enterprise governed evolution

Packages AHE-W6-01..06 (RM:618-623). Obligations: AHI-ADAS-50.7 (promotion/rollback events), 70.1-70.12 (ADAS:381-392), 90.1-90.10 (RM:155). Existing AHI remediations stay with owners: `AHI-PROMOTION-AUTHORITY-INTEGRITY`, `AHI-EVIDENCE-QUALIFICATION-INTEGRITY`, `AHI-ACTIVATION-CONSISTENCY-INTEGRITY` (ARCH:311-319). Active registration modes B-D (70.8) declarations only.

| Batch | Packages | Proposed write set | RED/GREEN (KEEP = K0) |
|-------|----------|--------------------|------------------------|
| W6-B01 promotion request and evidence completeness | 01, 02; 70.1, 70.2, 70.5, 70.8 | new `P/promotion_bridge.py` over `A/profile_promotion.py:13-26`, `A/governance_pipeline.py:19`, `A/policy_learning_approval.py:13`; `P/contracts.py`, `P/archive.py`; new `U/test_promotion_bridge.py` (ADAS:397) | `test_promotion_requires_gate_eval_archive_bundle_approval`; `test_approval_bound_to_candidate_version_scope`; `test_missing_mandatory_evidence_fails_closed`; `test_self_approval_denied` |
| W6-B02 shadow and canary | 03; 70.3, 70.4 | `P/promotion_bridge.py`; adapter over `A/canary_traffic.py`; new `I/test_candidate_promotion_flow.py` (ADAS:398) | `test_shadow_produces_no_external_effect`; `test_canary_requires_tenant_allowlist`; `test_no_default_broad_rollout` |
| W6-B03 activation consistency | 04; 70.6, 70.7 | `P/promotion_bridge.py`; reuse `A/profile_pointer_store.py:20-126` (CAS conflict error at :16). Store changes: AHI owner ticket | `test_activation_cas_conflict_rejected`; `test_stale_fence_cannot_activate`; `test_activation_idempotent`; `test_tenant_binding_enforced` |
| W6-B04 rollback and restart | 05; 70.9-70.11 | `P/promotion_bridge.py`, adapter over `A/verification_loop.py:38`; `I/test_candidate_promotion_flow.py` | `test_rollback_restores_prior_pointer`; `test_verification_failure_requests_rollback_and_archives`; `test_restart_preserves_authority_and_lineage` |
| W6-B05 enterprise isolation and trust | 06; 90.1-90.10 | `P/archive.py`, `P/sqlite_archive.py`, new `P/retention.py`, new `P/export.py`; `tests/security/runtime/adaptive/agent_design_search/` (ADAS gate) | `test_no_cross_tenant_archive_evidence_search_leak`; `test_pii_secret_scan_on_write_seal_export`; `test_retention_and_legal_hold`; `test_static_gate_bypass_via_hook_or_strategy_denied`; `test_export_tenant_scoped` |

Gates: S + `promotion-flow:pre` + `security-adas:pre` + security review checklist (90.9) + closeout report (90.10).
Entry: AHE-G4; LG-10 (W6); LG-12 (durable approval and AHI integrity owners). Exit: RM:625; AHE-G5. Production activation stays disabled (RM:49; ARCH:284).
Risks: in-memory approval store (`A/policy_learning_approval.py:23`) cannot support durable promotion claims; effect duplication in shadow; shared-mechanism edits need owner authority (ARCH:454-464).

### 2.7 W7 - Behavioral qualification

Packages AHE-W7-01..06 (RM:635-640). Obligations: cross-phase behavioral qualification (RM:156). Pilot 60 tasks in six classes; final size and thresholds need an architect-approved frozen protocol (RM:644).

| Batch | Packages | Proposed write set (no `intergrax/` product change) | Oracle / nodes |
|-------|----------|-----------------------------------------------------|----------------|
| W7-B01 protocol freeze | 01 | new `tests/qualification/ahe_w7/` (manifest schema, dataset digests, harness); protocol document (documentation publication) | `test_manifest_digest_mismatch_refuses_run`; `test_holdout_not_readable_by_search`; `test_budget_and_model_settings_pinned` |
| W7-B02 baseline and controls | 02 | `tests/qualification/ahe_w7/` runners; evidence under `.tmp/proof/AHE-W7/` | Repeated-baseline variance and budget-matched control recorded with raw run refs |
| W7-B03 adaptive and experience arms | 03, 04 | Same | Adaptive and adaptive+experience results on identical tasks/budgets; negative results kept |
| W7-B04 holdout, safety, dossier | 05, 06 | Same; dossier (documentation publication) | Contamination check; negative safety nodes; quality, cost, latency, success, intervention table |

Gates: `ticket-governance`, `plan-digest`, `ruff`, `compileall`, harness nodes, `independent-pass`, `independent-certification`; KEEP K0 on the pinned product SHA. No product fix inside W7: a defect found opens a corrective ticket and restarts affected arms on the new SHA.
Entry: AHE-G5; LG-10 (W7); LG-13 (frozen protocol, provider spend); a real root execution composition delivered before W7-B02 under a separate Execution-owner ticket (R-11, OQ-06; not one of the 33 batches, write set not yet known). Exit: RM:642; AHE-G6.
Risks: needs a real root execution composition (R-11) rather than a test-owned port; provider drift; contamination; cost.

### 2.8 W8 - Consumer and product adoption

Packages AHE-W8-01..05 (RM:652-656). Consumer ownership: Intelligence keeps wiring and acceptance (ARCH:325-340, 477); Scenario Factory consumes through existing interfaces, no private harness (ARCH:344-350).

| Batch | Packages | Proposed write set | RED/GREEN (KEEP = K0) |
|-------|----------|--------------------|------------------------|
| W8-B01 consumer contract qualification | 01 | `P/__init__.py` (export surface only); new `U/test_consumer_contract.py` | `test_public_surface_snapshot_stable`; `test_consumer_needs_no_private_import`; `test_w1_w6_records_readable` |
| W8-B02 Intelligence integration | 02 | Intelligence-owned paths under an II ticket; AHE: evidence mapping II-W7-01..06 (documentation; `docs/project/capabilities/plan/INTEGRAX_INTELLIGENCE.md:94-99`) | Owner-defined; AHE oracle: each mapped row cites a W7 evidence ID |
| W8-B03 Scenario Factory and reference scenario | 03, 04 | Scenario-owner paths under their ticket (`applications/` or `agents/`, importing `intergrax/` only through the public surface) | `test_scenario_consumes_without_duplicate_harness`; measured end-to-end benefit against baseline on frozen inputs |
| W8-B04 final independent audit | 05 | None (read-only) | Exact-SHA audit replaying K0, W7 evidence and consumer nodes |

Gates: S for B01; owner gates plus S regression for B02/B03; B04 independent certification.
Entry: AHE-G6; LG-10 (W8); LG-14. Exit: RM:658; AHE-G7.
Risks: external owner schedules; consumer need for contract change reopens W1-W6 compatibility; W8 is not a Scenario Factory prerequisite or ARCH-FREEZE gate (ARCH:348).

## 3. Open questions and adopted options

All rows are `ADOPTED (OP-5)`: planning defaults the Operator may override. None grants authority.

| ID | Question | Options | Adopted | Status |
|----|----------|---------|---------|--------|
| OQ-01 | After rebase, delta replay (DEC FACT-1/A5) or full replay? S4:63 requires every R/CP PASS on the exact candidate | a) delta only; b) full R/CP replay on the new SHA | b | ADOPTED (OP-5) |
| OQ-02 | AHE-0004 CP03 PARTIAL: hooks not replayable by verifier (VR) | a) accept partial; b) publisher records hook output bound to the SHA and verifier re-runs the underlying checks; stays PARTIAL if the verifier cannot confirm | b | ADOPTED (OP-5) |
| OQ-03 | Owner fixes: one batch ticket or per domain? | a) one AHE ticket across domains; b) one ticket per owning domain | b | ADOPTED (OP-5) |
| OQ-04 | Cancel-evidence residual and D3 branches: where? | a) W1 corrective batch before certification; b) fold into W2-B02 | a (W1-B03) | ADOPTED (OP-5) |
| OQ-05 | R-10 witness gaps | a) add nodes; b) structural arguments only | a, with certifier judgement for rows that cannot be witnessed | ADOPTED (OP-5) |
| OQ-06 | R-11 evaluation and root-port reuse | a) remediate in W1; b) request LAB-conformance judgement, remediate evaluation in W3-B01, root composition before W7; c) reject | b | ADOPTED (OP-5) |
| OQ-07 | R-12 objective/dataset digest | a) change W1 bundle; b) external evidence for W1, add digests in W3-B01 as new-version fields without altering W1 digests | b | ADOPTED (OP-5) |
| OQ-08 | R-08 CI collection | a) add ADAS to push CI; b) rely on replay evidence | a (platform CI owner) | ADOPTED (OP-5) |
| OQ-09 | W1 audit profile (commission section 0.4) | a) independent G6 audit with scoped verdict; b) IIAC v2 manifest | a (profile only; commissioning and verdict authority are LG-04, LG-06) | ADOPTED (OP-5) |
| OQ-10 | `max_parallel_nodes` allow-list values, only if the W2 plan sets none | a) {1,2,4} excluding the baseline value; b) wider range | a; W2 plan prevails | ADOPTED (OP-5) |
| OQ-11 | W2 publication mode | a) DIRECT_DEVELOPMENT; b) AUTHORIZED_INTEGRATION (PR) | b for batches changing contracts or archive (W2 onward); W1-B02/B03 stay DIRECT_DEVELOPMENT as S4:13 | ADOPTED (OP-5) |
| OQ-12 | W2 contract compatibility | a) separate W2 models and additive SQLite side table; b) schema 2.0 migration | a (W2 plan section 7) | ADOPTED (OP-5) |
| OQ-13 | Concurrent budget reservations | a) per-arm child grants, serial reconciliation; b) ledger change | a (W2 plan section 6) | ADOPTED (OP-5) |
| OQ-14 | ADAS one-phase-per-PR vs AHE batches (RM:520-528, F-AHE-05) | a) each batch is one narrowly scoped ADAS sub-phase and PR; b) combined candidates by exception | a | ADOPTED (OP-5) |
| OQ-15 | Scaffold runner AHI-ADAS-30.3 and 20.x after W2 | a) keep deferred through W8 with tracked reason; b) insert scaffold wave | a (RM:163-166 keeps obligations tracked) | ADOPTED (OP-5) |
| OQ-16 | AHI-ADAS-60 agents and 80 lab app | a) out of scope; b) include | a (RM:163-164) | ADOPTED (OP-5) |
| OQ-17 | MetaAgent / model-driven proposal (40.9) | a) interface-only, live generation off; b) enable in W4/W5 | a through W6; revisit in W7 protocol | ADOPTED (OP-5) |
| OQ-18 | Open-ended rubric judge | a) port with deterministic LAB assessor; live model advisory only with spend authorization; b) live model required | a | ADOPTED (OP-5) |
| OQ-19 | Blinding map custody | a) sealed in ADAS archive, revealed after verdict; b) external store | a | ADOPTED (OP-5) |
| OQ-20 | Experience storage | a) ADAS stores references, Memory stores knowledge; b) ADAS-owned store | a (ARCH:216-220, 447-449) | ADOPTED (OP-5) |
| OQ-21 | Placement of AHI-ADAS-50 (hooks/events) | a) core in W4-B01, custom hooks W4-B04, promotion events W6; b) all in W6 | a | ADOPTED (OP-5) |
| OQ-22 | Order of W4 and W5 | a) strictly W4 then W5; b) overlap | a (RM:666, 671) | ADOPTED (OP-5) |
| OQ-23 | W6 live shadow/canary | a) LAB controlled traffic only; b) production canary | a | ADOPTED (OP-5) |
| OQ-24 | W7 protocol proposal | a) draft 60 tasks / six classes, repeated runs, holdout split, thresholds left for architect; b) set thresholds here | a | ADOPTED (OP-5) |
| OQ-25 | W7 harness location | a) `tests/qualification/ahe_w7/`; b) product package; c) Tier-3 app | a | ADOPTED (OP-5) |
| OQ-26 | W8 AHE-side scope | a) contract tests and evidence mapping; owners write consumer code; b) AHE edits consumers | a (ARCH:477-479) | ADOPTED (OP-5) |
| OQ-27 | Inventory successor per wave | a) 61 modules plus the wave's new modules, restated in the wave plan; b) frozen 61 only | a (additive, never narrowing) | ADOPTED (OP-5) |
| OQ-28 | Certification cadence | a) certify per AHE gate (W1, G3, G4, G5, G6, G7), batch `post` certification settled there where policy allows, else left PENDING; b) certify each batch | a | ADOPTED (OP-5) |

## 4. Launch gates (not decidable by the planner)

Present each text verbatim to the stated authority. Silence is not approval.

| ID | Before | Authority | Decision text to present |
|----|--------|-----------|--------------------------|
| LG-01 | W1-B01 | Owning domains / Operator | "I authorize each owning domain to open its own ticket and fix its listed nodes of the 11 failing nodes of the 61-module inventory, without waiver or test weakening: [node list per owner]." |
| LG-02 | W1-B03 | Operator | "I authorize AHE batch W1-B03 (cancel-after-baseline evidence, admission-rejection evidence, R-10 witnesses) on the paths listed, under [ticket / confirmation that T-IGX-093-D covers it], LAB only." |
| LG-03 | W1-B04 | Platform CI owner / Operator | "I authorize a CI ticket that makes push CI collect all ADAS unit and integration tests; no existing gate is removed or weakened." |
| LG-04 | W1-B06 | Operator | "I commission one new dedicated session as independent-quality-auditor for AHE W1 on pinned SHA [S_CERT] tree [T], per the certification commission. Profile: [G6 scoped audit / IIAC]." |
| LG-05 | every product publication | Operator | "I authorize push/PR/merge of candidate [SHA] tree [tree] for [SPEC] through the [mode] route, all pre gates PASS and verifier receipt attached." (REPORT and SPEC publications likewise) |
| LG-06 | W1-B07 | Operator | "G6/IIAC: I state whether the auditor verdict is a scoped recommendation or may declare PASS, name the authority that records the verdict, and record: [verdict]." |
| LG-07 | W1-B07 | Operator | "F-AHE-08: I record formal reconciliation of the paired product/documentation publication as [disposition], including historical integration accounting at d20a3eac1 (R-09) and F-AHE-05 effect on W1 closure." |
| LG-08 | W1-B07 | Operator | "96079e5459e19fe7160735f1ceae82c579372bb3 metadata noncompliance: disposition [accept historical / other]; state whether it covers 25886fb8f, 4cb2ce92d, eaa998906, db194a97a, de8a8f9e5. History is preserved." |
| LG-09 | W2-B01, W2-B02 | Operator | "I approve PLAN_T-IGX-105-A digest [sha256] (including D-1' max_parallel_nodes allow-list [values]) and authorize execution of [W2-B01 after AHE-0004 acceptance / W2-B02-B03 after W1 formal acceptance]. LAB only; no production, promotion, W3+ authority." |
| LG-10 | each wave W3..W8 | Operator | "I authorize execution of AHE wave [Wn], batches [list], plan digest [sha256], ticket [id], LAB scope, publication mode [mode], exclusions [list]. No later wave is authorized." |
| LG-11 | W4-B02 | Memory owner / Operator | "I authorize experience persistence through Memory within [scope], retention and deletion rules [..]; trusted cross-task publication is [authorized for LAB scope X / not authorized]." |
| LG-12 | W6 | AHI and Governance owners | "I state the disposition of AHI-PROMOTION-AUTHORITY-, EVIDENCE-QUALIFICATION- and ACTIVATION-CONSISTENCY-INTEGRITY for AHE W6, and authorize [shared paths] changes under owner tickets; production activation remains prohibited." |
| LG-13 | W7-B01 execution | Architect / Operator | "I approve frozen benchmark protocol [digest]: tasks, datasets, holdout, models and settings, budgets, repetitions, acceptance thresholds; provider spend ceiling [amount]." |
| LG-14 | W8-B02, B03 | Intelligence and Scenario owners | "As owner of [domain] I authorize ticket [id] consuming AHE capability [list] at SHA [S] on paths [list]; I retain program acceptance." |
| LG-15 | each AHE gate G2..G7 | Operator with independent certifier | "AHE-G[n]: on evidence [refs] and independent verdict [ref] at SHA [S], I record [ACCEPTED_SCOPED / NOT_ACCEPTED]." |
| LG-16 | W7-B02 | Execution owner / Operator | "I authorize an Execution-owner ticket delivering a real root execution composition implementing `AdasRootExecutionPort` (R-11) for LAB qualification, write set [paths], before W7-B02; AHE does not own it." |

## 5. Launch runbook (per batch)

Roles: **Opus orchestrator** (plans, commissions, reviews; no commit - `intergrax-core.md` Autonomy), **Sonnet executor** (one writer, own worktree), **fresh Sonnet verifier** (real shell, read, test; distinct from executor, S4:59), separate auditor/certifier at gates. This allocation is the Operator's selection; no model confers authority.

| Step | Action | Actor | Done when |
|------|--------|-------|-----------|
| 0 | Entry check: gates in section 4 recorded; previous batch ACCEPTED; no other active implementation SPEC; fetch and pin baseline | Orchestrator | Recorded SHA/tree |
| 1 | Ticket `T-IGX-<NN>-<L>` under `governance/tickets/` (ID assigned after fetch; never reserve ahead) | Orchestrator / planner | Ticket + wave plan |
| 2 | Plan digest (`scripts/governance/plan_digest.py`) and Operator approval line | Planner, Operator | Digest approved (LG) |
| 3 | SPEC from `SPEC_TEMPLATE.md`, `Template version: 1.5.`, next unused AHE sequence, pinned write set, R/CP rows with `Source:` and `Expected exit:`/`Oracle:`, gates `name:pre|post`; commit one file; push | Orchestrator; push = Operator | SPEC_COMMIT on `origin/development`, binding verified |
| 4 | Executor worktree per `/igx-worktree`; `uv sync --frozen --offline --extra dev-ci` plus exact extras; CP01 readiness | Executor | Environment result recorded |
| 5 | Test-only RED commit, then correction/implementation; full gate set serially; trailer `Ref:`; English; no AI attribution | Executor | Frozen candidate SHA/tree |
| 6 | Fresh verifier replays every R/CP and focused gate on that SHA/tree | Verifier | Receipt; PASS required |
| 7 | Prepublication receipt `.tmp/file_exchange/prepublication/<SPEC_COMMIT>.json`; guarded push or PR (LG-05) | Executor prepares, Operator publishes | Remote commit verified |
| 8 | REPORT.md from `REPORT_TEMPLATE.md` for every outcome, published separately | Executor; push = Operator | REPORT on remote |
| 9 | CI on exact candidate SHA | CI | Recorded; skip is not PASS |
| 10 | Coordinator check, `scripts/governance/file_exchange_accept.py`, register row; documentation publication | Orchestrator / Coordinator | ACCEPTED |

Operating rules: one active implementation SPEC per roadmap; one pytest/`uv` process at a time, and the lock must cover all sessions on the machine (DEC records foreign runs during a verifier window); any candidate change voids witnesses and receipt; after two ineffective corrections of one cause stop and record owner and resume condition (S4:70); external CI failure authorizes no bypass; temporary files under `.tmp/`; no polling.

## 6. Effort table

Unit: minimum sessions, excluding the shared orchestrator. P = planning/ticket/SPEC preparation, E = executor, V = fresh verifier, C = auditor/certifier, X = external owner. Corrections add sessions. No time or token estimate: no measured basis.

| Batch | P | E | V | C | X | Operator actions (minimum) |
|-------|---|---|---|---|---|-----------------------------|
| W1-B01 | 0 | 0 | 0 | 0 | 7 owner areas | LG-01, owner publications |
| W1-B02 | 0 | 1 | 1 | 0 | 0 | product push, REPORT push |
| W1-B03 | 1 | 1 | 1 | 0 | 0 | LG-02, SPEC, product, REPORT |
| W1-B04 | 0 | 0 | 1 | 0 | 1 | LG-03, publication |
| W1-B05 | 1 | 0 | 1 | 0 | 0 | publication |
| W1-B06 | 0 | 0 | 0 | 1-2 | 0 | LG-04 |
| W1-B07 | 1 | 0 | 0 | 0 | 0 | LG-06..08, publication |
| W2-B01..B03 | 1 per batch (ticket exists) | 1 each | 1 each | gate (counted at G3) | 0 | LG-09; SPEC, product, REPORT each |
| W3-B01..B03 | 1 each | 1 each | 1 each | 1-2 at AHE-G3 | 0 | LG-10; SPEC, product, REPORT each |
| W4-B01..B04 | 1 each | 1 each | 1 each | at AHE-G4 | Memory (B02) | LG-10, LG-11; same |
| W5-B01..B03 | 1 each | 1 each | 1 each | 1-2 at AHE-G4 | profile owner if B03 needs it | LG-10; same |
| W6-B01..B05 | 1 each | 1 each | 1 each | 1-2 at AHE-G5 | AHI/Governance | LG-10, LG-12; same |
| W7-B01..B04 | 1 each | 1 each | 1 each | 1-2 at AHE-G6 | architect | LG-10, LG-13 |
| W8-B01 | 1 | 1 | 1 | 0 | 0 | LG-10; SPEC, product, REPORT |
| W8-B02, B03 | 1 each | 0 | 1 each | 0 | Intelligence, Scenario owners | LG-14 |
| W8-B04 | 0 | 0 | 0 | 1-2 | 0 | LG-15 |

Totals: 33 batches (7 W1, 3 W2, 3 W3, 4 W4, 3 W5, 5 W6, 4 W7, 4 W8); documentation register publications after each acceptance are additional.

## 7. Limits of this plan

- Static reading only; no test, lint or type check; product files read partly (class anchors for W3-W6 reuse targets, not their behaviour).
- W3-W8 write sets and node names are the least verified part: re-verify each against the then-current SHA while preparing the wave plan.
- Dossier statuses are pinned at `0f842fab6`; `PLAN_T-IGX-105-A.md` was read uncommitted and may have changed.
- Follow-ups outside this roadmap: owner fixes (LG-01), AHI integrity obligations (LG-12).

## 8. Orchestrator review (2026-12-04)

- Reviewed sections 0-7; consistent with DEC OP-1..OP-5, D-1' and `PLAN_T-IGX-105-A.md` at `5cb7401f6`.
- Added LG-16 (R-11 root execution composition, Execution owner) so the W7-B02 entry condition has an explicit launch gate.
- Status: LAUNCH-READY. First executable steps: LG-01 owner fixes, then W1-B02 (AHE-0004 rebase and full replay, OQ-01 b). No implementation started.

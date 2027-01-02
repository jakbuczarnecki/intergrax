# Architecture Reopen Record: Adaptive Harness product changes (AHE)

Specification: [`ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md`](../delivery-specifications/ADAPTIVE_HARNESS_DELIVERY_SPECIFICATION.md), section 1.8b, phase C.

Status: **approved under [OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), conditional on the independent audit**. This document does not itself open the freeze. Any re-freeze stays open and belongs to the Operator. The classification below is the author's.

Audit state: the first independent audit (a separate session, 2027-01-01, at head `311b08fba3b7330bb5ef2d3c9eaad6132092c580`) returned **`FAIL`**: 1 blocker (recertification not performed) and 3 major findings (rollback re-opened revoked Memory permissions; the incompatible Memory port had no contract version; strategy model calls could go uncounted). One correction round followed. **Publication still requires a positive re-audit**; none exists. The blocker is closed only by [`AHE_POST_FREEZE_RECERTIFICATION.md`](AHE_POST_FREEZE_RECERTIFICATION.md) recording real results, not by this document; whether that record closes it is for the re-audit.

**AHE-G4 / W4-04 stays `FAIL`.** Publication is not a claim that G4 passed. No W7 measurement result exists, and production adaptation is not activated.

Form: [`INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md`](INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md), "Architecture Reopen Record (Class C)".

## Identity

| Item | SHA |
| -- | -- |
| Held-path baseline `G2` (`arch_freeze_program/held_path_freeze.v1.json`, status `ACTIVE`; phase `POST_FREEZE` with exception `HPX-0001` since [OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md), before that `FREEZE_HOLD` without exceptions) | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` |
| Publication candidate before the merge | `c42aacb66062f444f2ae3195cc8f20757bde0326` |
| Merged `development` | `fb1c4a0d09b9fb1df0ab5ce72383dc5e877b3503` |
| Merge commit of the audited product surface | `84eb97fd6ff44c3de6291fbb99a7989d5df4d4ac` |
| Final product code described here (includes `development` `d500e990301d1abe0ead05cbc3831eb94f038a18`) | `13ff5c588ef353ce50031f97bca97daac1d4f774` |

After the audit failed, one correction round changed 14 held product files (`git diff --name-only c2c7d27b15374a62f13528ac1c7e8a9e42801531 13ff5c588ef353ce50031f97bca97daac1d4f774 -- intergrax`), all among the 119 listed paths. Their blobs are those of `13ff5c588e`. Exception results taken before the correction do not cover them:

- `intergrax/memory/contracts/trusted_experience.py`
- `intergrax/memory/stores/sqlite_trusted_experience_store.py`
- `intergrax/memory/trusted_experience_service.py`
- `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py`
- `intergrax/runtime/adaptive/agent_design_search/contracts.py`
- `intergrax/runtime/adaptive/agent_design_search/model_call_accounting.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py`
- `intergrax/runtime/adaptive/agent_design_search/promotion_shadow.py`
- `intergrax/runtime/adaptive/agent_design_search/search_controller.py`
- `intergrax/runtime/adaptive/agent_design_search/selection_report.py`
- `intergrax/runtime/adaptive/agent_design_search/shared_selection.py`
- `intergrax/runtime/adaptive/agent_design_search/w2_search.py`
- `intergrax/runtime/adaptive/agent_design_search/w2_settings.py`
- `intergrax/runtime/adaptive/promotion_authority.py`

Held harness files under `scripts/qualification/ahe_w7/` and `ahe_w8/` also changed after `84eb97fd6f`, so their recorded exception results are stale too. The round had also added `approved.py`, `approved_values.json` and `class_fit.py` under `ahe_w7/`; the guard denied them (122 paths). They are not part of the exception: they are being folded into listed files, and the approved set stays at 119.

The first merged `development` (`fb1c4a0d09`) has no held-path difference from `G2`.

Observation: the governance document and the guard matrix named `G2` = `bcb445293...` when this record was written; the machine record names `4d605cc0...`. This record uses the machine record. Their held-path phase statements were corrected with `OD-AHE-01`; other mentions of `bcb445293...` in those documents are not changed here.

## Trigger

1. Requalification trigger 1 of the ARCH-FREEZE post-freeze policy: held paths differ from `G2` (the guard reports 119 denied paths).
2. Class C triggers: existing public contracts change incompatibly, persisted schemas change, and promotion, routing, tool-effect and accounting authority change.

Policy consequence: in `FREEZE_HOLD` no exception is honoured, so this change was escalated to the Operator. [OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md) set the phase to `POST_FREEZE`, where the change needs an exception record.

## Scoped surface

Only the 119 held paths in the table: Adaptive Harness and ADAS, Memory trusted experience, five application composition files, a narrow part of Execution (root port, root composition, aggregate accounting, price pin, effect scope) and the Nexus tool invoker, one agent module and the `ahe_w4`, `ahe_w7`, `ahe_w8` harnesses. All other surfaces stay frozen. The held-path set has no change under `.github/`, `pyproject.toml` or `uv.lock`. `configs/pricing/model_price_table.json` also changes (version v3 to v4, two models added); it is not a held path.

## Per-path classification

Counts: **A = 26, B = 11, C = 82**, total 119. Rule applied: a changed or new public contract, Protocol, persisted schema, authority or admission decision, or composition signature is C; ambiguity is C. An optional field with a default that only carries data is B. New pure modules and new harness files are A. "A" and "M" in the third column mean added and modified against `G2`.

| # | Held path | vs G2 | Class | Reason (from the diff) |
| -- | -- | -- | -- | -- |
| 1 | `agents/lab/plan_agents.py` | A | A | New LAB agents (working and combining Reflex nodes) in agents/; no frozen contract touched. |
| 2 | `intergrax/applications/_shared/adaptive_runtime_bridge.py` | M | C | Public functions gain optional workspace_id; canary authorization and workspace now reach profile resolution (authority wiring in a composition root). |
| 3 | `intergrax/applications/_shared/adaptive_wiring.py` | M | C | wire_adaptive_profile gains stage_approvals; new field canary_authorization composes a promotion authority (composition ownership). |
| 4 | `intergrax/applications/_shared/application_composition_context.py` | M | C | Public composition context and its factory gain stage_approvals (Governance approval port in composition). |
| 5 | `intergrax/applications/_shared/environment_wiring.py` | M | C | wire_application_environment gains stage_approvals (public composition root signature). |
| 6 | `intergrax/applications/_shared/runtime_config_bridge.py` | M | C | Passes stage_approvals and request.workspace_id into the adaptive bridge: profile selection becomes workspace-scoped. |
| 7 | `intergrax/memory/contracts/experience_quality.py` | A | C | New Memory-owned public contract: quality events, states and several new Protocol ports. |
| 8 | `intergrax/memory/contracts/trusted_experience.py` | M | C | BREAKING: `TrustedExperiencePort` is `trusted_experience_port.v2`; retrieve, delete and both legal-hold methods require caller_id; new ExperiencePermission; PublicationAuthorization.quarantined. |
| 9 | `intergrax/memory/experience_quality.py` | A | C | New screening, redaction, quarantine and ranking rules that decide what Memory stores and returns. |
| 10 | `intergrax/memory/stores/sqlite_trusted_experience_store.py` | M | C | Persisted schema: new tables `trusted_experience_records` and `trusted_experience_permissions` replace the two older tables, whose rows are moved on open; new quality table; required caller_id; permission checks on reads and administration. |
| 11 | `intergrax/memory/trusted_experience_service.py` | M | C | Required caller_id (also on the in-memory `status_of`); read and administer grants enforced; quarantine, demote, compact and purge added (authority and retention semantics). |
| 12 | `intergrax/runtime/adaptive/agent_design_search/adaptive_stopping.py` | M | C | New stop reason member and optional stop_on_objective in decide_continuation (public enum and signature). |
| 13 | `intergrax/runtime/adaptive/agent_design_search/archive.py` | M | C | New retention Protocol, legal hold, compaction and purge on the archive; secret-free requirement on records. |
| 14 | `intergrax/runtime/adaptive/agent_design_search/candidate_evaluator.py` | M | C | Constructor gains thresholds, which now also carry the golden floor of the verdict; evaluations carry sealed thresholds (evidence contract). |
| 15 | `intergrax/runtime/adaptive/agent_design_search/candidate_selection.py` | M | C | select_among_candidates gains eligibility, composite and threshold parameters; decision gains composite_yielded. |
| 16 | `intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py` | M | C | dispatches_scenarios flips False to True and one_root_per_scenario is added: execution dispatch ownership semantics. |
| 17 | `intergrax/runtime/adaptive/agent_design_search/composition.py` | M | B | Composition rejects multi-surface parents (a draft kind that did not exist before); no signature change. |
| 18 | `intergrax/runtime/adaptive/agent_design_search/consumer_contracts.py` | M | C | New public consumer request and result contracts. |
| 19 | `intergrax/runtime/adaptive/agent_design_search/contract_mapping.py` | A | A | New mapping functions between consumer contracts and owner types; no Protocol or persistence. |
| 20 | `intergrax/runtime/adaptive/agent_design_search/contracts.py` | M | C | Field types widened to W2 variants, new delta and blind-draw models, new evidence fields (sealed record schema); the derived verdict takes a golden floor (admission decision). |
| 21 | `intergrax/runtime/adaptive/agent_design_search/data_authorization.py` | A | C | New authorization proof required by destructive data operations (authority). |
| 22 | `intergrax/runtime/adaptive/agent_design_search/data_lifecycle.py` | A | C | New retention, hold and purge service with an authorizer Protocol and audit events. |
| 23 | `intergrax/runtime/adaptive/agent_design_search/data_lifecycle_composition.py` | A | C | New LAB composition root for destructive data operations. |
| 24 | `intergrax/runtime/adaptive/agent_design_search/economic_evaluation.py` | A | A | New pure computation of cost per verified success and benefit interval. |
| 25 | `intergrax/runtime/adaptive/agent_design_search/evidence_export.py` | A | C | New tenant-scoped export contract that leaves the ADAS boundary. |
| 26 | `intergrax/runtime/adaptive/agent_design_search/experience_completion.py` | A | C | New follow-up Protocol that publishes to Memory. |
| 27 | `intergrax/runtime/adaptive/agent_design_search/experience_contracts.py` | M | C | New ExperiencePublicationFailed and a harmful flag on the reference contract. |
| 28 | `intergrax/runtime/adaptive/agent_design_search/experience_effect.py` | A | C | New journal Protocol and effect result contract. |
| 29 | `intergrax/runtime/adaptive/agent_design_search/experience_feedback.py` | A | C | New Protocol and actions that demote Memory experience. |
| 30 | `intergrax/runtime/adaptive/agent_design_search/experience_memory.py` | M | C | Recall contract gains refusal reason and preference sets; counterexample semantics changed. |
| 31 | `intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py` | M | C | Follows the caller_id port change; refused recall and provenance verifier types added. |
| 32 | `intergrax/runtime/adaptive/agent_design_search/experience_strategy.py` | M | C | Optional usage journal parameter on public strategy entry points. |
| 33 | `intergrax/runtime/adaptive/agent_design_search/experience_usage.py` | A | C | New usage journal Protocol and record. |
| 34 | `intergrax/runtime/adaptive/agent_design_search/experiment_allocation.py` | A | A | New pure allocation and pruning functions over the existing budget. |
| 35 | `intergrax/runtime/adaptive/agent_design_search/experiment_bridge.py` | M | C | New Protocol AdasPerScenarioRootPort and execution identity fields on public request and outcome. |
| 36 | `intergrax/runtime/adaptive/agent_design_search/experiment_budget.py` | M | C | Reservation record gains the arm flag (accounting record semantics). |
| 37 | `intergrax/runtime/adaptive/agent_design_search/hooks.py` | M | B | Only the boolean True counts as a passed gate; stricter internal hardening, no signature change. |
| 38 | `intergrax/runtime/adaptive/agent_design_search/intelligence_evidence.py` | M | C | Evidence mapping gains experience input and keeps a gap without measured W7 evidence (public evidence contract). |
| 39 | `intergrax/runtime/adaptive/agent_design_search/lab_experience_composition.py` | M | C | Public composition functions gain required usage, feedback_caller_id, journal and settings (breaking). |
| 40 | `intergrax/runtime/adaptive/agent_design_search/model_call_accounting.py` | A | C | New Protocol ports that gate, reserve and record model calls, now including W2 strategy calls. |
| 41 | `intergrax/runtime/adaptive/agent_design_search/multi_criteria.py` | M | C | New public require_bound_evidence check (tenant binding of evidence). |
| 42 | `intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py` | M | C | Implements the new reserve_model_call accounting method and durability flag. |
| 43 | `intergrax/runtime/adaptive/agent_design_search/paired_statistics.py` | A | A | New pure statistics function. |
| 44 | `intergrax/runtime/adaptive/agent_design_search/pattern_objective_source.py` | A | A | New pure conversion of mined patterns into objective proposals. |
| 45 | `intergrax/runtime/adaptive/agent_design_search/promotion_approvals.py` | M | C | BREAKING: the ADAS approval store, its schema constant and its record port are removed; ADAS now references a Governance approval. |
| 46 | `intergrax/runtime/adaptive/agent_design_search/promotion_bridge.py` | M | C | Authority type replaced by AhiCandidatePromotionAuthority; canary abort, reconcile and shadow operations added (promotion authority). |
| 47 | `intergrax/runtime/adaptive/agent_design_search/promotion_composition.py` | A | C | New LAB composition of promotion, activation and rollback (authority ownership). |
| 48 | `intergrax/runtime/adaptive/agent_design_search/promotion_contracts.py` | M | C | BREAKING: PromotionApproval, PromotionAuthorityPort and DenyingPromotionAuthority removed; request and operation fields added. |
| 49 | `intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py` | M | C | require_complete_attestations now returns a mapping; stage evidence bundle added; evidence sealed under a golden floor below 1.0 is refused. |
| 50 | `intergrax/runtime/adaptive/agent_design_search/promotion_journal.py` | M | C | Two new tables and new journal methods for shadow runs and activation verification. |
| 51 | `intergrax/runtime/adaptive/agent_design_search/promotion_owner_adapters.py` | M | C | Observed execution effect must now match evidence_bundle_digest (required field, stricter admission). |
| 52 | `intergrax/runtime/adaptive/agent_design_search/promotion_rollback_monitor.py` | M | C | New activation verifier that drives verification and rollback (promotion authority path). |
| 53 | `intergrax/runtime/adaptive/agent_design_search/promotion_shadow.py` | A | C | New shadow execution path with effect refusal (execution and authority). |
| 54 | `intergrax/runtime/adaptive/agent_design_search/public_contract.py` | A | C | Declares the only public contract surface of the package. |
| 55 | `intergrax/runtime/adaptive/agent_design_search/resource_economics.py` | M | C | New rejected-configuration and ranking types; recommendation filtering changed. |
| 56 | `intergrax/runtime/adaptive/agent_design_search/scenario_design.py` | M | C | New public scenario_search_request builder. |
| 57 | `intergrax/runtime/adaptive/agent_design_search/search_budget_store.py` | A | C | New durable schema for search budgets. |
| 58 | `intergrax/runtime/adaptive/agent_design_search/search_controller.py` | M | C | Constructor gains experience; new pairwise selection settings; strategy calls are accounted also on an exception; production mode refuses a golden floor below 1.0. |
| 59 | `intergrax/runtime/adaptive/agent_design_search/search_envelope.py` | M | C | Public report fields candidates_admitted and peak_parallelism change from int to int or None. |
| 60 | `intergrax/runtime/adaptive/agent_design_search/search_policy.py` | M | B | Monetary total summed with fsum to match the accounting authority; internal arithmetic only. |
| 61 | `intergrax/runtime/adaptive/agent_design_search/secret_rule.py` | A | A | New pure secret detection; its enforcement is classified with static_gate. |
| 62 | `intergrax/runtime/adaptive/agent_design_search/selection_report.py` | M | C | BREAKING: workspace_id required on builders and store get; report tables keyed by workspace; new run report schema. |
| 63 | `intergrax/runtime/adaptive/agent_design_search/selection_robustness.py` | M | C | Public policy method covers_held_out_text added. |
| 64 | `intergrax/runtime/adaptive/agent_design_search/shared_selection.py` | A | C | New Protocol and shared selection path that persists run reports. |
| 65 | `intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py` | M | C | Three new tables (legal holds, removed candidates) and purge semantics in the durable archive. |
| 66 | `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py` | M | C | Constructor gains environment (LAB/production read posture). |
| 67 | `intergrax/runtime/adaptive/agent_design_search/sqlite_experience_usage_journal.py` | A | C | New durable schema for experience usage. |
| 68 | `intergrax/runtime/adaptive/agent_design_search/sqlite_trial_journal.py` | M | C | New allocation and economic-evaluation tables and purge. |
| 69 | `intergrax/runtime/adaptive/agent_design_search/stage_completeness.py` | A | A | New pure completeness check over stage records. |
| 70 | `intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py` | M | C | Stage runner now requires a record store (breaking constructor). |
| 71 | `intergrax/runtime/adaptive/agent_design_search/stage_records.py` | A | C | New versioned append-only durable record and store Protocol. |
| 72 | `intergrax/runtime/adaptive/agent_design_search/static_gate.py` | M | C | Admission decision changed: whole-draft secret rejection first, per-surface rules applied to multi-surface deltas. |
| 73 | `intergrax/runtime/adaptive/agent_design_search/strategies.py` | M | C | propose gains preference parameters; new blind-control strategy and refusal type. |
| 74 | `intergrax/runtime/adaptive/agent_design_search/trials.py` | M | C | New metering and settlement Protocols; run gains arm_size and stop_before_next_arm. |
| 75 | `intergrax/runtime/adaptive/agent_design_search/w2_evidence.py` | A | A | New sealing of candidate evidence bundles from existing types. |
| 76 | `intergrax/runtime/adaptive/agent_design_search/w2_search.py` | M | C | Constructor requires settings (breaking); optional publication, experience and export authorizer; model-backed strategy calls are reserved before dispatch. |
| 77 | `intergrax/runtime/adaptive/agent_design_search/w2_settings.py` | A | C | New mandatory composition contract of every W2 search; production composition refuses a golden floor below 1.0. |
| 78 | `intergrax/runtime/adaptive/agent_design_search/w2_store.py` | M | C | Result record gains fields, the upper bound on root_executions_consumed is removed, purge added (record schema). |
| 79 | `intergrax/runtime/adaptive/canary_traffic.py` | M | C | Behaviour change: an unlisted tenant can no longer receive a canary; the percentage applies only inside the allowlist (routing authority). |
| 80 | `intergrax/runtime/adaptive/contracts.py` | M | C | Adds `HarnessOutcomeSignal.workspace_id` (default None) to a persisted contract without a schema version change; older code rejects the stored records. Ambiguity resolves to C. |
| 81 | `intergrax/runtime/adaptive/profile_mutation_store.py` | M | C | commit_workspace_apply and rollback gain operation_id (public persistence Protocol). |
| 82 | `intergrax/runtime/adaptive/profile_resolution.py` | M | C | Shadow versions no longer route traffic; canary with a recorded allocation needs a new CanaryAuthorizationPort and a workspace; workspace pointer wins. |
| 83 | `intergrax/runtime/adaptive/profile_version_store.py` | M | C | ProfileVersionStore Protocol gains two methods and a new table (breaks other implementers). |
| 84 | `intergrax/runtime/adaptive/promotion_authority.py` | M | C | New candidate promotion authority bound to Governance stage approvals; production apply requires a CANARY (or, on repeat, ACTIVE) version. |
| 85 | `intergrax/runtime/adaptive/signal_collector.py` | M | C | Carries workspace_id into the persisted signal; classified with row 80. |
| 86 | `intergrax/runtime/adaptive/signal_emission.py` | M | C | Fills workspace_id from task metadata or request; classified with row 80. |
| 87 | `intergrax/runtime/adaptive/verification_loop.py` | M | C | New verify_activation path that decides activation outcome (authority). |
| 88 | `intergrax/runtime/adaptive/verification_models.py` | M | C | VerificationCheckId base changes to StrEnum (str() result changes) and three result fields are added. |
| 89 | `intergrax/runtime/execution/budget/aggregate_accounting.py` | M | C | BREAKING: AggregateAccountingPort gains reserve_model_call; an unsettled model reservation replays as unknown and blocks admission. |
| 90 | `intergrax/runtime/execution/budget/owner_accounting_factory.py` | M | C | Product price table digest pin changes; only entries are added in the table, but a host pinning the old digest now fails closed (ambiguous, so C). |
| 91 | `intergrax/runtime/execution/external_effect_scope.py` | A | C | New execution-owned effect recording and refusal scope. |
| 92 | `intergrax/runtime/execution/root_execution_production_composition.py` | M | C | Production root composition gains a planner parameter and declares effect observation. |
| 93 | `intergrax/runtime/nexus/tools/invoker.py` | M | C | New refusal of side-effect tools while a shadow recorder is bound (execution authority in the tool path). |
| 94 | `intergrax/runtime/task/root_execution_port.py` | M | C | Root port: new tenant_mismatch refusal and tokens and cost taken from the ledger charge, both not gated by adaptive settings. |
| 95 | `scripts/qualification/ahe_w4/__init__.py` | A | A | New LAB measurement package marker. |
| 96 | `scripts/qualification/ahe_w4/__main__.py` | A | A | New command line entry for the LAB effect measurement. |
| 97 | `scripts/qualification/ahe_w4/design.v1.json` | A | A | New committed LAB design data. |
| 98 | `scripts/qualification/ahe_w4/design.v2.json` | A | A | New committed LAB design data. |
| 99 | `scripts/qualification/ahe_w4/experience_effect_run.py` | A | A | New LAB measurement harness. |
| 100 | `scripts/qualification/ahe_w4/lab_model.py` | A | A | New deterministic LAB model. |
| 101 | `scripts/qualification/ahe_w7/__main__.py` | M | B | Adds campaign commands to the existing harness entry point. |
| 102 | `scripts/qualification/ahe_w7/authoring.py` | A | A | New dataset validation for the harness. |
| 103 | `scripts/qualification/ahe_w7/campaign.py` | A | A | New campaign harness. |
| 104 | `scripts/qualification/ahe_w7/campaign_journal.py` | A | A | New append-only harness journal. |
| 105 | `scripts/qualification/ahe_w7/campaign_production.py` | A | A | New harness port over the Execution-owned root port. |
| 106 | `scripts/qualification/ahe_w7/dossier.py` | M | B | Harness dossier gains cost unit and gain-claim rules; protocol and evidence semantics of a qualification harness. |
| 107 | `scripts/qualification/ahe_w7/dry_run.py` | M | B | Small harness adjustment. |
| 108 | `scripts/qualification/ahe_w7/evidence.py` | M | B | Harness evidence bundle gains dropped arms and cost unit. |
| 109 | `scripts/qualification/ahe_w7/lab_host.py` | A | A | New LAB host of the campaign. |
| 110 | `scripts/qualification/ahe_w7/lab_plan.py` | A | A | New pinned LAB plan. |
| 111 | `scripts/qualification/ahe_w7/lab_reference_price_table.json` | A | A | New LAB reference price data. |
| 112 | `scripts/qualification/ahe_w7/local_model.py` | A | A | New local model pins and checks. |
| 113 | `scripts/qualification/ahe_w7/protocol.py` | M | B | Harness protocol gains forbidden-output and task contract checks. |
| 114 | `scripts/qualification/ahe_w8/__main__.py` | M | B | Adds the scenario runner command. |
| 115 | `scripts/qualification/ahe_w8/reference_scenario.py` | M | B | Reference scenario gains dataset definitions. |
| 116 | `scripts/qualification/ahe_w8/scenario_evidence.py` | A | A | New scenario report reader. |
| 117 | `scripts/qualification/ahe_w8/scenario_report.py` | A | A | New typed scenario report. |
| 118 | `scripts/qualification/ahe_w8/scenario_runner.py` | A | A | New scenario runner harness. |
| 119 | `scripts/qualification/ahe_w8/w7_reference.py` | M | B | One-line harness adjustment. |

## Default behaviour when adaptive features are not enabled

`AdaptiveProfile.enabled` defaults to `False` (`intergrax/contracts/host_profile_slices.py:187`, `intergrax/applications/contracts/environment_profile/sub_profiles.py:460`).

Unchanged by default:

| Path | Evidence |
| -- | -- |
| Adaptive wiring builds no stores when disabled | `intergrax/applications/_shared/adaptive_wiring.py:87` |
| Runtime config is returned without profile application when disabled | `intergrax/applications/_shared/adaptive_runtime_bridge.py:36` |
| No canary authority unless `stage_approvals` is supplied (default `None`) | `intergrax/applications/_shared/adaptive_wiring.py:71`, `:132-134`; `application_composition_context.py:53`; `environment_wiring.py:341`. No repository composition root supplies it |
| Tool side effects are refused only while a shadow recorder is bound (context default `None`) | `intergrax/runtime/nexus/tools/invoker.py:555-556`; `intergrax/runtime/execution/external_effect_scope.py:36` |

**Not unchanged, whatever the adaptive setting.** "Defaults keep the old behaviour" is therefore **false** for this change set:

| Change | Evidence | Effect |
| -- | -- | -- |
| `TrustedExperiencePort` is `trusted_experience_port.v2` and requires `caller_id` | `intergrax/memory/contracts/trusted_experience.py:36`, `:168-185` | Existing callers and implementers break |
| Read and administer permissions are enforced | `intergrax/memory/trusted_experience_service.py:242-243`, `:255`, `:267`; new table `trusted_experience_permissions` in `stores/sqlite_trusted_experience_store.py:97-101` | Existing grant rows are moved there and still publish, but cannot read or administer until granted |
| Memory screens and redacts on publication, ranks on retrieval and applies quality state (quarantine, demotion) | `intergrax/memory/trusted_experience_service.py:63-83`, `:219`; `intergrax/memory/experience_quality.py` | A publication can be stored redacted or quarantined, and retrieval can return a different set or order |
| `VerificationCheckId` is a `StrEnum` | `intergrax/runtime/adaptive/verification_models.py:21` | `str()` of a member returns its value, not `ClassName.MEMBER` |
| `tenant_mismatch` refusal at the root port | `intergrax/runtime/task/root_execution_port.py:288-290` | A run under another tenant's bound identity is refused |
| Tokens and cost of bounded runs come from the ledger charge | `intergrax/runtime/task/root_execution_port.py:444-445` | Reported numbers can differ from run metrics |
| `AggregateAccountingPort.reserve_model_call` | `intergrax/runtime/execution/budget/aggregate_accounting.py` | Other implementers must add it |
| Price table digest pin | `intergrax/runtime/execution/budget/owner_accounting_factory.py:38`, `:107-119` | A host pinning the old digest fails closed |

Changed when adaptive features **are** enabled (the composition bridge resolves no profile when they are disabled):

- Only allowlisted tenants are eligible for canary traffic, and they now receive only `canary_traffic_percent` of it. Before, an allowlisted tenant always received the canary. The default percentage is 0.0, so a listed tenant with no percentage set receives none (`intergrax/runtime/adaptive/canary_traffic.py`).
- With a `workspace_id`, a workspace active pointer wins over the tenant-wide pointer (`intergrax/runtime/adaptive/profile_resolution.py`).
- Shadow versions no longer receive traffic, and a canary with a recorded allocation needs authorization (same file).

Independent of the adaptive setting, production apply through the candidate promotion authority requires the version to be in CANARY, or already ACTIVE for a repeat (`intergrax/runtime/adaptive/promotion_authority.py`). Otherwise it is refused.

ADAS signature breaks (required parameters, removed approval types) affect callers of the ADAS package; a repository search found no consumer in `intergrax/`, `agents/` or `applications/` outside the package other than an impact-map listing.

## Strategy and assessor model calls

| Search | How a proposal strategy's calls are counted |
| -- | -- |
| W1 | After the fact: the strategy's reported usage is drained and recorded after `propose`, also when it raises. There is no prior reservation, so the calls cannot be refused in advance. W1 assessor calls are also recorded after dispatch |
| W2 | Before dispatch: a model-backed strategy (one that reports or bounds usage, and it must then do both) has one call per `propose` reserved, and settled when it ends, also when it raises. A refused reservation means the strategy is not run; unreported usage is recorded as unknown and nothing more is dispatched |

A W2 strategy that only reports usage is now refused; it must also declare `max_call_usage`.

## Golden floor

Candidate evaluation now reads `EvalThresholds.min_deterministic_pass_rate` as the lowest golden pass rate that passes. Negative and adversarial scenarios still need 1.0. Unset means 1.0, so the verdict is unchanged when unset. A caller that already set a value below 1.0 as a comparison threshold now also gets that lower verdict.

Selection at search close follows the same floor (`disqualifying_verdicts` in `selection_report.py`, since `d67c381c31`). Below 1.0, only failed **deterministic** rules on scenarios not tagged `safety`, `negative` or `adversarial` are tolerated; every other failed rule or human verdict still disqualifies the arm. With the default 1.0 nothing changes.

A value below 1.0 is LAB only: W1 production construction (`search_controller.py`), W2 production composition (`w2_settings.py`), shadow evaluation (`promotion_shadow.py`) and promotion evidence (`promotion_evidence.py`, gap `golden_floor`) refuse it. The W8 scenario runner, which ends in a promotion proposal, runs with 1.0.

Why it was added: without it the W7 measurement could not have selected any candidate. It was decided **after** a pre-freeze probe in which the local model passed 9 of 30 tasks ([`W7_FREEZE_DECISIONS.md`](ahe_w7/W7_FREEZE_DECISIONS.md), "Class-fit probe"). No W7 result exists.

Effects in LAB below 1.0: `composition.py` accepts a parent that failed golden scenarios and `resource_economics.py` counts such a run as a verified success, because both read `passed`. The evaluator's golden rate does not set `safety`-tagged golden scenarios apart, so for these two readers a failed one can be covered by the floor. A floor above 0 also acts as the overall deterministic pass-rate floor of the candidate in `compare_eval_runs`.

Class: **C**. It changes an admission decision; ambiguity is C.

## Known limitations

None of these is fixed by this publication.

- Arm identity: `canonical_execution_adapter.py` derives an `exec_<digest>` id for an aggregate of scenario executions outside the Execution owner. It starts nothing, but can be mistaken for a real execution id.
- Shadow refusal trusts the declared `side_effects` and covers only the canonical tool boundary. A tool that declares `False` untruthfully, or an effect outside the tool invoker, is not refused and reaches the outside world.
- `restore` without a workspace pointer rolls back tenant-wide and passes no operation id; the expected active version still guards it. One workspace's restore can therefore change what other workspaces of the tenant use.
- A component that makes model calls but declares no accounting protocol is not detected. Its consumption is missing from the ledger and the budget.
- `record_verification` overwrites an earlier verification, so a later pass can replace a recorded failure.
- There is no automatic rollback after the verification window has expired; a later degradation needs an Operator action.
- A W2 purge keeps a composite row whose run cannot be read, and the returned count does not report it. Data expected to be removed can remain.
- A shadow run that is already stored is returned as it is. Its record carries no golden floor, so the refusal of a floor below 1.0 applies only when a shadow run is executed.
- When a sibling call times out, the adapter's usage accounting can replace the original provider error with `ExecutionBudgetReservationError`. Only the count in the W7 measurement harness is fixed; the product side is open.

## Static-quality exception

Exception record under "Static quality policy" of the governance document (no green static gate, no merge, unless a formal accepted exception record exists).

| Item | Value |
| -- | -- |
| Gate | pyright over the 94 changed product files |
| Result | 27 errors at `13ff5c588e` against 36 at the merge base `d500e99030`, none new by file and message (implementer's run; the audit found no new error at `311b08fba3`) |
| Accepted | Decided under the Operator's delegation of 2027-01-01 ([OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md)); these are not the Operator's own words, and the Operator did not review this item |
| Scope | This publication only. It covers no new error and weakens no gate |

## Affected invariants

To be confirmed by the independent review; this is the author's impact analysis, not a verification.

| Invariant family (guard matrix) | Why it is touched |
| -- | -- |
| Execution ownership and zero bypass | Root port, root composition, scenario dispatch and shadow execution paths |
| Governance authorization | Promotion authority now rests on Governance stage approvals; canary authorization port |
| Persistence contract semantics (INV-7, `core → contract → provider → vendor`) | Memory record, permission and quality tables, ADAS and profile-version tables, the adaptive signal payload |
| Identity | Required `caller_id` and `workspace_id`; tenant mismatch refusal |
| Composition | Five `applications/_shared` files and the production root composition |
| Nexus | Planner parameter, tool invoker refusal |
| Capacity and budget | Model-call reservation in aggregate accounting |
| Tracing, evidence is not control | New evidence records feed promotion decisions only through the authority; to be verified |

The guard matrix names `tests/unit/contracts/test_decision_contract_architecture_gates.py` for the Governance authorization boundary. That file does not exist; this is pre-existing and not changed here.

## Reason and alternatives

Reason: the Adaptive Harness specification requires that promotion, activation, experience reuse and data lifecycle are owned by Governance, Memory and Execution, which cannot be done from outside those owners.

| Alternative | Assessment |
| -- | -- |
| Keep the product changes on the unpublished branch | No freeze impact; the delivered capability is not on `development` |
| Publish only class A and B paths | Not useful: the new modules depend on the C contracts |
| Make `caller_id` and the new accounting method optional to stay compatible | An optional caller identity would fail open on authorization; not recommended. A transitional adapter for third-party implementers is possible and was not built |
| New `G2` instead of an exception record | Operator decision; same evidence is needed |

## Compatibility and migration plan

| Area | Plan |
| -- | -- |
| `TrustedExperiencePort` | Now `trusted_experience_port.v2` (`TRUSTED_EXPERIENCE_PORT_CONTRACT_VERSION`): breaking, Class C, no shim. Every caller of `retrieve`, `delete`, `place_legal_hold` and `release_legal_hold` must pass `caller_id` of a principal holding the grant (`read` to retrieve, `administer` for the others). Every implementer must accept `caller_id` and refuse a caller without the grant. Callers of the in-memory `status_of`, which is not on the port, must also pass `caller_id` with a read grant. All in-repository callers are updated |
| Memory SQLite | Records and permissions live in `trusted_experience_records` and `trusted_experience_permissions`. Every open moves the rows of the older `trusted_experience` and `trusted_experience_grants` tables there in one transaction and empties the older tables. What the new tables already hold wins: a record id is not overwritten, and a principal with a permission row, revoked ones included, gains nothing. An older grant row means publish only. Operators must grant `read` and `administer` to existing principals; there is no automatic grant. Tests: `tests/unit/memory/test_sqlite_trusted_experience_rollback.py`, `test_ahs_w6_05_experience_grants.py` |
| ADAS approvals | The removed ADAS approval store is not read any more; old approval rows are not migrated. Approvals must be re-issued through Governance |
| ADAS selection reports | A table with the old tenant-only definition is migrated on open (`intergrax/runtime/adaptive/agent_design_search/selection_report.py:625-650`): old rows are kept under an empty workspace and are never served. Covered by `tests/unit/runtime/adaptive/agent_design_search/test_ahs_w6_06_archive_retention.py:243` |
| `AggregateAccountingPort`, `ProfileVersionStore` | Implementers add the new methods |
| W2 proposal strategies | A model-backed strategy declares both `max_call_usage` and `drain_model_usages` |
| `HarnessOutcomeSignal` | New optional `workspace_id`; the schema version stays `1.0.0`. New code reads old records; old code rejects new ones (see rollback) |
| Price pin | Hosts that set the old digest must update or remove the pin |
| Canary routing | Deployments relying on percentage routing of unlisted tenants must list them |

Frozen manifests: `check_arch_freeze_manifest_drift.py` reported at `c42aacb660` a difference in `layer_manifest.json` only (unit file counts; forbidden edges stay 0). The manifests were not regenerated.

## Recertification scope

Scoped, as defined in [`AHE_POST_FREEZE_RECERTIFICATION.md`](AHE_POST_FREEZE_RECERTIFICATION.md): impacted gate families, the Adaptive Harness, Memory and budget tests, compatibility, tenant and state qualification, an independent audit, and a freeze record update only after an explicit re-freeze.

## Rollback plan

1. Before merge: do not merge the publication; nothing on `development` changes.
2. After merge: revert the merge commit on `development`, which restores the held paths to `G2`; verify with the held-path guard. Remove or supersede the exception record.
3. Data: new tables and columns stay in existing databases. Back up the Memory, ADAS and adaptive signal databases before first use.
   - Memory: rolled-back code sees **no grant and no record** in a database the new code has opened, so it fails closed. Getting the records back under old code needs a restore of the backup, which also restores the grants of that time: later revocations and quarantines are lost. Rows old code writes are carried over at the next open by new code. The tests repeat the old code's SQL; they do not run the old code.
   - ADAS: older code writing a migrated `adas_selection_reports` table inserts three values into four columns and fails.
   - Adaptive signals: the stored payload now contains `workspace_id` and the older model forbids unknown fields, so rolled-back code fails to read signals written by the new code. Restore the backup or remove those rows. Not tested.
4. Runtime: disabling the adaptive profile stops the adaptive paths; it does not undo the contract changes listed above.

## Open, for the Operator

Decided by [OD-AHE-01](arch_freeze_program/operator_decisions/OD-AHE-01-POST-FREEZE-EXCEPTION-2027-01-01.md): approval of this change and the phase change to `POST_FREEZE` with one exception for the listed paths.

Still open:

- A positive independent re-audit in a separate session; the first audit returned `FAIL`. No merge without it.
- The PENDING rows of the recertification record, and a held-path exception whose results match the corrected files.
- Any re-freeze.
- Activation stays prohibited (see `ahe_w6/AHS_W6_08_ACTIVATION_POSITION.md`); this record does not change that.

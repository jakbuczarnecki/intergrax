# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P46 production delta dispositions for paths changed by merged PRs after their last covered head.

Each row describes the net change of the path since the ledger window base (or since its previous row where
that is newer) and names the PR. The head of a row is the squash-merge commit on `development` of the latest
PR that changed the path. Evidence files are part of that PR or already existed and exercise the module.
Path-exact; not an independent replay.
"""

from __future__ import annotations

from typing import Final

_H_1739: Final[str] = "204e16d624a5dfefa31dd89bfb6f75127f64ce0c"  # ECS-X-PRODV-R1 (#1739)
_H_WEBHOOK_REVERT: Final[str] = "ac91518e171c034e433ffca8f1b9267cd5ffacb3"  # AFS-W2-09-R1 (WIP) drop of PR 1667 wiring
_H_1780: Final[str] = "3b0c8e485c3ac45c9a769dd50909c6279a59773d"  # AFS-W3-23-P3 (#1780)
_H_1781: Final[str] = "09cba1adbc75487e949cc7409d77c2c6abc8137b"  # AFS-W3-23-P2 (#1781)
_H_1788: Final[str] = "9fbd1768dbe4b43e6ec266d162711e43dce62612"  # AFS-W3-23-P4 (#1788)
_H_1809: Final[str] = "74d5e8e7c0bce3aaff5c2d3eacdb81af27535e9d"  # AFS-W2-03-P13 (#1809)
_H_1811: Final[str] = "65338a36bdff5943dd4535dfab10ea2a8efa6eb0"  # ECS-X-PRODV-R5 (#1811)
_H_1812: Final[str] = "beb52a902a8dec69775102a8abfc4d94420d682d"  # AFS-W2-08-P42 (#1812)
_H_1817: Final[str] = "30f433a3d23be17c0a605b2a8b55aa27476a12b0"  # AFS-W2-08-P48 (#1817)
_H_1789: Final[str] = "b2d31edc1c5454746ed4e590c2daa01cdfff3cc2"  # AHS-XP-02 (#1789)
_H_1790: Final[str] = "12cadfc31074eae22e15a121565c881911f848fb"  # AHS-XP-05 (#1790)
_H_1792: Final[str] = "78197ad3d14ad013e65c6a6f536440f5bc3f46b2"  # AHS-XP-01 (#1792)
_H_1793: Final[str] = "40b2357402c44f86aa6a140cf9b2ae235e82e61e"  # AHS-XP-03 (#1793)
_H_1794: Final[str] = "d919674b22f913bf5c115d6f670a44550e2d7563"  # AHS-XP-04 (#1794)
_H_1795: Final[str] = "02f3d12ac2a968a6deff7d5f6d9303f0fc7a9c71"  # AFS-W2-03-P6 (#1795)
_H_1800: Final[str] = "a75edf37c873276a326fa730185ce705ce18fb4a"  # AFS-W2-03-P7 (#1800)
_H_1808: Final[str] = "91b1293b2ab4f9df0c52f78f8c4f35c6a45182b5"  # AFS-W2-08-P41 (#1808)

AFS_W2_08_P46_QUALIFICATION_HEADS: Final[frozenset[str]] = frozenset(
    {
        _H_1739,
        _H_WEBHOOK_REVERT,
        _H_1780,
        _H_1781,
        _H_1788,
        _H_1809,
        _H_1811,
        _H_1812,
        _H_1817,
        _H_1789,
        _H_1790,
        _H_1792,
        _H_1793,
        _H_1794,
        _H_1795,
        _H_1800,
        _H_1808,
    }
)

_EV_1780: Final[str] = "tests/unit/architecture/test_afs_w3_23_serving_classification.py"
DL: Final[str] = "tests/unit/runtime/execution/deadline_authority/test_narrow_child_deadline_for_budget.py"
AD: Final[str] = "tests/unit/runtime/adaptive/agent_design_search"
_EV_1788: Final[str] = "tests/unit/applications/test_nt13_unconsumed_profile_values_refused.py"
# Proven witness (ECS-S5-42-P11 S2-F8-P46): flipping the BusinessAgentDeployment default turns this test red.
_EV_1788_BAD: Final[str] = (
    "tests/unit/applications/test_nt13_unconsumed_profile_values_refused.py; "
    "tests/unit/applications/contracts/test_host_deployment_profile_business_agents_flag.py"
)
_EV_1781: Final[str] = (
    "tests/unit/agents/test_uaep_executor_context_assembly_posture.py; "
    "tests/unit/runtime/nexus/test_ecs_x_prodv_r3_posture_and_run_identity.py"
)
_EV_1800: Final[str] = (
    "tests/unit/agents/test_uaep_executor_sandbox_manager_posture.py; "
    "tests/unit/agents/test_uaep_executor_context_assembly_posture.py"
)
_EV_P41: Final[str] = (
    "tests/unit/runtime/execution/test_execution_runtime.py; "
    "tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py"
)
_P41_NOTE: Final[str] = (
    "AFS-W2-08-P41 #1808: import hygiene and quality gates only (module-level instead of function-local imports, "
    "ruff line wrapping, type annotations); no behavior change, so there is no behaviour to witness and the cited "
    "tests are import and construction smoke only, not behaviour witnesses"
)

# (head, path, disposition, regression evidence)
AFS_W2_08_P46_PROD_DELTA_ROWS: Final[tuple[tuple[str, str, str, str], ...]] = (
    # --- AFS-W3-23-P3 (#1780): direct serving sites and unwired queue worker ---
    (
        _H_1780,
        "applications/governed_contractor_application/host/factory.py",
        "AFS-W3-23-P3 #1780: the strict composition refuses GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER=true "
        "(refuse_unwired_queue_worker) because no queue worker is wired in this host; non-strict unchanged; "
        "this is the only change of the file since the ledger window base",
        _EV_1780,
    ),
    (
        _H_1780,
        "applications/research_application/host/factory.py",
        "AFS-W3-23-P3 #1780: the strict composition refuses RESEARCH_INCLUDE_QUEUE_WORKER=true "
        "(refuse_unwired_queue_worker) before the orchestration LLM profile check, which moves after "
        "production_mode is derived; non-strict unchanged; this is the only change of the file since the window base",
        _EV_1780,
    ),
    (
        _H_1780,
        "applications/governed_contractor_application/.env.example",
        "AFS-W3-23-P3 #1780: the example default GOVERNED_CONTRACTOR_INCLUDE_QUEUE_WORKER flips from true to false "
        "so the example does not request a worker the host never wires; a documented default, no code path; "
        "the shipped default is pinned by the test, which turns red when the example flips back to true",
        "applications/governed_contractor_application/tests/host/test_env_example_queue_worker_default.py",
    ),
    (
        _H_1780,
        "applications/lab_application/host/main.py",
        "AFS-W3-23-P3 #1780: the direct uvicorn entrypoint builds the lab settings once and refuses a strict profile "
        "(refuse_strict_development_serving) instead of building and serving it; the lab and non-strict path "
        "serves as before",
        _EV_1780,
    ),
    (
        _H_1780,
        "intergrax/applications/_shared/development_serving_guard.py",
        "AFS-W3-23-P3 #1780: new guard; a development or example entrypoint with a direct uvicorn.run raises "
        "DevelopmentServingRefusedError for ExecutionMode.STRICT and does nothing otherwise (fail closed)",
        _EV_1780,
    ),
    (
        _H_1780,
        "intergrax/applications/_shared/unwired_queue_worker_refusal.py",
        "AFS-W3-23-P3 #1780: new guard; raises UnwiredQueueWorkerConfigurationError when a strict composition "
        "asks for a queue worker the host does not wire, instead of ignoring the request silently (fail closed)",
        _EV_1780,
    ),
    (
        _H_1780,
        "intergrax/applications/harness/app.py",
        "AFS-W3-23-P3 #1780: HarnessApplication.serve refuses a strict execution mode through "
        "refuse_strict_development_serving before building the app; non-strict serving unchanged",
        _EV_1780,
    ),
    # --- AFS-W3-23-P4 (#1788): unconsumed NT-13 profile values ---
    (
        _H_1788,
        "intergrax/applications/_shared/environment_wiring.py",
        "AFS-W3-23-P4 #1788: wire_application_environment first calls assert_profile_values_have_a_consumer(env) "
        "so a fail-closed composition refuses a profile value no production host consumes; the rest is unchanged; "
        "this is the only change of the file since the ledger window base",
        _EV_1788,
    ),
    (
        _H_1788,
        "intergrax/applications/contracts/environment_profile/sub_profiles.py",
        "AFS-W3-23-P4 #1788 (part of the intentional removal of values no host consumes): "
        "HostDeploymentProfile no longer declares the product field "
        "business_agents_deploy_enabled; it rides on the extra-allowed profile as a product-owned flat scalar "
        "(BusinessAgentDeployment); the key keeps its name and its absent value still means disabled",
        _EV_1788_BAD,
    ),
    (
        _H_1788,
        "intergrax/applications/_shared/business_agent_deploy_wiring.py",
        "AFS-W3-23-P4 #1788: reads the deploy flag through BusinessAgentDeployment instead of the removed generic "
        "profile attribute; same flag, same name, same default; the product-only guard, the disabled default and "
        "the deploy-ready check are pinned by the test (ECS-S5-42-P15: each guard turns it red when removed)",
        "tests/unit/applications/test_business_agent_deploy_wiring.py",
    ),
    (
        _H_1788,
        "intergrax/applications/contracts/business_agent_deployment.py",
        "AFS-W3-23-P4 #1788: new application-owned model for the business_agents_deploy_enabled key (extra forbidden, "
        "frozen, only flat scalar keys with the business_agents_ prefix) with conversion to HostDeploymentProfile",
        _EV_1788_BAD,
    ),
    (
        _H_1788,
        "intergrax/applications/_shared/unconsumed_profile_value_admission.py",
        "AFS-W3-23-P4 #1788: new admission and an intentional removal of values no host consumes "
        "(the product defaults no longer declare delegated invocation correlation durability REQUIRED "
        "or tenant fairness quotas, and the harness defaults state durability "
        "DISABLED); on a fail-closed composition a profile that asks for delegated "
        "invocation correlation durability, tenant fairness quotas or a business outcome webhook, none of which a "
        "production host consumes, is refused with a typed error naming the field; neutral values and the "
        "laboratory posture stay valid",
        _EV_1788,
    ),
    (
        _H_WEBHOOK_REVERT,
        "intergrax/applications/_shared/business_outcome_webhook_verifier.py",
        "AFS-W2-09 #1667 production consumers and their removal (AFS-W2-09-R1 ac91518e1): the net change since the "
        "ledger window base is the Mapping import from collections.abc and, since ECS-S5-42-P1 #1861, the comparison "
        "of hmac.compare_digest over both values encoded with surrogatepass, so a non-ASCII signature header is "
        "refused as an invalid signature instead of raising TypeError; a valid signature is verified as before; "
        "the encoding and the comparison are pinned by the test (ECS-S5-42-P15: both mutations turn it red)",
        "tests/unit/applications/test_business_outcome_webhook.py",
    ),
    # --- ECS-X-PRODV-R1 (#1739): worker claim slot ---
    (
        _H_1739,
        "intergrax/queueing/providers/document_store/colocated_worker.py",
        "ECS-X-PRODV-R1 #1739: drain_once delegates to _drain; a claim slot held by the caller is handed over to "
        "the claimed rows in one step (rows replace the slot, count once) and is released if the claim raises, so "
        "the in-flight count neither double-counts a running row nor leaks a slot; claiming, handling and "
        "shutdown semantics are unchanged; this is the only change of the file since the ledger window base",
        "tests/unit/queueing/test_document_store_worker_in_flight_count.py",
    ),
    # --- AFS-W3-23-P2 (#1781): UAEP context assembly posture, typed posture access ---
    (
        _H_1781,
        "intergrax/runtime/nexus/posture_contract.py",
        "AFS-W3-23-P2 #1781: new PostureDeclaring protocol and declared_production_mode(collaborator, default); "
        "require_production_collaborator and effective_posture read the declared posture through it instead of "
        "getattr; a collaborator that declares nothing still yields the default, so the verdicts are unchanged",
        _EV_1781,
    ),
    (
        _H_1781,
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "AFS-W3-23-P2 #1781: the UAEP executor posture is read with declared_production_mode instead of getattr; "
        "the production_mode guard is unchanged; this is the only change since the previous row",
        _EV_1781,
    ),
    (
        _H_1781,
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "AFS-W3-23-P2 #1781: set_retry_policy reads the retry engine posture with declared_production_mode instead "
        "of getattr; the bool check and the refusal are unchanged; this is the only change since the previous row",
        _EV_1781,
    ),
    # --- AFS-W2-03-P7 (#1800): unset sandbox manager in the strict UAEP posture ---
    (
        _H_1800,
        "intergrax/runtime/sandbox/unconfigured_manager.py",
        "AFS-W2-03-P7 #1800: new refusing SandboxSessionManager stand-in; creates nothing on disk and raises "
        "SandboxManagerNotConfiguredError on every use, so the strict posture never defaults a manager "
        "(EDER-F-0141 leg b)",
        _EV_1800,
    ),
    (
        _H_1800,
        "intergrax/runtime/nexus/nexus_loop.py",
        "AFS-W2-03-P7 #1800: an unset sandbox_manager becomes UnconfiguredSandboxSessionManager when "
        "production_mode is set and SandboxSessionManager otherwise; a supplied manager and the non-production "
        "default are unchanged; this is the only change since the previous row",
        _EV_1800,
    ),
    (
        _H_1800,
        "intergrax/runtime/nexus/uaep/uaep_executor.py",
        "AFS-W3-23-P2 #1781 and AFS-W2-03-P7 #1800 (with ECS-S5-27-N2 posture rows): UAEPExecutor takes "
        "production_mode and exposes it as a property, passes it to the kernel session, refuses with "
        "UAEPBlockedError a strict run that lacks the context engine or the LLM adapter, and replaces an unset "
        "sandbox manager by the refusing stand-in in the strict posture; the non-strict defaults are unchanged",
        _EV_1800,
    ),
    # --- AFS-W2-03-P6 (#1795): invoker terminal classification ---
    (
        _H_1795,
        "intergrax/runtime/nexus/tools/invoker.py",
        "AFS-W2-03-P6 #1795: one helper _record_physical_failure_terminal classifies a failed physical attempt "
        "(cooperative cancellation, uncertain terminal, else failed) and both invoker branches use it, so the "
        "future.result() branch now also records cooperative cancellation like the submit branch (EDER-D-0072); "
        "this is the only change of the file since the ledger window base",
        "tests/unit/runtime/nexus/tools/test_tool_life_x_p6_terminal_classification_symmetry.py",
    ),
    # --- AHS-XP-01 (#1792) / AHS-XP-02 (#1789): execution-owned ports and ADAS adapters ---
    (
        _H_1792,
        "intergrax/runtime/task/root_execution_port.py",
        "AHS-XP-01 #1792: new Execution-owned root execution port; runs one task through the canonical "
        "UnifiedTaskRunner with admission, an optional sandbox requirement and a per-run budget, and derives run_id "
        "from the effective configuration digest and a per-execution nonce; consumers depend on it, it depends on "
        "none",
        "tests/unit/runtime/task/test_root_execution_port.py",
    ),
    (
        _H_1792,
        "intergrax/runtime/adaptive/agent_design_search/canonical_execution_adapter.py",
        "AHS-XP-01 #1792: new ADAS adapter that only maps the ADAS request and outcome onto the Execution-owned "
        "CanonicalRootExecutionPort; no execution logic lives in it; the run identity and configuration binding "
        "(a broken binding is not a success), the refused admission mapping and the applied configuration "
        "attestation are pinned by the unit test (ECS-S5-42-P15 mutations turn it red); the refusal path is also "
        "pinned by the integration test",
        f"{AD}/test_canonical_execution_adapter.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py",
    ),
    (
        _H_1792,
        "intergrax/runtime/adaptive/agent_design_search/w2_search.py",
        "AHS-XP-01 #1792: the search accepts production_execution next to the experiment bridge and resolves the "
        "bridge through resolve_experiment_bridge; an explicit bridge behaves as before; this is the only change "
        "of the file since the ledger window base; the controller refuses no execution path and both paths, and "
        "builds the production bridge only from production_execution (ECS-S5-42-P15 mutations turn the unit "
        "test red)",
        f"{AD}/test_w2_search.py",
    ),
    (
        _H_1792,
        "intergrax/runtime/execution/deadline_authority/projection.py",
        "AHS-XP-01 #1792: new narrow_child_deadline_for_budget reads the requested wall-time limit of a RunBudget "
        "and delegates to narrow_child_deadline_at_utc, so the field read lives in the deadline authority; the "
        "narrowing arithmetic is unchanged; the parent bound, the budget bound, the boundary and the no-deadline "
        "case are pinned by the unit test (ECS-S5-42-P15: min to max and a dropped wall-time argument turn it red)",
        DL,
    ),
    (
        _H_1792,
        "intergrax/runtime/execution/child.py",
        "AHS-XP-01 #1792: the child deadline is narrowed through narrow_child_deadline_for_budget (same value as "
        "before); the rest is import order and ruff line wrapping; no change of admission, budget or lineage; the "
        "narrowing value is witnessed through the projection unit test (child delegates to it), the rest of the "
        "row has no behaviour of its own",
        DL,
    ),
    (
        _H_1789,
        "intergrax/runtime/execution/budget/aggregate_accounting.py",
        "AHS-XP-02 #1789: new Execution-owned aggregate accounting port and price source; search-wide consumption "
        "is kept as append-only canonical records from which totals are re-derived, limits come from the caller's "
        "authorized objective and the port only enforces them (no second budget authority)",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py",
    ),
    (
        _H_1789,
        "intergrax/runtime/adaptive/agent_design_search/owner_accounting_adapter.py",
        "AHS-XP-02 #1789: new ADAS adapter that delegates every accounting call to the owner port and holds no "
        "ledger; the SQLite ADAS accounting becomes a cache",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py",
    ),
    (
        _H_1789,
        "intergrax/runtime/adaptive/agent_design_search/search_controller.py",
        "AHS-XP-01 #1792 and AHS-XP-02 #1789: the controller accepts production_execution and resolves its bridge "
        "through resolve_experiment_bridge, and without injected accounting settings it opens the owner "
        "aggregate accounting with the objective's authorized limits (per-arm bound is the whole allowance, so "
        "the admitted run budget is not narrowed); injected settings behave as before",
        "tests/unit/runtime/adaptive/agent_design_search/test_ahs_xp_02_aggregate_accounting.py; "
        "tests/integration/runtime/adaptive/agent_design_search/test_production_execution_path.py",
    ),
    # --- AHS-XP-03 (#1793): Memory-owned trusted experience port ---
    (
        _H_1793,
        "intergrax/memory/contracts/trusted_experience.py",
        "AHS-XP-03 #1793: new Memory-owned contract for trusted harness experience (publication request, record "
        "status, outcome kind, port protocol); experience never grants execution permission and never crosses a "
        "tenant or workspace boundary",
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        _H_1793,
        "intergrax/memory/trusted_experience_service.py",
        "AHS-XP-03 #1793: new reference implementation of the port; deny by default (only granted publishers "
        "publish, a refusal stores nothing), retrieval bounded to tenant and workspace with trust, freshness and "
        "retention, legal hold suspends use and blocks deletion; Memory's own clock (not the consumer reference "
        "time) also expires a record, pinned by the ECS-S5-42-P15 test; the grant check and the scope check turn "
        "the test red when removed",
        "tests/unit/memory/test_trusted_experience_port.py",
    ),
    (
        _H_1793,
        "intergrax/memory/stores/sqlite_trusted_experience_store.py",
        "AHS-XP-03 #1793: new SQLite persistence for trusted experience (records, authorizations, grants, holds, "
        "deletions); every statement is keyed by tenant and workspace",
        "tests/unit/memory/test_sqlite_trusted_experience_store.py",
    ),
    (
        _H_1793,
        "intergrax/runtime/adaptive/agent_design_search/experience_port_adapter.py",
        "AHS-XP-03 #1793: new ADAS production path to the Memory port; ADAS keeps references only, the archive "
        "re-corroborates every retrieved reference, a refused publication raises and a refused or failing "
        "retrieval yields an empty truncated recall (fail closed); the LAB-only flag, the failing recall, the tenant "
        "guard and the confidence range are pinned by the test (ECS-S5-42-P15: each mutation turns it red)",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_1793,
        "intergrax/runtime/adaptive/agent_design_search/experience_strategy.py",
        "AHS-XP-03 #1793: the strategies take an ExperienceRecaller protocol (recall only) instead of the concrete "
        "AdasExperienceMemory so the port-backed default and the LAB adapter both fit; recall behavior unchanged; "
        "typing Protocol and annotations only, no behavior change, so there is no behaviour to witness; the cited "
        "test is the integration smoke of the strategies over the adapter, not a witness of this row",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    (
        _H_1793,
        "intergrax/runtime/adaptive/agent_design_search/sqlite_experience_store.py",
        "AHS-XP-03 #1793: documentation only; the store is marked a LAB-only reference index and the Memory-owned "
        "port is named as the trusted store; no code change, no behaviour to witness; the cited test is the "
        "integration smoke only",
        "tests/unit/runtime/adaptive/agent_design_search/test_experience_port_integration.py",
    ),
    # --- AHS-XP-04 (#1794): promotion authority ---
    (
        _H_1794,
        "intergrax/runtime/adaptive/promotion_authority.py",
        "AHS-XP-04 #1794: new scope-bound PromotionDecision issued by AHI-owned code and re-verified at mutation; "
        "passed_all_gates is cross-checked against the gate results, a package changed after the decision is "
        "refused by digest, and a required human decision that is not recorded (or has no approval store) fails "
        "closed; the digest refusal is pinned by the ECS-S5-42-P15 tests (the verifier refuses a changed package, and "
        "a changed package registered as issued still promotes nothing), which turn red without the digest check",
        "tests/unit/runtime/adaptive/test_promotion_authority_decision.py",
    ),
    (
        _H_1794,
        "intergrax/runtime/adaptive/adaptation_executor.py",
        "AHS-XP-04 #1794: new decide_promotion port; apply takes the decision (issuing it when absent), verifies it "
        "against the package, tenant, task class, artifact type and version, requires the expected active "
        "version, and uses gates_actually_passed instead of the package flag; every added check refuses, none "
        "relaxes an existing one; removing the decision verification in apply turns the test red",
        "tests/unit/runtime/adaptive/test_promotion_authority_decision.py",
    ),
    # --- AHS-XP-05 (#1790): stage-aware evidence ---
    (
        _H_1790,
        "intergrax/runtime/adaptive/profile_promotion.py",
        "AHS-XP-05 #1790: promotion stages and mandatory evidence items per stage (shadow, canary, production) "
        "with attested items exposed through attested_evidence_for_stage; the bundle carries security, shadow and "
        "canary references and a request is refused for every mandatory item of its target stage that is missing "
        "(the base items stay mandatory)",
        "tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py",
    ),
    (
        _H_1790,
        "intergrax/runtime/adaptive/agent_design_search/promotion_evidence.py",
        "AHS-XP-05 #1790: the mandatory attestation kinds of a stage are taken from the AHI owner's public port "
        "(attested_evidence_for_stage) instead of a local table; an item with no matching evidence kind is "
        "reported as unsupported, so a gap is never silently dropped",
        "tests/unit/runtime/adaptive/test_profile_promotion_evidence_xp05.py; "
        "tests/unit/runtime/adaptive/agent_design_search/test_w6_promotion.py",
    ),
    # --- AFS-W2-08-P41 (#1808): runtime/execution import hygiene (and the posture rows of earlier PRs) ---
    (
        _H_1808,
        "intergrax/runtime/execution/agent_runtime_context.py",
        _P41_NOTE + "; the type-ignore on the trace store open is removed",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/application_environment_context_composition.py",
        _P41_NOTE,
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/environment_orchestration_materialization.py",
        _P41_NOTE,
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "ECS-X-POSTURE-HOST #1717, ECS-S5-27-N2 #1734, ECS-X-PRODV-R2 #1751, AFS-W3-23-P2 #1781: the posture of the "
        "production planner and classifiers is carried through (production_mode property on both planners via "
        "declared_production_mode, production_mode passed to every classifier built from the spec); "
        "AFS-W2-08-P41 #1808: function-local imports moved to module level; no other change since the previous row",
        "tests/unit/applications/test_ecs_x_posture_host_planner.py; "
        "tests/unit/applications/test_orchestration_wiring.py",
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/runtime.py",
        _P41_NOTE + "; this is the only change since the AFS-W2-08-P32 row",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/trace_persistence_models_bridge.py",
        _P41_NOTE + "; only the return annotation of the COMPAT-X __getattr__ shim changes",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/nexus/engine/runtime_state.py",
        _P41_NOTE + "; RuntimeContext is imported under TYPE_CHECKING",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/agent_runtime_io.py",
        _P41_NOTE + "; Any annotations narrow to object",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/host_runtime_config.py",
        _P41_NOTE + "; Any annotations narrow to object",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/suspended_operation/agent_governance_reentry_grant.py",
        _P41_NOTE + "; timezone.utc becomes the equal datetime.UTC",
        _EV_P41,
    ),
    (
        _H_1808,
        "intergrax/runtime/execution/worker_qualified_capability_execution_async_adapter.py",
        _P41_NOTE,
        _EV_P41,
    ),
    # --- AFS-W2-03-P13 (#1809): durable security audit trail in the product host ---
    (
        _H_1809,
        "intergrax/applications/_shared/security_audit_trail_wiring.py",
        "AFS-W2-03-P13 #1809 (EDER-D-0135): resolve_security_audit_trail_wiring takes the host tenant_id and writes "
        "its two bootstrap entries under it (falling back to env.profile_id), so the per-tenant hash chain "
        "continues across restarts under the host tenant; the docstring states that regions are in-process "
        "bookkeeping over one evidence trail and not multi-region durability; the wiring itself is unchanged; the "
        "host tenant, the profile fallback for a missing or blank tenant and the chain across a restart are pinned "
        "by the test (ECS-S5-42-P15 mutations turn it red)",
        "tests/unit/applications/test_security_audit_trail_wiring_host_tenant.py",
    ),
    (
        _H_1809,
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W2-03-P13 #1809 (EDER-D-0135): the host composes the durable security audit trail the profile declares "
        "through resolve_security_audit_trail_wiring, with the same audit evidence persistence as the governance "
        "boundary (now a local value instead of an inline expression), and exposes it as security_audit_trail "
        "(None for a lab host or a disabled flag); the persistence selection is unchanged. Witness node that "
        "proves the claim: test_strict_product_host_composes_and_exposes_the_durable_security_audit_trail in the "
        "cited file (added by ECS-S5-42-P23 #1923; it asserts the strict host exposes a non-None enabled trail "
        "with a replicated report and that a recorded event is readable). The other tests of the file (task "
        "control wiring) do not reference the trail; the independent verdict V2 (S2-F8-P46-D1) found the file "
        "unpinned before that node existed",
        "tests/unit/applications/test_harness_task_control_wiring.py",
    ),
    # --- ECS-X-PRODV-R5 (#1811): graph executor posture covers engine, UAEP executor and context manager ---
    (
        _H_1811,
        "intergrax/runtime/nexus/posture_contract.py",
        "ECS-X-PRODV-R5 #1811: new posture_gaps(router, roles) names the router and every role whose collaborator "
        "does not declare production_mode is True; effective_posture is now `not posture_gaps(...)` with the same "
        "verdicts; require_production_collaborator adds the collaborator's posture_gaps to its refusal text; "
        "refusals only gain information",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_1811,
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-X-PRODV-R5 #1811: the executor posture is no longer the router, retry engine and handoff alone; "
        "production_mode is true only when posture_gaps is empty, and posture_gaps also covers the agent engine, "
        "the UAEP executor the engine uses and the context manager, so a production graph executor over a "
        "non-production collaborator now reports non-production (stricter, never more permissive)",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_1811,
        "intergrax/runtime/nexus/agents/agent_engine.py",
        "ECS-X-PRODV-R5 #1811: AgentEngine exposes the posture it was built with as a production_mode property "
        "(declared posture for the graph executor); the constructor guard on the UAEP executor is unchanged",
        "tests/unit/runtime/nexus/test_ecs_x_prodv_r5_executor_posture_coverage.py",
    ),
    (
        _H_1811,
        "intergrax/runtime/nexus/context/context_manager.py",
        "ECS-X-PRODV-R5 #1811: the context manager declares production_mode as true only with both a context engine "
        "and an LLM adapter (the canonical assembly path); without them it assembles the lab way and declares "
        "non-production; assembly itself is unchanged; the cited R5 coverage test stays green when the declaration "
        "is mutated, so the declared posture is pinned by the context manager test (ECS-S5-42-P15)",
        "tests/unit/runtime/nexus/context/test_context_manager_v2.py",
    ),
    # --- AFS-W2-08-P42 (#1812): pre-existing reds fixed at their causes ---
    (
        _H_1812,
        "intergrax/applications/_shared/profile_resolution/execution_admission.py",
        "AFS-W2-08-P42 #1812: on a checkpoint resume that rotated the root ExecutionId and has no pin of its own, "
        "the effective profile revision pinned for the predecessor root is pinned again for the new root, so the "
        "new segment stays on the predecessor's revision and not the current host revision; with no predecessor "
        "pin the behavior is unchanged; the rest is import order",
        "tests/unit/applications/test_effective_profile_revision_adoption.py",
    ),
    (
        _H_1817,
        "intergrax/runtime/resilience/dependency_attempt_execution_boundary.py",
        "AFS-W2-08-P42 #1812 and AFS-W2-08-P48 #1817: a shutdown that wins the race is re-checked under the registry "
        "lock, so no attempt is admitted into a closing boundary, and it surfaces "
        "DependencyAttemptExecutionBoundaryClosedError instead of a private exception or a foreign CancelledError; "
        "drain waits for active acquire calls and pending acquire terminals as well as in-flight handoffs, so a "
        "permit release is never lost; the open path is unchanged",
        "tests/unit/runtime/resilience/test_dependency_attempt_execution_boundary.py",
    ),
    (
        _H_1812,
        "applications/poc_template_application/host/factory.py",
        "AFS-W2-08-P42 #1812: the factory bootstraps the application integration catalog with the full preset "
        "before composing the host; nothing else changes",
        "tests/unit/applications/test_harness_task_control_wiring.py",
    ),
)

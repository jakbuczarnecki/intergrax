# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP3 production delta disposition (paths whose latest change had no row written for it)."""

from __future__ import annotations

from typing import Final

# Revision of `development` at which the regression evidence below was run green (see
# docs/project/maintainers/qualification/enterprise_campaign/ECS-S2-01/REPIN_3.md). Path-exact; not an
# independent replay. The product tree of this revision equals the tree of the branch that carries the rows.
ECS_S2_01_RP3_QUALIFICATION_HEAD: Final[str] = "5da1f1462bfc8168581bba5ccc2b21e5b0f11160"

_EV_ATTESTATION: Final[str] = "tests/unit/agent_distribution/test_rw_supply_attestation_and_revocation.py"
_EV_HOST_BINDING: Final[str] = "tests/unit/agents/fleet/test_host_binding_mig7.py"
_EV_POSTURE_RETRY: Final[str] = "tests/unit/runtime/nexus/test_ecs_x_posture_planner_retry_selection.py"
_EV_POSTURE_HANDOFF: Final[str] = "tests/unit/runtime/nexus/handoff/test_ecs_x_posture_handoff.py"
_EV_POSTURE_HOST: Final[str] = "tests/unit/applications/test_ecs_x_posture_host_planner.py"
_EV_IMPACT_MAP: Final[str] = "tests/qualification/ent_audit_x/unit/test_changed_since_impact_map.py"

ECS_S2_01_RP3_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "intergrax/agent_distribution/admin_service.py",
        "ECS-S5-13-RES #1692: the attestation checks of the admin service moved to assert_trust_record_attested and "
        "reassert_stored_attestation (same checks); revision admission re-verifies the material stored with each "
        "enabled installation when attestation enforcement is composed, an installation that stores none is not "
        "refused for it; it can only refuse",
        _EV_ATTESTATION,
    ),
    (
        "intergrax/applications/_shared/deploy_activate_pipeline.py",
        "ECS-S5-13-RES #1692: docstring of RevisionTrustAdmissionState only (stored attestation material is "
        "re-verified at revision admission); no behaviour change",
        _EV_ATTESTATION,
    ),
    (
        "applications/governed_contractor_application/deploy/linux/single-node-production-profile-v1/"
        "intergrax-gca-strict-production.env.example",
        "ECS-S5-13-RES #1692: comment only; the package trust file is documented with its keys revocation_state, "
        "max_qualification_age_seconds and publisher_keys; no value or behaviour change",
        "tests/unit/applications/governed_contractor/test_gca_strict_serving_trust_admission.py",
    ),
    (
        "intergrax/runtime/architecture/online_evaluation_registry.py",
        "ECS-S5-13-RES #1692: an absent and a foreign observation id are refused alike with "
        "OnlineEvaluationObservationUnavailableError (a tenant boundary error and a KeyError); no cross-tenant "
        "existence signal; a readable own row still wins",
        "tests/unit/runtime/security/test_rw_supply_fail_open_set.py",
    ),
    (
        "intergrax/applications/_shared/package_wiring.py",
        "AFS-W2-08 P15 #1698: a contract-id-only agent binding (no agent type, no import path) outside the strict "
        "product profile becomes an AGENT dependency with constraint * when the authority holds no snapshot for it; "
        "under strict product it still takes the fail-closed revision authority path; a binding without agent code "
        "is skipped when contract snapshots are taken",
        _EV_HOST_BINDING,
    ),
    (
        "intergrax/applications/_shared/roster_agent_contract_authority.py",
        "AFS-W2-08 P15 #1698: contract_for_binding stays fail-closed for a contract-id-only binding (no agent type, "
        "no import path): there is no agent code to snapshot",
        _EV_HOST_BINDING,
    ),
    (
        "intergrax/applications/_shared/host_orchestration_environment_resolution.py",
        "ECS-X-POSTURE-HOST #1717: the planning spec carries production_mode, true exactly for the strict "
        "execution mode; nothing else is resolved differently",
        _EV_POSTURE_HOST,
    ),
    (
        "intergrax/contracts/host_orchestration_environment.py",
        "ECS-X-POSTURE-HOST #1717: the planning spec gains the required field production_mode",
        _EV_POSTURE_HOST,
    ),
    (
        "intergrax/runtime/execution/host_orchestration_planner_classifier_wiring.py",
        "ECS-X-POSTURE-HOST #1717: the TaskPlanner built from the planning spec receives the host production "
        "posture; a non-strict host plans as before",
        _EV_POSTURE_HOST,
    ),
    (
        "intergrax/runtime/nexus/planning/task_planner.py",
        "ECS-X-POSTURE #1708: TaskPlanner takes production_mode (default False) and, when set, selects only "
        "routable agents by capability, by fallback and as candidates; default behaviour unchanged",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/retry/retry_engine.py",
        "ECS-X-POSTURE #1708: the retry engine takes production_mode (default False) and, when set, picks "
        "alternative agents from routable agents only; default behaviour unchanged",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/nexus_loop.py",
        "ECS-X-POSTURE #1708: the loop builds its default planner and its default retry engine with the loop "
        "production posture; no change when the caller supplies them",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/planning/nexus_llm_plan_builder.py",
        "ECS-X-POSTURE #1708: the fallback plan lists routable agents for the fallback production posture instead "
        "of a fixed False",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/planning/nexus_plan_bridge.py",
        "ECS-X-POSTURE #1708: the bridge lists routable agents for the fallback production posture instead of a "
        "fixed False",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-X-POSTURE #1708: the default retry engine, also when the policy is replaced, is built with the router "
        "production posture; no change outside production",
        _EV_POSTURE_RETRY,
    ),
    (
        "intergrax/runtime/nexus/execution/graph_executor.py",
        "ECS-X-POSTURE-HANDOFF #1715: the default handoff coordinator is built with the router production posture",
        _EV_POSTURE_HANDOFF,
    ),
    (
        "intergrax/runtime/nexus/handoff/coordinator.py",
        "ECS-X-POSTURE-HANDOFF #1715: the coordinator takes production_mode (default False); in production a handoff "
        "to a target that is not routable is refused with HandoffValidationError and capability lookup returns "
        "routable agents only; default behaviour unchanged",
        _EV_POSTURE_HANDOFF,
    ),
    (
        "intergrax/platform/enterprise_audit/impact_map.py",
        "ECS-S1-16 #1657: PDC domain impact rules gain exact-file entries with domain ids for product modules added "
        "after the earlier mappings; no FULL entry and no exclusion",
        _EV_IMPACT_MAP,
    ),
    (
        "intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json",
        "ECS-S1-16 #1657: the changed-since impact map data gains the same exact-file entries (domain ids only)",
        _EV_IMPACT_MAP,
    ),
)

# Revision of `development` (#1726) that contains #1725; the rows below were checked at it.
ECS_S2_01_RP3_A07_QUALIFICATION_HEAD: Final[str] = "cee8531e6b5f5fafca20ce15b47c2d618cd861a4"

ECS_S2_01_RP3_A07_PROD_DELTA_BATCHES: Final[tuple[tuple[str, str, str], ...]] = (
    (
        "applications/local_workspace_application/hosting/foreground.py",
        "ECS-S5-13-A07 #1725: the hosted foreground runner captures the built app through "
        "on_app_built and passes the hosted supervisor a DeferredAppActiveWorkController over it, "
        "so the hosted shutdown drains the sync worker; an idle controller before the app exists",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/hosting/profile.py",
        "ECS-S5-13-A07 #1725: the hosted profile, its runtime factory and the runtime carry an "
        "optional on_app_built callback, invoked with the built app; default None, no behaviour "
        "change without it",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/hosting/runtime.py",
        "ECS-S5-13-A07 #1725: the hosted runtime calls on_app_built with the built app before serving; default None",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/serving/workspace_routes.py",
        "ECS-S5-13-A07 #1725: the mounted app registers its owned sync worker as "
        "queue_active_work_sources, which the hosted shutdown stops, drains and cancels; no route "
        "changed",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
        "ECS-S5-13-A07 #1725: new test file, the witness itself (drain, refusal of new claims, "
        "grace period, mounted-app registration, foreground wiring)",
        "applications/local_workspace_application/tests/hosting/test_hosted_sync_runtime_drain.py",
    ),
    (
        "applications/local_workspace_application/tests/hosting/test_hosted_foreground.py",
        "ECS-S5-13-A07 #1725: the test double accepts the new on_app_built keyword; no assertion changed",
        "applications/local_workspace_application/tests/hosting/test_hosted_foreground.py",
    ),
)

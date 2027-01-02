# © Artur Czarnecki. All rights reserved.

"""TENANT-X-R1 authority mechanism reconciliation (frozen P0 mechanisms → semantic scope + owner)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Final

from tests.qualification.tenant_x._authority_semantics import (
    TenantAuthorityMechanism,
    build_authority_mechanisms,
    classify_authority_duplicate_mechanisms,
    is_positive_mint_rewrite,
)
from tests.qualification.tenant_x._inventory import get_tenant_x_inventory
from tests.qualification.tenant_x._r1_root_selectors import (
    build_r1_root_selector_inventory,
    sanctioned_root_selectors_from_inventory,
)
from tests.qualification.tenant_x._r1_types import (
    R1AuthorityDuplicateParticipation,
    R1AuthorityMechanismResolution,
    R1MechanismAuthorityClass,
)
from tests.qualification.tenant_x._types import (
    TenantAuthorityOwnerDisposition,
    TenantAuthorityScopeEvidence,
    TenantAuthoritySemanticRole,
    TenantSurfaceRecord,
)

# AFS-W3-18 removed the local-dev literal rewrite in the admin routes (FRZ-TEN-10); retired ids kept for audit.
# Part A (T-IGX-051-A) removed harness literal mint from environment_wiring; retired id kept for audit trail.
R1_RETIRED_P0_AUTHORITY_MECHANISM_IDS: Final[tuple[str, ...]] = (
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/applications/_shared/environment_wiring.py::literal_rewrite::wire_application_environment",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/applications/_shared/agent_platform_admin_routes.py::"
    "literal_rewrite::resolve_agent_platform_admin_request_identity",
    # ECS-S5-42-A4B (EQOA-A4-027, OPD-08) removed the hosted sandbox tenant literal in lab tool wiring.
    "APPLICATION_BOUNDARY|TENANT_SCOPE_REWRITE|domain:external_operations|"
    "applications/lab_application/host/tool_wiring.py::literal_rewrite::wire_lab_tools",
)

R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS: Final[tuple[str, ...]] = (
    "AGENTS_RUNTIME|DEFAULT_SUBSTITUTION|domain:background_work|"
    "agents/external_contractor_adapter/external_work_adapter.py::default_substitution",
    "APPLICATION_BOUNDARY|TENANT_SCOPE_REWRITE|domain:external_operations|"
    "applications/governed_contractor_application/host/cli_commands.py::literal_rewrite::_retry_attestation",
    "APPLICATION_BOUNDARY|TENANT_SCOPE_REWRITE|domain:external_operations|"
    "applications/governed_contractor_application/host/offline_demo.py::literal_rewrite::_acceptance",
    "APPLICATION_BOUNDARY|TENANT_SCOPE_REWRITE|domain:external_operations|"
    "applications/governed_contractor_application/host/offline_demo.py::literal_rewrite::"
    "run_offline_governed_contractor_demo",
    "APPLICATION_BOUNDARY|TENANT_SCOPE_REWRITE|domain:external_operations|"
    "applications/local_workspace_application/serving/workspace_routes.py::scope_widening",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/applications/_shared/environment_wiring.py::mint_positive::wire_application_environment",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/runtime/execution/decision_finalization_conformance.py::"
    "literal_rewrite::assert_concurrent_finalization_race",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/runtime/execution/decision_finalization_conformance.py::"
    "literal_rewrite::assert_concurrent_idempotent_replay",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/runtime/execution/decision_finalization_conformance.py::"
    "literal_rewrite::assert_decision_finalization_persistence_conformance",
    "EXECUTION|ROOT_TENANT_SELECTION|domain:runtime_request_execution|"
    "intergrax/runtime/task/agent_capability_intake.py::literal_rewrite::task_envelope_from_task_context",
    "INTEGRATIONS|TENANT_SCOPE_REWRITE|domain:integration_resolution|"
    "intergrax/integrations/_shared/p8/factories.py::scope_widening",
    "INTEGRATIONS|TENANT_SCOPE_REWRITE|domain:integration_resolution|"
    "intergrax/integrations/providers/vector_store/lancedb/opens.py::scope_widening",
    "INTEGRATIONS|TENANT_SCOPE_REWRITE|domain:provider_extensions|"
    "intergrax/fastapi_core/auth/providers/allow_all.py::literal_rewrite::authenticate",
    "PLATFORM_CORE|DEFAULT_SUBSTITUTION|domain:diagnostics|"
    "intergrax/llm_adapters/tracking/observability_bridge.py::default_substitution",
    "PLATFORM_CORE|DEFAULT_SUBSTITUTION|domain:rag|"
    "intergrax/rag/tracking/observability_bridge.py::default_substitution",
    "PLATFORM_CORE|TENANT_SCOPE_REWRITE|domain:rag|"
    "intergrax/rag/bootstrap/entry_point_load.py::literal_rewrite::collect_rag_plugin_load_evidence",
    "PLATFORM_CORE|TENANT_SCOPE_REWRITE|domain:rag|"
    "intergrax/rag/evaluation/load_soak.py::literal_rewrite::build_soak_retrieval_service",
    "PLATFORM_CORE|TENANT_SCOPE_REWRITE|domain:rag|"
    "intergrax/rag/evaluation/load_soak.py::literal_rewrite::run_retrieval_load_soak",
    "PLATFORM_CORE|TENANT_SCOPE_REWRITE|domain:tool_invocation|"
    "intergrax/tools/providers/records/service.py::literal_rewrite::_store_partition",
    "TRACEABILITY|TENANT_SCOPE_REWRITE|domain:evidence|"
    "intergrax/runtime/adaptive/l4_runtime_evidence.py::literal_rewrite::build_harness_baseline_signals",
    "TRACEABILITY|TENANT_SCOPE_REWRITE|domain:evidence|"
    "intergrax/runtime/architecture/maturity_gate_evidence.py::literal_rewrite::_evaluate_security_harness_baseline",
)

R1_P0_AUTHORITY_MECHANISM_COUNT: Final[int] = len(R1_FROZEN_P0_AUTHORITY_MECHANISM_IDS)


def _p0_mint_surfaces(inventory: tuple[TenantSurfaceRecord, ...]) -> tuple[TenantSurfaceRecord, ...]:
    out: list[TenantSurfaceRecord] = []
    for record in inventory:
        role = record.authority_semantic_role
        if role == TenantAuthoritySemanticRole.MINT_OR_REWRITE_AUTHORITY and is_positive_mint_rewrite(role, record):
            out.append(record)
    return tuple(out)


def _resolution_for(mechanism: TenantAuthorityMechanism) -> R1AuthorityMechanismResolution:
    mid = mechanism.mechanism_id
    decision = mechanism.decision_kind.value

    if "agents/external_contractor_adapter" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="TRACEABILITY",
            authority_scope="agent_adapter_observability_default",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.OBSERVABILITY_NON_TENANT,
            canonical_contract="agents/external_contractor_adapter/external_work_adapter.py",
            notes="Default substitution for adapter telemetry \u2014 not production tenant admission",
            owner_evidence=("production_composition_boundary: agents tier-2 adapter telemetry only",),
            scope_evidence_refs=("structural: default label on observability path \u2014 no admission authority",),
            production_classification_evidence=(
                "not reachable as canonical root tenant admission \u2014 observability-only contract",
            ),
        )
    if mid.startswith("APPLICATION_BOUNDARY|"):
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="APPLICATION_BOUNDARY",
            authority_scope="application_demo_ingress_tenant",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.APPLICATION_LOCAL_INGRESS,
            canonical_contract="applications/*/host/* (Tier-3 ingress only)",
            notes="Application-local demo/offline literals \u2014 cannot override platform root admission",
            owner_evidence=("production_composition_boundary: Tier-3 application ingress",),
            scope_evidence_refs=("explicit: application host wiring bounded outside platform root",),
            production_classification_evidence=(
                "test/conformance-only and Tier-3 paths \u2014 not platform composition root",
            ),
        )
    if "decision_finalization_conformance.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="EXECUTION",
            authority_scope="conformance_harness_tenant_fixture",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.CONFORMANCE_OR_QUALIFICATION_ONLY,
            canonical_contract="intergrax/runtime/execution/decision_finalization_conformance.py",
            notes="Conformance factory defaults \u2014 isolated tenant-a/b fixtures, not runtime admission",
            owner_evidence=("qualification_historical: conformance module entrypoint only",),
            scope_evidence_refs=("explicit: conformance factory tenant-a/b fixtures",),
            production_classification_evidence=("conformance-only entrypoint \u2014 not production root",),
        )
    if "environment_wiring.py" in mid and "mint_positive" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="APPLICATION_BOUNDARY",
            authority_scope="host_composition_sandbox_tenant",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.APPLICATION_LOCAL_INGRESS,
            canonical_contract="intergrax/applications/_shared/environment_wiring.py",
            notes="T-IGX-051-A Part A: host-normalized tenant binds hosted sandbox session",
            owner_evidence=("production_composition_boundary: wire_application_environment",),
            scope_evidence_refs=("structural: normalized host tenant propagated to resolve_hosted_sandbox_session",),
            production_classification_evidence=(
                "Tier-3 host composition ingress \u2014 subordinate to root admission; not competing platform root",
            ),
        )
    if "agent_platform_admin_routes.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="APPLICATION_BOUNDARY",
            authority_scope="application_environment_binding_tenant",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.APPLICATION_LOCAL_INGRESS,
            canonical_contract="intergrax/applications/_shared/agent_platform_admin_routes.py",
            notes="Application admin ingress \u2014 bounded Tier-3 request identity",
            owner_evidence=("production_composition_boundary: intergrax/applications/_shared",),
            scope_evidence_refs=("explicit: admin route request identity binding",),
            production_classification_evidence=("application Tier-3 boundary outside platform root",),
        )
    if "intergrax/cli/external_work.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="EXECUTION",
            authority_scope="cli_operator_attestation_context",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.APPLICATION_LOCAL_INGRESS,
            canonical_contract="intergrax/cli/external_work.py",
            notes="CLI attestation retry context \u2014 operator tooling, not competing root selector",
            owner_evidence=("production_composition_boundary: CLI operator tooling",),
            scope_evidence_refs=("explicit: attestation retry context \u2014 subordinate to admitted execution",),
            production_classification_evidence=("operator CLI \u2014 not root admission port",),
        )
    if "agent_capability_intake.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="EXECUTION",
            authority_scope="capability_routing_sentinel_envelope",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.NON_AUTHORITATIVE_ROUTING,
            canonical_contract="intergrax/runtime/task/agent_capability_intake.py",
            notes=(
                "task_envelope_from_task_context uses tenant_id=user_id=routing sentinel for "
                "Agent.can_handle \u2014 not customer/execution/governance/provider/state tenant"
            ),
            owner_evidence=("canonical_contract: intergrax/runtime/task/agent_capability_intake.py",),
            scope_evidence_refs=(
                "structural: TaskEnvelope(tenant_id='routing', user_id='routing') literal sentinel",
                "structural: coordinator → select_best_routable_agent → can_handle only",
                "structural: contracts/task_envelope.py::task_envelope_for_capability_routing same sentinel",
            ),
            production_classification_evidence=(
                "NON_AUTHORITATIVE_ROUTING \u2014 capability match / agent selection pre-check only",
                "no RootExecutionAuthorityAdmissionRequest port",
            ),
        )
    if "integrations/_shared/p8/factories.py" in mid or "lancedb/opens.py" in mid:
        contract = (
            "intergrax/integrations/_shared/p8/factories.py::create_lancedb_vector_store"
            if "factories.py" in mid
            else "intergrax/integrations/providers/vector_store/lancedb/opens.py::_open_rag_store"
        )
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="INTEGRATIONS",
            authority_scope="vector_store_provider_local_scope_pin",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CANDIDATE,
            authority_class=R1MechanismAuthorityClass.INTEGRATION_DEMO_OR_DEV_SEAM,
            canonical_contract=contract,
            notes="VectorStore client pins scope.tenant_id on first write \u2014 not platform root admission",
            owner_evidence=("structural: integration provider construction seam \u2014 INTEGRATIONS tier",),
            scope_evidence_refs=(
                "structural: _tenant_id assigned from VectorStoreScope.tenant_id on first add_records only",
                "structural: validate_scope/validate_records \u2014 cannot rewrite scope tenant independently",
            ),
            production_classification_evidence=(
                "not reachable from canonical production admission \u2014 provider-local vector scope only",
                "cannot select root tenant \u2014 no RootExecutionAuthorityAdmission port",
                "cannot override admitted tenant \u2014 validate_scope enforces scope tenant",
                "cannot create execution authority \u2014 VectorStore contract only",
                "cannot bypass Integration Catalog \u2014 factory returns catalog-wrapped RestVectorStoreIntegration",
            ),
        )
    if "allow_all.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="INTEGRATIONS",
            authority_scope="dev_auth_provider_compatibility",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.INTEGRATION_DEMO_OR_DEV_SEAM,
            canonical_contract="intergrax/fastapi_core/auth/providers/allow_all.py",
            notes="Development auth provider \u2014 not production tenant mint authority",
            owner_evidence=("explicit dev-only provider registration: allow_all auth provider",),
            scope_evidence_refs=("structural: dev auth provider \u2014 no tenant mint",),
            production_classification_evidence=("explicit dev-only provider \u2014 not production admission",),
        )
    if "observability_bridge.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="TRACEABILITY",
            authority_scope="observability_tracking_default_label",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.OBSERVABILITY_NON_TENANT,
            canonical_contract="**/tracking/observability_bridge.py",
            notes="Tracking label default \u2014 LEGAL_NON_TENANT on critical admission paths",
            owner_evidence=("production_composition_boundary: observability tracking only",),
            scope_evidence_refs=("structural: tracking default label \u2014 no execution authority",),
            production_classification_evidence=("observability-only \u2014 no execution/provider/state authority",),
        )
    if "rag/evaluation/load_soak.py" in mid or "rag/bootstrap/entry_point_load.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="PLATFORM_CORE",
            authority_scope="rag_evaluation_harness_tenant",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.EVALUATION_OR_LOAD_HARNESS,
            canonical_contract="intergrax/rag/evaluation/*",
            notes="RAG load/evaluation harness literals \u2014 not cross-tenant production authority",
            owner_evidence=("qualification_historical: RAG evaluation harness entrypoints",),
            scope_evidence_refs=("explicit: load/evaluation harness literals",),
            production_classification_evidence=("evaluation harness \u2014 not production composition root",),
        )
    if "tools/providers/records/service.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="PLATFORM_CORE",
            authority_scope="records_store_partition_confinement",
            scope_evidence=TenantAuthorityScopeEvidence.STRUCTURAL_CURRENT_HEAD,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.SANCTIONED_SEMANTIC_AUTHORITY,
            canonical_contract="intergrax/tools/providers/records/service.py::_store_partition",
            notes=(
                "AFS-W3-23-P13: the records tools prefix the store partition with the percent-encoded "
                "tenant of the wiring context; the tenant is read from ToolWiringContext, never chosen "
                "by the tool input"
            ),
            owner_evidence=("production_composition_boundary: tool provider wiring (ToolWiringContext.tenant_id)",),
            scope_evidence_refs=(
                "structural: _store_partition reads ctx.tenant_id only and narrows the partition to it",
                "structural: a context without tenant refuses the reserved partition prefix",
            ),
            production_classification_evidence=(
                "NON_ROOT_DERIVATION: subordinate to root admission, confines storage to the admitted tenant",
                "cannot select a root tenant and cannot widen scope; it only narrows the partition",
            ),
        )
    if "l4_runtime_evidence.py" in mid or "maturity_gate_evidence.py" in mid:
        return R1AuthorityMechanismResolution(
            mechanism_id=mid,
            decision_kind=decision,
            semantic_owner="TRACEABILITY",
            authority_scope="qualification_evidence_harness_tenant",
            scope_evidence=TenantAuthorityScopeEvidence.EXPLICIT_CONTRACT,
            owner_disposition=TenantAuthorityOwnerDisposition.OWNER_CONFIRMED,
            authority_class=R1MechanismAuthorityClass.CONFORMANCE_OR_QUALIFICATION_ONLY,
            canonical_contract="intergrax/runtime/**/**_evidence.py",
            notes="Harness baseline evidence builders \u2014 qualification-only tenant literals",
            owner_evidence=("qualification_historical: maturity/l4 evidence builders",),
            scope_evidence_refs=("explicit: qualification evidence harness tenants",),
            production_classification_evidence=("qualification-only builders \u2014 not runtime admission",),
        )
    return R1AuthorityMechanismResolution(
        mechanism_id=mid,
        decision_kind=decision,
        semantic_owner=mechanism.semantic_owner,
        authority_scope=f"unresolved:{mechanism.authority_scope}",
        scope_evidence=TenantAuthorityScopeEvidence.UNKNOWN,
        owner_disposition=TenantAuthorityOwnerDisposition.OWNER_UNRESOLVED,
        authority_class=R1MechanismAuthorityClass.SANCTIONED_SEMANTIC_AUTHORITY,
        canonical_contract="UNKNOWN",
        notes="No R1 overlay \u2014 BLOCKER",
        owner_evidence=(),
        scope_evidence_refs=("unresolved: no bounded R1 evidence attached",),
        production_classification_evidence=(),
    )


def build_r1_authority_resolutions(
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> tuple[R1AuthorityMechanismResolution, ...]:
    inv = inventory if inventory is not None else get_tenant_x_inventory()
    mechanisms = build_authority_mechanisms(_p0_mint_surfaces(inv))
    return tuple(_resolution_for(m) for m in mechanisms)


def apply_r1_mechanism_overlay(
    mechanism: TenantAuthorityMechanism,
    resolution: R1AuthorityMechanismResolution,
) -> TenantAuthorityMechanism:
    return replace(
        mechanism,
        semantic_owner=resolution.semantic_owner,
        authority_scope=resolution.authority_scope,
        authority_scope_evidence=resolution.scope_evidence,
        owner_disposition=resolution.owner_disposition,
    )


def build_r1_overlay_mechanisms(
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> tuple[TenantAuthorityMechanism, ...]:
    inv = inventory if inventory is not None else get_tenant_x_inventory()
    base = build_authority_mechanisms(_p0_mint_surfaces(inv))
    resolutions = {r.mechanism_id: r for r in build_r1_authority_resolutions(inv)}
    return tuple(
        apply_r1_mechanism_overlay(m, resolutions[m.mechanism_id]) for m in base if m.mechanism_id in resolutions
    )


def build_sanctioned_root_tenant_selectors(
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> tuple[str, ...]:
    inv = inventory if inventory is not None else get_tenant_x_inventory()
    _ = build_r1_root_selector_inventory(inv)
    return sanctioned_root_selectors_from_inventory(build_r1_root_selector_inventory(inv))


SANCTIONED_ROOT_TENANT_SELECTORS: Final[tuple[str, ...]] = build_sanctioned_root_tenant_selectors()

_SUBORDINATE_DERIVATION_MARKERS: Final[tuple[str, ...]] = (
    "NON_ROOT_DERIVATION",
    "subordinate to root admission",
    "subordinate to admitted",
)


def r1_authority_duplicate_participation(
    resolution: R1AuthorityMechanismResolution,
) -> R1AuthorityDuplicateParticipation:
    cls = resolution.authority_class
    if cls == R1MechanismAuthorityClass.NON_AUTHORITATIVE_ROUTING:
        return R1AuthorityDuplicateParticipation.ROUTING_NON_AUTHORITY
    if cls == R1MechanismAuthorityClass.SANCTIONED_SEMANTIC_AUTHORITY:
        evidence = " ".join(resolution.production_classification_evidence).lower()
        if any(marker.lower() in evidence for marker in _SUBORDINATE_DERIVATION_MARKERS):
            return R1AuthorityDuplicateParticipation.SUBORDINATE_DERIVATION
        if not resolution.production_classification_evidence:
            return R1AuthorityDuplicateParticipation.UNKNOWN
        return R1AuthorityDuplicateParticipation.CRITICAL_AUTHORITY
    if cls == R1MechanismAuthorityClass.APPLICATION_LOCAL_INGRESS:
        return R1AuthorityDuplicateParticipation.APPLICATION_LOCAL
    if cls in {
        R1MechanismAuthorityClass.CONFORMANCE_OR_QUALIFICATION_ONLY,
        R1MechanismAuthorityClass.EVALUATION_OR_LOAD_HARNESS,
    }:
        return R1AuthorityDuplicateParticipation.HARNESS_ONLY
    if cls == R1MechanismAuthorityClass.OBSERVABILITY_NON_TENANT:
        return R1AuthorityDuplicateParticipation.OBSERVABILITY_NON_AUTHORITY
    if cls == R1MechanismAuthorityClass.INTEGRATION_DEMO_OR_DEV_SEAM:
        if resolution.production_classification_evidence:
            return R1AuthorityDuplicateParticipation.DEV_COMPATIBILITY_SEAM
        return R1AuthorityDuplicateParticipation.UNKNOWN
    return R1AuthorityDuplicateParticipation.UNKNOWN


@dataclass(frozen=True, slots=True)
class R1ScopedDuplicateAuthorityReview:
    authority_mechanisms_total: int
    critical_authority_participant_ids: tuple[str, ...]
    non_authority_participant_ids: tuple[str, ...]
    unknown_participation_ids: tuple[str, ...]
    critical_duplicate_confirmed_ids: tuple[str, ...]
    critical_duplicate_unresolved_ids: tuple[str, ...]
    non_critical_owner_scope_uncertainty_ids: tuple[str, ...]


def _non_critical_owner_scope_uncertainty(
    resolutions: tuple[R1AuthorityMechanismResolution, ...],
    participation: dict[str, R1AuthorityDuplicateParticipation],
) -> tuple[str, ...]:
    out: list[str] = []
    for resolution in resolutions:
        part = participation[resolution.mechanism_id]
        if part in {
            R1AuthorityDuplicateParticipation.CRITICAL_AUTHORITY,
            R1AuthorityDuplicateParticipation.UNKNOWN,
        }:
            continue
        uncertain_owner = resolution.owner_disposition in {
            TenantAuthorityOwnerDisposition.OWNER_CANDIDATE,
            TenantAuthorityOwnerDisposition.OWNER_UNRESOLVED,
        }
        uncertain_scope = resolution.scope_evidence in {
            TenantAuthorityScopeEvidence.DOMAIN_FALLBACK,
            TenantAuthorityScopeEvidence.UNKNOWN,
        }
        if uncertain_owner or uncertain_scope:
            out.append(resolution.mechanism_id)
    return tuple(sorted(out))


def build_r1_scoped_duplicate_authority_review(
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> R1ScopedDuplicateAuthorityReview:
    inv = inventory if inventory is not None else get_tenant_x_inventory()
    resolutions = build_r1_authority_resolutions(inv)
    mechanisms = build_r1_overlay_mechanisms(inv)
    participation = {r.mechanism_id: r1_authority_duplicate_participation(r) for r in resolutions}

    critical_ids: list[str] = []
    non_authority_ids: list[str] = []
    unknown_ids: list[str] = []
    for resolution in resolutions:
        part = participation[resolution.mechanism_id]
        if part == R1AuthorityDuplicateParticipation.CRITICAL_AUTHORITY:
            critical_ids.append(resolution.mechanism_id)
        elif part == R1AuthorityDuplicateParticipation.UNKNOWN:
            unknown_ids.append(resolution.mechanism_id)
        else:
            non_authority_ids.append(resolution.mechanism_id)

    critical_mechanisms = tuple(m for m in mechanisms if m.mechanism_id in critical_ids)
    duplicate_review = classify_authority_duplicate_mechanisms(critical_mechanisms)

    return R1ScopedDuplicateAuthorityReview(
        authority_mechanisms_total=len(resolutions),
        critical_authority_participant_ids=tuple(sorted(critical_ids)),
        non_authority_participant_ids=tuple(sorted(non_authority_ids)),
        unknown_participation_ids=tuple(sorted(unknown_ids)),
        critical_duplicate_confirmed_ids=duplicate_review.confirmed_duplicate_mechanism_ids,
        critical_duplicate_unresolved_ids=duplicate_review.unresolved_duplicate_mechanism_ids,
        non_critical_owner_scope_uncertainty_ids=_non_critical_owner_scope_uncertainty(resolutions, participation),
    )


def r1_duplicate_authority_unresolved(
    mechanisms: tuple[TenantAuthorityMechanism, ...],
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> tuple[str, ...]:
    _ = mechanisms
    review = build_r1_scoped_duplicate_authority_review(inventory)
    return review.critical_duplicate_unresolved_ids


def r1_duplicate_authority_confirmed(
    mechanisms: tuple[TenantAuthorityMechanism, ...],
    inventory: tuple[TenantSurfaceRecord, ...] | None = None,
) -> tuple[str, ...]:
    _ = mechanisms
    review = build_r1_scoped_duplicate_authority_review(inventory)
    return review.critical_duplicate_confirmed_ids


def r1_critical_scope_unresolved(
    resolutions: tuple[R1AuthorityMechanismResolution, ...],
) -> tuple[str, ...]:
    return tuple(
        r.mechanism_id
        for r in resolutions
        if r.scope_evidence in {TenantAuthorityScopeEvidence.DOMAIN_FALLBACK, TenantAuthorityScopeEvidence.UNKNOWN}
        and r.authority_class == R1MechanismAuthorityClass.SANCTIONED_SEMANTIC_AUTHORITY
    )


def r1_critical_owner_unresolved(
    resolutions: tuple[R1AuthorityMechanismResolution, ...],
) -> tuple[str, ...]:
    return tuple(
        r.mechanism_id
        for r in resolutions
        if r.owner_disposition
        in {
            TenantAuthorityOwnerDisposition.OWNER_UNRESOLVED,
            TenantAuthorityOwnerDisposition.OWNER_CANDIDATE,
        }
        and r.authority_class == R1MechanismAuthorityClass.SANCTIONED_SEMANTIC_AUTHORITY
    )

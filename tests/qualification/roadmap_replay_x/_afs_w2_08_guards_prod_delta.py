# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08 production delta disposition (architecture guard repairs, package P12)."""

from __future__ import annotations

from typing import Final

# Commit of the AFS-W2-08 branch that carries the product change and the green guard below.
# Path-exact; not an independent replay.
AFS_W2_08_GUARDS_QUALIFICATION_HEAD: Final[str] = "b5e58463195c51a894434582d829fb4c949b3f60"

AFS_W2_08_GUARDS_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/events/planner_events.py",
        "AFS-W2-08 eec1: record_plan_failed takes tenant_id, run_id and request_metadata instead of the "
        "execution RuntimeState, so the events plane no longer imports execution control; the emitted "
        "PLAN_FAILED event is unchanged (the function has no in-tree caller)",
        "tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py",
    ),
    (
        "intergrax/contracts/delegated_invocation_correlation.py",
        "AFS-W2-08 P12: typ ratchet: require_correlation_tenant_id is annotated str, not object; check unchanged",
        "tests/unit/architecture/test_afs_w3_16_typ_ratchet_no_headroom.py",
    ),
    (
        "intergrax/integrations/registry/catalog.py",
        "AFS-W2-08 P12: augment_integration_contract_specs takes wrap_factory; only the owner registers the row",
        "tests/unit/applications/test_catalog_hot_reload_bypass_inventory.py",
    ),
    (
        "intergrax/integrations/providers/embedding_provider/openai/register.py",
        "AFS-W2-08 P12: contributes the embedding category through the catalog owner; no direct register_integration",
        "tests/unit/applications/test_catalog_hot_reload_bypass_inventory.py",
    ),
    (
        "intergrax/integrations/providers/embedding_provider/ollama/register.py",
        "AFS-W2-08 P12: contributes the embedding category through the catalog owner; no direct register_integration",
        "tests/unit/applications/test_catalog_hot_reload_bypass_inventory.py",
    ),
    (
        "intergrax/runtime/llm/model_call_runtime_evidence_adapter.py",
        "AFS-W2-08 P12: tool definitions pass the canonical resolver before dispatch to the wrapped adapter",
        "tests/unit/architecture/test_ebh_2e_r2_r1_r1_canonical_tool_definition_runtime_enforcement.py",
    ),
    (
        "intergrax/runtime/governance/orchestration_governance_evidence_composition.py",
        "AFS-W2-08 P12: governance accepts only EvidencePersistencePort; adaptation moved to the host wiring",
        "tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py",
    ),
    (
        "intergrax/applications/_shared/harness_host_runtime.py",
        "AFS-W2-08 P12: adapts the runtime event store to EvidencePersistencePort before governance composition",
        "tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py",
    ),
    (
        "intergrax/applications/_shared/harness_meaningful_side_effect_authorization_wiring.py",
        "AFS-W2-08 P12: adapts the runtime event persistence to EvidencePersistencePort before governance composition",
        "tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py",
    ),
    (
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        "AFS-W2-08 P12: in-flight ExecutionAdapter decorator moved unchanged into the execution adapter package",
        "tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py",
    ),
    (
        "intergrax/applications/_shared/queue_active_work.py",
        "AFS-W2-08 P12: keeps the drain controller wiring only; lifecycle start delegation left the applications zone",
        "tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py",
    ),
    (
        "intergrax/applications/_shared/queue_worker_wiring.py",
        "AFS-W2-08 P12: imports the in-flight adapter from the execution adapter package",
        "tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py",
    ),
)

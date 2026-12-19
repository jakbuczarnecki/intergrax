# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08 production delta disposition (architecture guard repairs, package P12)."""

from __future__ import annotations

from typing import Final

# Commit of the consolidated guard branch that carries the product change and the guard below.
# Path-exact; not an independent replay.
AFS_W2_08_GUARDS_QUALIFICATION_HEAD: Final[str] = "10cf9808a6c0846ff7972d5245a0464ce63ce130"

AFS_W2_08_GUARDS_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/events/planner_events.py",
        "AFS-W2-08 eec1: record_plan_failed takes tenant_id, run_id and request_metadata instead of the "
        "execution RuntimeState, so the events plane no longer imports execution control; the emitted "
        "PLAN_FAILED event is unchanged (the function has no in-tree caller)",
        "tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py",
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
        "intergrax/applications/_shared/queue_worker_wiring.py",
        "AFS-W2-08 P12: imports the in-flight adapter from the execution adapter package",
        "tests/unit/runtime/architecture/test_npsc4_1_execution_boundary_hardening_gate.py",
    ),
)

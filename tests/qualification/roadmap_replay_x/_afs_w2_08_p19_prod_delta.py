# © Artur Czarnecki. All rights reserved.

"""AFS-W2-08-P19 production delta disposition (runtime/application architecture boundary repairs)."""

from __future__ import annotations

from typing import Final

# Commit of the AFS-W2-08-P19 branch at which the regression evidence below was run (offline).
# Path-exact; not an independent replay.
AFS_W2_08_P19_QUALIFICATION_HEAD: Final[str] = "d892f1f79d804c4dd6e1d1193003abbc07deedcf"

_EVIDENCE_GOVERNANCE: Final[str] = "tests/unit/runtime/architecture/test_npsc42_h1_governance_boundary_freeze.py"
_EVIDENCE_QUEUE: Final[str] = "tests/unit/hosting/shutdown/test_drain_negative_real_controller.py"
_EVIDENCE_BREAKER: Final[str] = "tests/unit/architecture/test_ebh_3_dependency_ownership_gate.py"
_EVIDENCE_TOOLS: Final[str] = "tests/unit/architecture/test_ebh_4_r1_nexus_encapsulation_gate.py"

AFS_W2_08_P19_PROD_DELTA_BATCHES: Final[tuple[tuple[str, ...], ...]] = (
    (
        "intergrax/runtime/governance/orchestration_governance_evidence_composition.py",
        "AFS-W2-08: governance types its evidence input by the execution evidence port only; "
        "runtime event stores satisfy that port",
        _EVIDENCE_GOVERNANCE,
    ),
    (
        "intergrax/applications/_shared/queue_active_work.py",
        "intergrax/fastapi_core/execution/adapters/in_flight_adapter.py",
        "AFS-W2-08: the in-flight ExecutionAdapter decorator moved unchanged to the execution adapters "
        "package, which owns lifecycle start",
        _EVIDENCE_QUEUE,
    ),
    (
        "intergrax/applications/_shared/venv_bundle_runtime_agent_factory_resolver.py",
        "AFS-W2-08: artifact modules are looked up only under the load lock, so a concurrent resolution "
        "never receives a partially initialized module",
        "tests/unit/applications/test_venv_bundle_runtime_agent_factory_resolver.py",
    ),
    (
        "intergrax/integrations/_shared/circuit_breaker.py",
        "intergrax/integrations/registry/circuit_breakers.py",
        "AFS-W2-08: the breaker factory is defined beside the breaker and re-exported by the sanctioned surface",
        _EVIDENCE_BREAKER,
    ),
    (
        "intergrax/runtime/events/planner_events.py",
        "AFS-W2-08: planner events type the run state by a narrow protocol instead of importing engine runtime state",
        "tests/unit/runtime/architecture/test_eec1_execution_engine_cross_plane_certification.py",
    ),
    (
        "intergrax/runtime/llm/model_call_runtime_evidence_adapter.py",
        "AFS-W2-08: the LLM evidence wrapper canonicalizes tools through the Tier-0 contract functions "
        "instead of importing nexus",
        _EVIDENCE_TOOLS,
    ),
)

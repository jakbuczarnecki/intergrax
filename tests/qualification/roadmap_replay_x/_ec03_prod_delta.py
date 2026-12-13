# © Artur Czarnecki. All rights reserved.

"""EC-ACCELERATION-03 prod delta dispositions (OD-EC-02-02 option A)."""

from __future__ import annotations

from typing import Final

EC03_REPLAY_QUALIFICATION_HEAD: Final[str] = "4dc76c0eaf2375e617c9e5a3c3bb0c9a50556b15"
EC03_LKW_POLICY_WIRING_PATH: Final[str] = (
    "applications/local_workspace_application/tests/host/test_local_workspace_policy_wiring.py"
)
# Owner witness settlement (T-IGX-075-D); path-exact — not a general EC03 qualification head.
EC03_LKW_REPLAY_QUALIFICATION_HEAD: Final[str] = "5d0b6c67bf960283cde669daf9ec878d3466a202"
# ECS-S2-03: the five former LKW residuals (witness RED at the EC03 replay head) were re-run green at this
# revision of `development`; path-exact, not a general EC03 qualification head. Not an independent replay.
EC03_RESIDUAL_SETTLEMENT_HEAD: Final[str] = "4cc2afcb9f384ca3ab8a3b541b22d408307167a2"
EC03_SETTLED_RESIDUAL_PATHS: Final[frozenset[str]] = frozenset(
    {
        "applications/governed_contractor_application/host/environment_profile.py",
        "applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py",
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
        "intergrax/runtime/nexus/agents/reference_harness_runtime.py",
        "intergrax/scaffold/canonical_host_templates.py",
    }
)
_EC03_EVIDENCE: Final[str] = (
    "docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/REPLAY_UNSCOPED_PATHS.jsonl"
)

# Flat batch rows: prod path(s), disposition, regression_evidence module path.
type Ec03ProdDeltaBatch = tuple[str, ...]

EC03_PROD_DELTA_BATCHES: Final[tuple[Ec03ProdDeltaBatch, ...]] = (
    (
        "applications/governed_contractor_application/host/environment_profile.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-082-A.md, T-IGX-083-A.md; witness=PASS",
        "applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py",
    ),
    (
        "applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-082-A.md, T-IGX-083-A.md, T-IGX-097-B.md; witness=PASS",
        "applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py",
    ),
    (
        EC03_LKW_POLICY_WIRING_PATH,
        "EC04-DELTA-02 OD-EC-02-02 A; EC04-R11; owners=T-IGX-075-D.md; witness=PASS",
        EC03_LKW_POLICY_WIRING_PATH,
    ),
    (
        "intergrax/applications/_shared/reliability_wiring.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/applications/test_harness_reliability_wiring.py",
    ),
    (
        "intergrax/applications/_shared/skill_bridge_wiring.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md, T-IGX-080-A.md; witness=PASS",
        "tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py",
    ),
    (
        "intergrax/applications/contracts/environment_profile/presets.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-080-A.md; witness=PASS",
        "tests/unit/applications/test_orchestration_environment_presets.py",
    ),
    (
        "intergrax/fastapi_core/app_factory.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-097-A.md; witness=PASS",
        "tests/unit/api/fastapi_core/test_app_factory_lifecycle.py",
    ),
    (
        "intergrax/integrations/providers/message_bus/celery/config.py",
        "intergrax/queueing/worker/dispatcher.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/queueing/test_arch_freeze_076_b_celery_wake_dispatcher.py",
    ),
    (
        "intergrax/integrations/providers/vector_store/milvus/rag_store.py",
        "intergrax/integrations/providers/vector_store/weaviate/rag_store.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/rag/vectorstore/test_af_a_strict_vector_store_composition.py",
    ),
    (
        "intergrax/memory/contracts/provider_durability_evidence.py",
        "intergrax/runtime/nexus/session/document_store_session_storage.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/applications/test_af_c_mem_package_c_session_durability_admission.py",
    ),
    (
        "intergrax/prompts/registry/pin_config.py",
        "intergrax/skills/execution_binding.py",
        "intergrax/skills/instruction_policy_pins.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/applications/test_arch_freeze_skill_bridge_package_d.py",
    ),
    (
        "intergrax/prompts/registry/yaml_registry.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/prompts/registry/test_yaml_registry.py",
    ),
    (
        "intergrax/queueing/providers/document_store/durable_wake_task_queue.py",
        "intergrax/queueing/providers/document_store/task_row_lease.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/queueing/test_arch_freeze_076_b_out_of_process_queue.py",
    ),
    (
        "intergrax/queueing/worker/execution.py",
        "intergrax/queueing/worker/registry.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/queueing/test_arch_freeze_076_f_worker_idempotency_topology.py",
    ),
    (
        "intergrax/runtime/enterprise_reliability/default_provider_invocation_recovery_policy.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/runtime/enterprise_reliability/test_arch_freeze_076_f_unknown_recovery_policy.py",
    ),
    (
        "intergrax/runtime/execution/lab_reference_agent_runtime.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-043-A.md; witness=PASS",
        "tests/unit/agents/test_reference_harness_strict.py",
    ),
    (
        "intergrax/runtime/nexus/agents/reference_harness_runtime.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/agents/test_reference_harness_strict.py",
    ),
    (
        "intergrax/scaffold/canonical_host_templates.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/applications/test_scaffold_product_lifecycle.py",
    ),
    (
        "intergrax/skills/resolver.py",
        "EC04-DELTA-02 OD-EC-02-02 A; owners=T-IGX-076-A.md; witness=PASS",
        "tests/unit/skills/test_skill_resolver.py",
    ),
)


def ec03_batch_witness(disposition: str) -> str:
    if "; witness=RED" in disposition:
        return "RED"
    if "; witness=MISSING" in disposition:
        return "MISSING"
    if "; witness=INVALIDATED" in disposition:
        return "INVALIDATED"
    if "; witness=PASS" in disposition:
        return "PASS"
    return "UNKNOWN"


def ec03_accounting_paths() -> frozenset[str]:
    paths: set[str] = set()
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, _, _ = batch
        paths.update(batch_paths)
    return frozenset(paths)


def ec03_accepted_scoped_paths() -> frozenset[str]:
    paths: set[str] = set()
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, disposition, _ = batch
        if ec03_batch_witness(disposition) == "PASS":
            paths.update(batch_paths)
    return frozenset(paths)


def ec03_residual_scoped_paths() -> frozenset[str]:
    paths: set[str] = set()
    for batch in EC03_PROD_DELTA_BATCHES:
        *batch_paths, disposition, _ = batch
        if ec03_batch_witness(disposition) in {"RED", "MISSING", "UNKNOWN", "INVALIDATED"}:
            paths.update(batch_paths)
    return frozenset(paths)


def ec03_accepted_prod_delta_batches() -> tuple[Ec03ProdDeltaBatch, ...]:
    return tuple(batch for batch in EC03_PROD_DELTA_BATCHES if ec03_batch_witness(batch[-2]) == "PASS")

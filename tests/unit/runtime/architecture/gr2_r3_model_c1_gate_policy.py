# © Artur Czarnecki. All rights reserved.

"""GR-2-R3 MODEL C1 architecture gate policy (closed-world allowlist)."""

from __future__ import annotations

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]

PRODUCTION_SCAN_ROOTS: tuple[Path, ...] = (
    REPO_ROOT / "intergrax",
    REPO_ROOT / "agents",
    REPO_ROOT / "applications",
    REPO_ROOT / "platform_proofs",
)

# Certified internal engine bridges (construction, imports, root execute surfaces).
INTERNAL_ROOT_ENGINE_ALLOWLIST: frozenset[str] = frozenset(
    {
        "intergrax/runtime/execution/__init__.py",  # package re-export surface only
        "intergrax/runtime/execution/canonical_intake_adapter.py",
        "intergrax/runtime/execution/facade.py",
        "intergrax/runtime/execution/runtime.py",
        "intergrax/runtime/execution/host_task.py",
        "intergrax/runtime/execution/host_root_execution_intake.py",
        "intergrax/runtime/execution/host_root_launch_evidence.py",
        "intergrax/runtime/execution/compensation_side_effect.py",
        "intergrax/runtime/governance/default_root_execution_launcher.py",
        "intergrax/runtime/execution/orchestration.py",  # execute_root_task: INTERNAL CERTIFIED HARNESS ENTRY
    }
)

# Modules that may import ExecutionRuntime: the root-engine bridges plus the AW-7C composition bridge. This list is
# used ONLY by the ExecutionRuntime import gate, so the execute-call, root-construction and facade gates keep
# scanning the AW-7C module with INTERNAL_ROOT_ENGINE_ALLOWLIST alone.
EXECUTION_RUNTIME_IMPORT_ALLOWLIST: frozenset[str] = INTERNAL_ROOT_ENGINE_ALLOWLIST | frozenset(
    {
        # 8235f8474 / 6ee08480b (AW-7C closure): builder only wraps ExecutionRuntime in the allowlisted
        # CanonicalExecutionRuntimeAdapter and returns the intake port; it never executes or mints identity
        # (pinned by test_aw_7c_closure_architecture_gates.py); no production module imports the builder.
        "intergrax/integrations/qualification/scoped_adaptive_integration_execution_intake.py",
        # 00bacc5cc / 77ee01a8e (AW/UCA qualified resume, 2026-09-21/23), same shape: builders wrap
        # ExecutionRuntime in the allowlisted CanonicalExecutionRuntimeAdapter and return the intake;
        # no execute call, no root construction.
        "intergrax/runtime/execution/qualified_capability_execution_composition.py",
    }
)

# Upstream evidence / host composition — not production root-start authority minting.
AUTHORITY_RESOLUTION_ALLOWLIST: frozenset[str] = frozenset(
    {
        "intergrax/runtime/execution/host_root_launch_evidence.py",
        "intergrax/runtime/execution/host_task.py",
        "intergrax/runtime/execution/orchestration.py",  # certified harness resume path
    }
)

# Only these modules may import execute_root_task (harness scheduler bridge).
LEGACY_EXECUTE_ROOT_TASK_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "intergrax/runtime/task/unified_task_runner.py",
        # e4079dfb1 (EBH zero-leakage nexus isolation), certified in EBH_4 (P4 task/eval row): thin
        # HostTaskExecutionPort over execute_root_task; it only forwards the caller-admitted governance identity
        # and never mints authority (authority-resolution and root-execute gates still scan it).
        "intergrax/runtime/execution/harness_task_execution_port.py",
    }
)

# Harness / scheduler / eval orchestration — not Tier-3 production host root entry.
LEGACY_UNIFIED_TASK_RUNNER_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "intergrax/runtime/task/unified_task_runner.py",
        "intergrax/runtime/task/__init__.py",
        "intergrax/applications/_shared/task_control.py",
        "intergrax/applications/_shared/async_task_dispatch.py",
        "intergrax/applications/_shared/async_task_index_protocol.py",
        "intergrax/applications/_shared/sqlite_async_task_index.py",
        "intergrax/eval/nexus_eval_runner.py",
        "intergrax/experiments/workflow.py",
        # 3b6cfd043 (AHS-XP-01, certified in AHS_XP_01_ROOT_EXECUTION_RECORD.md): the Execution owner's
        # production composition. The record requires the one canonical runner ("no second engine"), built
        # per run over HarnessRootTaskExecutionPort; the module is Tier-1 owner code, not a Tier-3 host entry,
        # and the port consumes the runner only through the RootTaskRunner protocol.
        "intergrax/runtime/execution/root_execution_production_composition.py",
    }
)

TEST_TREE_PREFIXES: tuple[str, ...] = (
    "tests/",
    "testing_support/",
)

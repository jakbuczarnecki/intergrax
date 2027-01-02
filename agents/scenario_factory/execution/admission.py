# © Artur Czarnecki. All rights reserved.

"""Fail-closed checks made before anything of an approved package runs."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from agents.scenario_factory.blueprint import SandboxL2Profile
from agents.scenario_factory.canonical import CanonicalizationError
from agents.scenario_factory.contracts import (
    EngineeringJobOutput,
    PrincipalRef,
    ScenarioApprovalRef,
    ScenarioBlueprint,
    ScenarioTestPlan,
    is_read_only_type,
)
from agents.scenario_factory.discovery.errors import ScopeMismatchError, require_records
from agents.scenario_factory.engineering import (
    SCAFFOLD_LABEL,
    SCAFFOLD_MARKER_NAME,
    WorkspaceRefused,
    generated_tree_digest,
)
from agents.scenario_factory.engineering.scaffold import SCAFFOLD_PACKAGE_VERSION
from agents.scenario_factory.persistence import SfxScope

from .errors import (
    DigestRefused,
    PackageRefused,
    RunApprovalRefused,
    SafetyGateRefused,
    SandboxProfileRefused,
    TenantScopeRefused,
)
from .ports import BlueprintApprovalCheck, ReadOnlySandboxRuntime, SafetyGateSource, SandboxRuntime
from .read_only import ReadOnlyScenarioPolicy

_LAB_MODE = "lab"  # ``ScenarioRuntimeMode.LAB``
_INTERPRETER_CACHE = "__pycache__"
_COMPILED_SUFFIXES = (".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib")


@dataclass(frozen=True, slots=True)
class PackageProof:
    """A proof of the package registered in the platform proof manifest of ``repo_root``."""

    repo_root: Path
    proof_id: str


@dataclass(frozen=True, slots=True)
class ApprovedPackageRun:
    """One run order. ``package_root`` holds exactly the generated tree of ``package``.

    ``result_label`` is what the caller claims to run; it must agree with the tree.
    ``contributors`` are the further blueprint authors the approval check excludes.
    """

    run_id: str
    blueprint: ScenarioBlueprint
    test_plan: ScenarioTestPlan
    approval: ScenarioApprovalRef
    contributors: tuple[PrincipalRef, ...]
    sandbox_profile: SandboxL2Profile
    package: EngineeringJobOutput
    package_root: Path
    result_label: Literal["SCAFFOLD_NOT_A_POC"] | None
    proof: PackageProof | None = None


def application_root(order: ApprovedPackageRun) -> Path:
    return order.package_root / order.blueprint.workspace_path


def require_no_compiled_code(root: Path) -> None:
    """The tree digest ignores interpreter caches, so none may exist: they are unverified code."""
    for _, directories, files in os.walk(root):
        if _INTERPRETER_CACHE in (name.lower() for name in directories) or any(
            name.lower().endswith(_COMPILED_SUFFIXES) for name in files
        ):
            raise PackageRefused("sfx.execution.compiled_code", "the tree holds an interpreter cache or compiled file")


def require_unchanged_tree(order: ApprovedPackageRun) -> None:
    """The tree and the application package in it are the ones engineering delivered."""
    try:
        tree = generated_tree_digest(order.package_root)
        application = generated_tree_digest(application_root(order))
    except WorkspaceRefused as exc:
        raise PackageRefused("sfx.execution.package_tree", str(exc)) from exc
    require_no_compiled_code(order.package_root)
    if tree != order.package.generated_tree_digest:
        raise DigestRefused("sfx.execution.tree_digest", "the package tree differs from the delivered digest")
    if application != order.package.package.package_checksum:
        raise DigestRefused("sfx.execution.package_checksum", "the application package differs from its checksum")


def _require_records(scope: SfxScope, order: ApprovedPackageRun) -> None:
    blueprint, plan = order.blueprint, order.test_plan
    try:
        require_records(scope, blueprint, plan)
    except ScopeMismatchError as exc:
        raise TenantScopeRefused("sfx.execution.scope", str(exc)) from exc
    except CanonicalizationError as exc:
        raise DigestRefused("sfx.execution.record_digest", str(exc)) from exc
    if plan.blueprint_ref != blueprint.artifact_ref():
        raise DigestRefused("sfx.execution.plan_stale", "the plan was made for another blueprint version")
    if plan.scenario_type != blueprint.scenario_type:
        raise DigestRefused("sfx.execution.plan_scenario_type", "the plan states another scenario type")
    if blueprint.test_plan_ref is not None and blueprint.test_plan_ref != plan.artifact_ref():
        raise DigestRefused("sfx.execution.plan_not_bound", "the blueprint names another test plan")


def _require_approval(approvals: BlueprintApprovalCheck, order: ApprovedPackageRun) -> None:
    try:
        approvals.require_valid(
            order.approval,
            order.blueprint,
            approval_kind="BLUEPRINT_APPROVAL",
            contributors=order.contributors,
        )
    except ValueError as exc:
        raise RunApprovalRefused("sfx.execution.approval", str(exc)) from exc


def _require_l2(order: ApprovedPackageRun, runtime: SandboxRuntime) -> None:
    profile = order.sandbox_profile
    levels = (order.blueprint.authority_level, order.test_plan.authority_level, profile.authority_level)
    if levels != ("L2", "L2", "L2"):
        raise SandboxProfileRefused("sfx.execution.authority", f"only L2 runs, got {levels}")
    if profile.blueprint_ref != order.blueprint.artifact_ref():
        raise SandboxProfileRefused("sfx.execution.profile_stale", "the profile belongs to another blueprint")
    # Every class runs in the LAB runtime posture; no run path exists for customer data yet.
    if runtime.runtime_mode != _LAB_MODE:
        raise SandboxProfileRefused("sfx.execution.environment", "only a LAB runtime may run; production is refused")
    if profile.data_origin != "SYNTHETIC":
        raise SandboxProfileRefused(
            "sfx.execution.customer_data",
            "no run path for customer data yet: it needs a sandbox that attests the denial of egress",
        )
    if profile.network_egress.mode != "DENY_ALL" or profile.network_egress.allowlist:
        raise SandboxProfileRefused("sfx.execution.egress", "the sandbox denies all egress")


def _require_budget(profile: SandboxL2Profile, runtime: SandboxRuntime) -> None:
    """The budget the runtime itself enforces is set and no looser than the profile.

    Wall time has no cost-profile field; the runner bounds it. Cost caps have no platform field.
    """
    enforced = runtime.enforced_budget
    if runtime.aborts_on_budget is not True or enforced is None:
        raise SandboxProfileRefused("sfx.execution.budget", "the runtime does not abort on an exceeded budget")
    limits = profile.budgets
    for name, actual, limit in (
        ("max_llm_calls", enforced.max_llm_calls, limits.max_llm_calls),
        ("max_tool_calls", enforced.max_tool_calls, limits.max_tool_calls),
        ("max_total_tokens", enforced.max_total_tokens, limits.max_total_tokens),
    ):
        if actual is None or actual > limit:
            raise SandboxProfileRefused("sfx.execution.budget", f"runtime {name} is unset or above the profile")


def _require_label(order: ApprovedPackageRun) -> None:
    scaffold = (
        order.package.package.package_version == SCAFFOLD_PACKAGE_VERSION
        or (application_root(order) / SCAFFOLD_MARKER_NAME).is_file()
    )
    if order.result_label != (SCAFFOLD_LABEL if scaffold else None):
        raise PackageRefused("sfx.execution.label", "a scaffold runs only as a scaffold, and only a scaffold does")


def _require_safety(gates: SafetyGateSource, order: ApprovedPackageRun) -> None:
    blueprint, digest = order.blueprint, order.package.generated_tree_digest
    verdict = gates.verdict(
        tenant_id=blueprint.tenant_id,
        workspace_id=blueprint.workspace_id,
        scenario_id=blueprint.scenario_id,
        package_tree_digest=digest,
    )
    if verdict is None:
        raise SafetyGateRefused("sfx.execution.gates_missing", "no safety verdict for this package tree")
    if verdict.tenant_id != blueprint.tenant_id or verdict.package_tree_digest != digest:
        raise SafetyGateRefused("sfx.execution.gates_foreign", "the safety verdict is of another tenant or tree")
    if verdict.passed is not True:
        raise SafetyGateRefused("sfx.execution.gates_failed", "the safety gates did not pass")


def _require_read_only(order: ApprovedPackageRun, runtime: SandboxRuntime) -> None:
    scenario_type = order.blueprint.scenario_type
    if not is_read_only_type(scenario_type):
        return
    if not isinstance(runtime, ReadOnlySandboxRuntime) or not isinstance(
        runtime.write_authorization, ReadOnlyScenarioPolicy
    ):
        raise SandboxProfileRefused(
            "sfx.execution.read_only",
            f"a {scenario_type} scenario runs only on a runtime composed with the read-only policy",
        )


def admit(
    scope: SfxScope,
    order: ApprovedPackageRun,
    runtime: SandboxRuntime,
    *,
    approvals: BlueprintApprovalCheck,
    safety_gates: SafetyGateSource,
) -> None:
    """Every check of one run order; raises ``ExecutionRefused`` and runs nothing."""
    if runtime.tenant_id != scope.tenant_id:
        raise TenantScopeRefused("sfx.execution.runtime_tenant", "the runtime belongs to another tenant")
    _require_records(scope, order)
    _require_approval(approvals, order)
    _require_l2(order, runtime)
    _require_read_only(order, runtime)
    _require_budget(order.sandbox_profile, runtime)
    require_unchanged_tree(order)
    _require_label(order)
    _require_safety(safety_gates, order)

# © Artur Czarnecki. All rights reserved.

"""Deterministic composer of ``ScenarioBlueprint`` (CON-05)."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime

from ..contracts import (
    AllowedTool,
    BlueprintAgent,
    BusinessScenarioSpecification,
    CapabilityBinding,
    CapabilityResolutionReport,
    PrincipalRef,
    ScenarioBlueprint,
    is_read_only_type,
)
from ..contracts.base import ArtifactVersionRef
from ..resolution import specification_requirement_ids
from .errors import BlueprintError
from .scope import require_same_scope

_AUTHORITY_LEVELS = ("L0", "L1", "L2")


def compose_blueprint(
    specification: BusinessScenarioSpecification,
    report: CapabilityResolutionReport,
    *,
    agents: tuple[BlueprintAgent, ...],
    tools: tuple[AllowedTool, ...],
    configuration_refs: Mapping[str, str],
    artifact_id: str,
    created_at: datetime,
    created_by: PrincipalRef,
    previous: ScenarioBlueprint | None = None,
    link_declaration_ref: ArtifactVersionRef | None = None,
) -> ScenarioBlueprint:
    """Compose the next blueprint version; input order never changes the digest.

    Unresolved requirements get no binding; they stay visible in the referenced report.
    Test and integration plans reference the blueprint digest, so their refs stay empty here.
    """
    require_same_scope(specification, report)
    if report.specification_ref != specification.artifact_ref():
        raise BlueprintError(
            "the report resolves another specification version",
            code="sfx.blueprint.stale_report",
        )
    rows = {row.requirement_id: row for row in report.resolutions}
    if tuple(sorted(rows)) != specification_requirement_ids(specification):
        raise BlueprintError(
            "the report does not cover exactly the specification requirements",
            code="sfx.blueprint.incomplete_report",
        )
    if is_read_only_type(specification.scenario_type) and any(tool.side_effect == "WRITE" for tool in tools):
        raise BlueprintError(
            f"a {specification.scenario_type} scenario allows no WRITE tool; remove it from the allowlist",
            code=f"sfx.blueprint.{specification.scenario_type}_write_tool",
        )
    if specification.authority_level_requested not in _AUTHORITY_LEVELS:
        raise BlueprintError("authority above L2 is refused", code="sfx.blueprint.authority")

    version = 1
    if previous is not None:
        require_same_scope(specification, previous)
        if previous.artifact_id != artifact_id:
            raise BlueprintError("a new version keeps the artifact id", code="sfx.blueprint.artifact_mismatch")
        version = previous.version + 1

    bindings = tuple(
        CapabilityBinding(
            binding_id=f"bind:{row.requirement_id}",
            requirement_id=row.requirement_id,
            capability_id=row.capability_id,
            resolution=row.resolution,
            configuration_ref=configuration_refs.get(row.requirement_id),
        )
        for row in report.resolutions
        if row.capability_id is not None and row.resolution != "UNRESOLVED"
    )
    if not bindings:
        raise BlueprintError(
            "no requirement resolved to a capability; a blueprint needs at least one binding",
            code="sfx.blueprint.no_binding",
        )
    bound_requirements = {binding.requirement_id for binding in bindings}
    if not set(configuration_refs) <= bound_requirements:
        raise BlueprintError(
            "configuration for a requirement without a binding",
            code="sfx.blueprint.unbound_configuration",
        )
    bound = {binding.capability_id for binding in bindings}
    outside = sorted(tool.tool_id for tool in tools if tool.tool_id not in bound)
    if outside:
        raise BlueprintError(
            f"{len(outside)} tools are outside the resolved capabilities",
            code="sfx.blueprint.tool_not_resolved",
        )

    return ScenarioBlueprint.sealed(
        tenant_id=specification.tenant_id,
        workspace_id=specification.workspace_id,
        work_item_id=specification.work_item_id,
        scenario_id=specification.scenario_id,
        artifact_id=artifact_id,
        version=version,
        created_at=created_at,
        created_by=created_by,
        specification_ref=specification.artifact_ref(),
        resolution_report_ref=report.artifact_ref(),
        scenario_slug=specification.scenario_slug,
        workspace_path=f"applications/{specification.scenario_slug}_scenario/",
        capability_bindings=bindings,
        agents=tuple(agents),
        tool_allowlist=tuple(tools),
        integration_plan_ref=None,
        test_plan_ref=None,
        authority_level=specification.authority_level_requested,
        environment_profile="LAB",
        scenario_type=specification.scenario_type,
        link_declaration_ref=link_declaration_ref,
    )

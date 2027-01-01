# © Artur Czarnecki. All rights reserved.

"""Deterministic semantic diff of two blueprint versions, goal and resolution included."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal

from ..canonical import canonical_digest, canonical_json_bytes
from ..contracts import (
    ArrayOf,
    BusinessScenarioSpecification,
    CapabilityResolutionReport,
    Digest,
    NonNegativeInt,
    ScenarioBlueprint,
    SfxContractModel,
)
from ..contracts.base import sorted_set
from .errors import BlueprintError
from .scope import require_same_scope

DiffSection = Literal["agent", "binding", "blueprint", "goal", "resolution", "tool"]


class DiffChange(SfxContractModel):
    section: DiffSection
    key: str
    change: Literal["ADDED", "CHANGED", "REMOVED"]
    before: str | None
    after: str | None


class BlueprintDiff(SfxContractModel):
    """Versions, timestamps and rationale texts are not semantic and are ignored."""

    from_blueprint_digest: Digest
    to_blueprint_digest: Digest
    changes: Annotated[ArrayOf[DiffChange], sorted_set("section", "key")]
    reuse_coverage_before_bp: NonNegativeInt
    reuse_coverage_after_bp: NonNegativeInt

    @property
    def digest(self) -> str:
        return canonical_digest(self)

    @property
    def goal_changed(self) -> bool:
        return any(change.section == "goal" for change in self.changes)


@dataclass(frozen=True, slots=True)
class BlueprintState:
    """One blueprint version with the records it was composed from."""

    specification: BusinessScenarioSpecification
    report: CapabilityResolutionReport
    blueprint: ScenarioBlueprint


def _text(value: Any) -> str:
    return canonical_json_bytes(value).decode("utf-8")


def _view(state: BlueprintState) -> dict[tuple[DiffSection, str], str]:
    spec, report, blueprint = state.specification, state.report, state.blueprint
    require_same_scope(blueprint, spec, report)
    if blueprint.specification_ref != spec.artifact_ref() or blueprint.resolution_report_ref != report.artifact_ref():
        raise BlueprintError(
            "the blueprint was composed from other record versions",
            code="sfx.diff.inconsistent_state",
        )
    view: dict[tuple[DiffSection, str], str] = {
        ("goal", "title"): _text(spec.title),
        ("goal", "objective"): _text(spec.objective),
        ("goal", "authority_level_requested"): _text(spec.authority_level_requested),
        ("goal", "non_functional"): _text(spec.non_functional),
        ("goal", "scenario_type"): _text(spec.scenario_type),
        ("blueprint", "scenario_slug"): _text(blueprint.scenario_slug),
        ("blueprint", "workspace_path"): _text(blueprint.workspace_path),
        ("blueprint", "authority_level"): _text(blueprint.authority_level),
    }
    for actor in spec.actors:
        view[("goal", f"actor:{actor.actor_id}")] = _text(actor)
    for given in spec.inputs:
        view[("goal", f"input:{given.input_id}")] = _text(given)
    for output in spec.outputs:
        view[("goal", f"output:{output.output_id}")] = _text(output)
    for integration in spec.integrations_required:
        view[("goal", f"integration:{integration.integration_id}")] = _text(integration)
    for item in spec.acceptance_criteria:
        view[("goal", f"criterion:{item.criterion_id}")] = _text(item)
    for rule in spec.business_rules:
        view[("goal", f"rule:{rule.rule_id}")] = _text(rule)
    for point in spec.decision_points:
        view[("goal", f"decision:{point.decision_id}")] = _text(point)
    for row in report.resolutions:
        view[("resolution", row.requirement_id)] = _text(
            {"resolution": row.resolution, "capability_id": row.capability_id}
        )
    for binding in blueprint.capability_bindings:
        view[("binding", binding.binding_id)] = _text(binding)
    for agent in blueprint.agents:
        view[("agent", agent.agent_id)] = _text(agent)
    for tool in blueprint.tool_allowlist:
        view[("tool", tool.tool_id)] = _text(tool)
    return view


def _reuse_coverage_bp(report: CapabilityResolutionReport) -> int:
    rows = report.resolutions
    if not rows:
        return 0
    reused = sum(row.resolution in ("REUSE_AS_IS", "REUSE_WITH_CONFIGURATION") for row in rows)
    return reused * 10000 // len(rows)


_View = Mapping[tuple[DiffSection, str], str]


def _changes(before: _View, after: _View) -> list[DiffChange]:
    changes: list[DiffChange] = []
    for section, key in sorted(before.keys() | after.keys()):
        old, new = before.get((section, key)), after.get((section, key))
        if old == new:
            continue
        kind = "ADDED" if old is None else "REMOVED" if new is None else "CHANGED"
        changes.append(DiffChange(section=section, key=key, change=kind, before=old, after=new))
    return changes


def semantic_diff(previous: BlueprintState, current: BlueprintState) -> BlueprintDiff:
    """Diff two versions of one scenario of one tenant; anything else is refused."""
    require_same_scope(previous.blueprint, current.blueprint)
    return BlueprintDiff(
        from_blueprint_digest=previous.blueprint.canonical_digest,
        to_blueprint_digest=current.blueprint.canonical_digest,
        changes=tuple(_changes(_view(previous), _view(current))),
        reuse_coverage_before_bp=_reuse_coverage_bp(previous.report),
        reuse_coverage_after_bp=_reuse_coverage_bp(current.report),
    )

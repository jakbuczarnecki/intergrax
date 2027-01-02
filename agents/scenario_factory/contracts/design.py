# © Artur Czarnecki. All rights reserved.

"""SFX-CON-04..07: capability resolution, blueprint, integration and test plans."""

from __future__ import annotations

import re
from typing import Annotated, ClassVar, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    WithJsonSchema,
    model_serializer,
    model_validator,
)

from ..canonical import MAX_SAFE_INTEGER
from .base import (
    ArrayOf,
    ArtifactVersionRef,
    AuthorityLevel,
    Digest,
    Identifier,
    NonEmptyArrayOf,
    NonNegativeInt,
    ScenarioType,
    SecretRef,
    SfxArtifactRecord,
    SfxContractModel,
    SignedInt,
    Slug,
    bounded,
    is_read_only_type,
    matching,
    sorted_set,
)

Resolution = Literal["REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND", "NEW_REQUIRED", "UNRESOLVED"]
WorkspacePath = Annotated[str, matching(r"^applications/[a-z][a-z0-9_]*_scenario(_application)?/$")]


class InventoryRef(SfxContractModel):
    inventory_version: Annotated[
        Annotated[str, matching(r"^[A-Za-z0-9][A-Za-z0-9._:+/-]*$")],
        Field(min_length=1, max_length=256),
    ]
    inventory_digest: Digest


class CapabilityResolution(SfxContractModel):
    requirement_id: Identifier
    capability_id: Identifier | None
    resolution: Resolution
    rationale: Annotated[str, bounded(2000)]
    evidence_ref: Identifier | None


class CapabilityResolutionReport(SfxArtifactRecord):
    """SFX-CON-04. Closed-world resolution of every specification requirement."""

    SCHEMA_ID: ClassVar[str] = "sfx.capability_resolution_report.v1"

    schema_version: Literal["sfx.capability_resolution_report.v1"]
    specification_ref: ArtifactVersionRef
    inventory_ref: InventoryRef
    resolutions: Annotated[ArrayOf[CapabilityResolution], sorted_set("requirement_id")]
    unresolved_count: NonNegativeInt

    @model_validator(mode="after")
    def _count_matches(self) -> CapabilityResolutionReport:
        actual = sum(row.resolution == "UNRESOLVED" for row in self.resolutions)
        if actual != self.unresolved_count:
            raise ValueError("unresolved_count must equal the number of UNRESOLVED rows")
        return self


class CapabilityBinding(SfxContractModel):
    binding_id: Identifier
    requirement_id: Identifier
    capability_id: Identifier
    resolution: Literal["REUSE_AS_IS", "REUSE_WITH_CONFIGURATION", "EXTEND", "NEW_REQUIRED"]
    configuration_ref: Identifier | None


class BlueprintAgent(SfxContractModel):
    agent_id: Identifier
    role: Annotated[str, bounded(500)]
    lifecycle_state: Literal["experimental", "development", "candidate", "staging"]


class AllowedTool(SfxContractModel):
    tool_id: Identifier
    side_effect: Literal["NONE", "READ", "WRITE"]


class ScenarioBlueprint(SfxArtifactRecord):
    """SFX-CON-05. Composition of platform capabilities; its digest is ``D_bp``."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_blueprint.v1"

    schema_version: Literal["sfx.scenario_blueprint.v1"]
    specification_ref: ArtifactVersionRef
    resolution_report_ref: ArtifactVersionRef
    scenario_slug: Slug
    workspace_path: WorkspacePath
    capability_bindings: Annotated[NonEmptyArrayOf[CapabilityBinding], sorted_set("binding_id")]
    agents: Annotated[ArrayOf[BlueprintAgent], sorted_set("agent_id")]
    tool_allowlist: Annotated[ArrayOf[AllowedTool], sorted_set("tool_id")]
    integration_plan_ref: ArtifactVersionRef | None
    test_plan_ref: ArtifactVersionRef | None
    authority_level: AuthorityLevel
    environment_profile: Literal["LAB"]
    scenario_type: ScenarioType | None = None
    #: The confirmed links to the customer's other scenarios (CON-P-22); absent when there were none.
    link_declaration_ref: ArtifactVersionRef | None = None

    @model_validator(mode="after")
    def _diagnostic_has_no_write_tool(self) -> ScenarioBlueprint:
        if is_read_only_type(self.scenario_type) and any(tool.side_effect == "WRITE" for tool in self.tool_allowlist):
            raise ValueError(
                f"sfx.blueprint.{self.scenario_type}_write_tool: a {self.scenario_type} scenario allows no WRITE tool"
            )
        return self

    @model_serializer(mode="wrap")
    def _omit_no_scenario_type(self, handler: SerializerFunctionWrapHandler):
        # A record of the process type keeps the canonical bytes it had before the type existed.
        data = handler(self)
        if self.scenario_type is None:
            data.pop("scenario_type", None)
        if self.link_declaration_ref is None:
            data.pop("link_declaration_ref", None)
        return data


_SETTING_KEY_PATTERN = r"^[a-z][a-z0-9_]*$"
#: A limit or a count of model tokens is no credential, nor is the address tokens are asked from.
_SECRET_KEY_PATTERN = (
    r"^(?!((max|min|total)_)?((input|output|prompt|completion|context|new)_)?tokens$)(?!tokens?_(limit|count|budget)$)"
    r"(?!([a-z0-9]+_)*token_(url|uri|endpoint)$)"
    r".*(password|passwd|passphrase|passcode|pwd|secret(?!ar)|token(?!iz)|bearer|credential"
    r"|(^|_)(auth|pass)([0-9]*|_(prod|production|dev|test|uat|qa|stage|staging|live|old|new|backup|primary|secondary))$"
    r"|conn(ection)?_?str(ing)?([^a-z]|$)"
    r"|(api|access|signing|private|encryption|master|account|shared|subscription|session|ssh)_?key(?!word|board))"
)
SettingValue = str | SignedInt | bool
_SETTINGS_SCHEMA = {
    "type": "object",
    "propertyNames": {
        "pattern": _SETTING_KEY_PATTERN,
        "not": {"pattern": _SECRET_KEY_PATTERN},
    },
    "additionalProperties": {
        "type": ["string", "integer", "boolean"],
        "minimum": -MAX_SAFE_INTEGER,
        "maximum": MAX_SAFE_INTEGER,
    },
}


class SecretBinding(SfxContractModel):
    name: Annotated[str, matching(_SETTING_KEY_PATTERN)]
    secret_ref: SecretRef


class NetworkEgress(SfxContractModel):
    mode: Literal["DENY_ALL", "ALLOWLIST"]
    allowlist: Annotated[ArrayOf[Annotated[str, bounded(253)]], sorted_set()]

    @model_validator(mode="after")
    def _deny_all_is_empty(self) -> NetworkEgress:
        if self.mode == "DENY_ALL" and self.allowlist:
            raise ValueError("DENY_ALL requires an empty allowlist")
        return self


class IntegrationSetup(SfxContractModel):
    integration_id: Identifier
    kind: Literal["FIXTURE_ADAPTER", "STUB_HTTP", "LOCAL_VECTOR_STORE", "VENDOR_SANDBOX", "LIVE_VENDOR"]
    adapter_ref: Identifier
    settings: Annotated[
        dict[Annotated[str, matching(_SETTING_KEY_PATTERN)], SettingValue],
        WithJsonSchema(_SETTINGS_SCHEMA),
    ]
    secret_refs: Annotated[ArrayOf[SecretBinding], sorted_set("name")]
    network_egress: NetworkEgress
    prod_q_required: bool

    @model_validator(mode="after")
    def _rules(self) -> IntegrationSetup:
        if any(re.search(_SECRET_KEY_PATTERN, key) for key in self.settings):
            raise ValueError("secrets belong in secret_refs, not in settings")
        if self.kind == "LIVE_VENDOR" and not self.prod_q_required:
            raise ValueError("LIVE_VENDOR requires prod_q_required")
        return self


class IntegrationSetupPlan(SfxArtifactRecord):
    """SFX-CON-06. Integration configuration; secrets appear only as references."""

    SCHEMA_ID: ClassVar[str] = "sfx.integration_setup_plan.v1"

    schema_version: Literal["sfx.integration_setup_plan.v1"]
    blueprint_ref: ArtifactVersionRef
    integrations: Annotated[ArrayOf[IntegrationSetup], sorted_set("integration_id")]


ExpectedHandling = Literal["DECIDED_WITHOUT_PERSON", "SENT_TO_PERSON", "REFUSED"]


class TestCase(SfxContractModel):
    __test__: ClassVar[bool] = False

    test_id: Identifier
    kind: Literal["POSITIVE", "NEGATIVE", "SECURITY", "PERFORMANCE", "EVAL"]
    description: Annotated[str, bounded(2000)]
    fixture_ref: Identifier | None
    expected_outcome: Annotated[str, bounded(2000)]
    acceptance_criterion_ids: Annotated[ArrayOf[Identifier], sorted_set()]
    #: Ids of the business rules and decision points the author states this case checks.
    requirement_ids: Annotated[ArrayOf[Identifier], sorted_set()] = ()
    #: What the author states should happen; ``None`` when nobody stated it.
    expected_handling: ExpectedHandling | None = None

    # No return annotation: it would replace the published JSON schema of the model.
    @model_serializer(mode="wrap")
    def _omit_no_requirements(self, handler: SerializerFunctionWrapHandler):
        # A case without the stated members keeps the canonical digest it had before them.
        data = handler(self)
        if not self.requirement_ids:
            data.pop("requirement_ids", None)
        if self.expected_handling is None:
            data.pop("expected_handling", None)
        return data


class EvalSuite(SfxContractModel):
    suite_id: Identifier
    metric: Identifier
    target_ref: Annotated[str, matching(r"^OD-SFX-07(:[A-Za-z0-9._-]+)?$")]


class ScenarioTestPlan(SfxArtifactRecord):
    """SFX-CON-07. Sandbox test plan with negative and security cases."""

    SCHEMA_ID: ClassVar[str] = "sfx.scenario_test_plan.v1"

    schema_version: Literal["sfx.scenario_test_plan.v1"]
    blueprint_ref: ArtifactVersionRef
    test_cases: Annotated[NonEmptyArrayOf[TestCase], sorted_set("test_id")]
    eval_suites: Annotated[ArrayOf[EvalSuite], sorted_set("suite_id")]
    authority_level: Literal["L1", "L2"]
    scenario_type: ScenarioType | None = None

    @model_serializer(mode="wrap")
    def _omit_no_scenario_type(self, handler: SerializerFunctionWrapHandler):
        # A record of the process type keeps the canonical bytes it had before the type existed.
        data = handler(self)
        if self.scenario_type is None:
            data.pop("scenario_type", None)
        return data

# © Artur Czarnecki. All rights reserved.

"""Reusable canonical agent lifecycle proof composition (Stage 15)."""

from __future__ import annotations

import asyncio
import json
import textwrap
from dataclasses import dataclass
from pathlib import Path

from intergrax.agent_distribution.admin_models import (
    ActivateRuntimeRevisionRequest,
    BindAgentRequest,
    BuildApplicationRevisionRequest,
    BuildRevisionResult,
    EffectiveRosterView,
    InstallAgentRequest,
    SetAgentEnablementRequest,
)
from intergrax.agent_distribution.admin_service import AgentPlatformAdminService
from intergrax.agent_distribution.agent_contract_authority import (
    PackageAgentContractAuthorityRecord,
)
from intergrax.agent_distribution.agent_manager_query_service import (
    AgentManagerQueryService,
)
from intergrax.agent_distribution.agent_project_metadata import (
    AgentPackageContractDeclaration,
    AgentProjectMetadata,
)
from intergrax.agent_distribution.binding import AgentBindingFactoryReference
from intergrax.agent_distribution.catalog import (
    AgentCatalogEntry,
    CatalogPackageResolution,
    CatalogProviderKind,
    CatalogSourceIdentity,
    CatalogSourceProvider,
)
from intergrax.agent_distribution.control_plane_governance import (
    StaticApplicationEnvironmentTenantResolver,
)
from intergrax.agent_distribution.dependency import RepositoryDependencyDeclaration
from intergrax.agent_distribution.dynamic_acquisition import (
    DynamicAgentAcquisitionResolutionError,
)
from intergrax.agent_distribution.effective_roster import EffectiveRosterBuilder
from intergrax.agent_distribution.identity import AgentPackageCandidate, AgentPackageIdentity
from intergrax.agent_distribution.in_memory_stores import (
    InMemoryAgentInstallationStore,
    InMemoryApplicationAgentBindingStore,
)
from intergrax.agent_distribution.materialization import (
    MaterializationInput,
    MaterializationOutput,
)
from intergrax.agent_distribution.materialization_service import (
    RuntimeMaterializationService,
)
from intergrax.agent_distribution.runtime_context_staging import (
    RUNTIME_LOCK_MANIFEST_FILENAME,
    directory_content_digest,
)
from intergrax.agent_distribution.runtime_revision import MaterializationTopology
from intergrax.agent_distribution.task_capability_resolution import (
    build_deterministic_task_capability_resolver,
    build_task_capability_rule,
)
from intergrax.agent_distribution.trust import (
    AgentInstallationTrustRecord,
    AgentQualificationEvidenceKind,
    AgentTrustEvidenceRef,
)
from intergrax.applications._shared.harness_host_runtime import (
    build_harness_host_runtime,
    close_harness_host_runtime,
)
from intergrax.applications._shared.harness_registry_authority import (
    RegistryAssemblyMode,
    resolve_harness_host_registry,
)
from intergrax.applications._shared.package_wiring import (
    PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT,
)
from intergrax.applications._shared.production_agent_capability_runtime import (
    AgentCapabilityApplicationComposition,
    ProductionAgentPlatformAdminConfig,
    build_production_agent_capability_runtime,
    lab_package_trust_composition,
)
from intergrax.applications._shared.production_delegated_subtask_plans import (
    ProductionDelegatedSubtaskPlanConfig,
)
from intergrax.applications._shared.production_host_composition import (
    bootstrap_production_registry_projection,
)
from intergrax.applications._shared.production_process_composition import (
    ProductionProcessComposition,
    create_reference_production_process_composition,
)
from intergrax.applications._shared.production_registry_projection_input_bundle import (
    build_production_registry_projection_for_revision,
    build_production_registry_projection_input_bundle_for_revision,
)
from intergrax.applications._shared.reference_production_governance_wiring import (
    ReferenceProductionControlPlaneGovernance,
    build_reference_production_control_plane_governance,
)
from intergrax.applications._shared.reference_production_lifecycle import (
    ReferenceProductionLifecycleLauncher,
    wire_reference_production_lifecycle_services,
)
from intergrax.applications._shared.registry_projection import (
    MaterializedRegistryProjection,
)
from intergrax.applications._shared.registry_projection_input_bundle import (
    reference_admission_mutation_id,
)
from intergrax.applications.contracts.build_context import ApplicationBuildContext
from intergrax.applications.contracts.environment_profile import (
    ApplicationEnvironmentProfile,
)
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.collaborative_work.persistence import (
    open_sqlite_collaborative_work_repositories,
)
from intergrax.core.qualification import QualificationStatus
from intergrax.integrations.registry.presets import OTEL
from intergrax.runtime.execution.continuation.persistence import (
    ExecutionContinuationDurableBacking,
    execution_continuation_state_store_from_durable_export,
    export_durable_continuation_state,
)
from intergrax.runtime.governance.orchestration_decision_bound_effect_composition import (
    lab_orchestration_decision_requirement_policy,
)
from intergrax.runtime.human.store import SQLiteHumanDecisionStore
from intergrax.runtime.registry.agent_registry_read import AgentRegistryRead
from intergrax.runtime.task.task import Task, TaskContext

from testing_support.agent_distribution.install_contract_authority_fixtures import (
    binding_agent_contract,
    package_contract_authority_record,
)
from testing_support.agent_platform_admin_harness import (
    admin_test_principal,
    allow_mutation_boundary,
    lifecycle_proof_durable_profile_stores,
)
from testing_support.agent_platform_dependency_resolver import (
    make_identity_dependency_resolver,
)
from testing_support.canonical_lifecycle_ping_agent import (
    CANONICAL_PING_CAPABILITY,
    CANONICAL_PING_CONTRACT_ID,
    CanonicalPingAgent,
)
from testing_support.canonical_me16_mixed_agent import (
    ME16_MIXED_CAPABILITY,
    ME16_MIXED_CONTRACT_ID,
    ME16_MIXED_TASK_INPUT,
)
from testing_support.cross_process_spine.durable_document_store import SqliteFileDocumentStore
from testing_support.dependency_concurrency_admission_config import (
    tool_dependency_concurrency_admission_configuration,
)

_DEFAULT_DIGEST = "sha256:" + ("a" * 64)
_STAGE15_SANDBOX_ROOT = Path(".tmp/proof/stage15-lifecycle/sandbox")


def _stage15_proof_environment(profile_id: str) -> ApplicationEnvironmentProfile:
    """Product defaults with observability backend required by host assembly validation."""
    env = ApplicationEnvironmentProfile.product_defaults(profile_id=profile_id)
    integration = env.integration_profile
    assert integration is not None
    env = env.model_copy(
        update={
            "capabilities": env.capabilities.model_copy(
                update={
                    "integrations": integration.model_copy(
                        update={"observability_backend": OTEL},
                    ),
                },
            ),
        },
    )
    env = env.model_copy(
        update={
            "observability_profile": env.observability_profile.model_copy(
                update={"otlp_export_endpoint": PACKAGE_GATE_OTLP_QUALIFICATION_ENDPOINT},
            ),
        },
    )
    assert env.sandbox is not None
    env = env.model_copy(
        update={"sandbox": env.sandbox.model_copy(update={"root": _STAGE15_SANDBOX_ROOT})},
    )
    reliability = env.reliability_profile
    if reliability.dependency_concurrency_admission is None:
        env = env.model_copy(
            update={
                "reliability_profile": reliability.model_copy(
                    update={
                        "dependency_concurrency_admission": (
                            tool_dependency_concurrency_admission_configuration(
                                "stage15-lifecycle-proof",
                            )
                        ),
                    },
                ),
            },
        )
    return env


@dataclass(frozen=True, slots=True)
class CanonicalLifecycleProofConfig:
    application_id: str
    environment_id: str
    logical_agent_id: str
    catalog_source_id: str
    catalog_entry_id: str
    catalog_provider_kind: CatalogProviderKind
    distribution_package_id: str
    package_version: str
    package_digest: str
    installation_slot_id: str
    application_binding_id: str
    installation_id: str
    metadata_ref: str
    factory_reference: AgentBindingFactoryReference
    revision_id: str
    test_input: str
    expected_output: str
    capability: str = CANONICAL_PING_CAPABILITY


def _stage15_project_metadata(
    config: CanonicalLifecycleProofConfig,
) -> AgentProjectMetadata:
    """Package metadata aligned with Stage 15 lab manifest contract authority."""
    if config.logical_agent_id == CANONICAL_PING_CONTRACT_ID:
        return AgentProjectMetadata(
            distribution_package_id=config.distribution_package_id,
            package_version=config.package_version,
            dependencies=(),
            declared_contracts=(
                AgentPackageContractDeclaration(
                    contract_id=CANONICAL_PING_CONTRACT_ID,
                    contract_version=CanonicalPingAgent.agent_version,
                    capabilities=(CANONICAL_PING_CAPABILITY,),
                ),
            ),
        )
    if config.logical_agent_id == ME16_MIXED_CONTRACT_ID:
        from testing_support.canonical_me16_mixed_agent import (
            ME16_MIXED_CAPABILITY,
            ME16_MIXED_CONTRACT_VERSION,
            ME16_MIXED_TOOL_ID,
        )

        return AgentProjectMetadata(
            distribution_package_id=config.distribution_package_id,
            package_version=config.package_version,
            dependencies=(),
            declared_contracts=(
                AgentPackageContractDeclaration(
                    contract_id=ME16_MIXED_CONTRACT_ID,
                    contract_version=ME16_MIXED_CONTRACT_VERSION,
                    capabilities=(ME16_MIXED_CAPABILITY, ME16_MIXED_TOOL_ID),
                ),
            ),
        )
    return AgentProjectMetadata(
        distribution_package_id=config.distribution_package_id,
        dependencies=(),
    )


def _stage15_lab_manifest_agent_bindings(
    config: CanonicalLifecycleProofConfig,
) -> list[AgentBinding]:
    """Roster closure for revision-bound projection (factory via roster builder_key)."""
    return [
        AgentBinding(
            contract_id=config.logical_agent_id,
            builder_key=config.logical_agent_id,
        ),
    ]


def lifecycle_install_package_contract_authority_records(
    config: CanonicalLifecycleProofConfig,
    *,
    package_digest: str,
    distribution_package_id: str,
    artifact_store_ref: str,
    agent_project_metadata_ref: str,
) -> tuple[PackageAgentContractAuthorityRecord, ...]:
    """Digest-bound install authority for canonical lifecycle / marketplace proof agents."""
    if config.logical_agent_id == CANONICAL_PING_CONTRACT_ID:
        contract = CanonicalPingAgent().get_contract()
    elif config.logical_agent_id == ME16_MIXED_CONTRACT_ID:
        from testing_support.canonical_me16_mixed_agent import me16_mixed_reference_contract

        contract = me16_mixed_reference_contract()
    else:
        raise ValueError(
            f"lifecycle install contract authority requires explicit records for {config.logical_agent_id!r}"
        )
    if contract.id != config.logical_agent_id:
        contract = contract.model_copy(update={"id": config.logical_agent_id})
    return (
        package_contract_authority_record(
            contract=contract,
            package_digest=package_digest,
            distribution_package_id=distribution_package_id,
            artifact_store_ref=artifact_store_ref,
            agent_project_metadata_ref=agent_project_metadata_ref,
        ),
    )


def phase9_production_composition_install_package_contract_authority_records(
    *,
    package_digest: str,
    distribution_package_id: str,
    artifact_store_ref: str,
    agent_project_metadata_ref: str,
) -> tuple[PackageAgentContractAuthorityRecord, ...]:
    """Digest-bound install authority for AC-4 Phase 9 production composition E2E."""
    template = binding_agent_contract(
        contract_id="contract.v1",
        version="1",
        description="phase9 production composition reference",
    )
    contract = template.model_copy(
        update={
            "capabilities": ["document.ocr"],
            "skills": [],
        }
    )
    return (
        package_contract_authority_record(
            contract=contract,
            package_digest=package_digest,
            distribution_package_id=distribution_package_id,
            artifact_store_ref=artifact_store_ref,
            agent_project_metadata_ref=agent_project_metadata_ref,
        ),
    )


def _stage15_install_package_contract_authority_records(
    config: CanonicalLifecycleProofConfig,
    *,
    package_digest: str,
    distribution_package_id: str,
    artifact_store_ref: str,
    agent_project_metadata_ref: str,
) -> tuple[PackageAgentContractAuthorityRecord, ...]:
    return lifecycle_install_package_contract_authority_records(
        config,
        package_digest=package_digest,
        distribution_package_id=distribution_package_id,
        artifact_store_ref=artifact_store_ref,
        agent_project_metadata_ref=agent_project_metadata_ref,
    )


def catalog_package_resolution_for_config(
    *,
    config: CanonicalLifecycleProofConfig,
    entry: AgentCatalogEntry,
    package_version: str,
    package_digest: str | None = None,
) -> CatalogPackageResolution:
    digest = package_digest if package_digest is not None else config.package_digest
    return CatalogPackageResolution(
        entry=entry,
        package_candidate=AgentPackageCandidate(
            distribution_package_id=config.distribution_package_id,
            package_version=package_version,
            package_digest=digest,
        ),
        artifact_locator=f"store://artifacts/{config.installation_id}",
    )


@dataclass(frozen=True, slots=True)
class CanonicalLifecycleProofResult:
    catalog_source_id: str
    distribution_package_id: str
    package_digest: str
    installation_id: str
    application_binding_id: str
    binding_revision: int
    effective_roster_revision_id: str
    runtime_revision_id: str
    materialization_artifact_digest: str
    materialized_runtime_lock_digest: str
    runtime_graph_digest: str
    traffic_serving_revision_id: str
    execution_agent_id: str
    execution_answer: str


class _MetadataProvider:
    def __init__(self, records: dict[str, AgentProjectMetadata]) -> None:
        self._records = records

    def get_metadata(self, metadata_ref: str) -> AgentProjectMetadata | None:
        return self._records.get(metadata_ref)


class _StaticCatalogProvider:
    def __init__(
        self,
        entries: tuple[AgentCatalogEntry, ...],
        *,
        resolutions_by_version: dict[str, CatalogPackageResolution],
    ) -> None:
        self._entries = entries
        self._resolutions_by_version = dict(resolutions_by_version)

    @property
    def catalog_source_id(self) -> str:
        return self._entries[0].catalog_source.catalog_source_id

    def list_entries(self, filters: object | None = None) -> list[AgentCatalogEntry]:
        del filters
        return list(self._entries)

    def resolve_package(self, entry: AgentCatalogEntry, *, version_selector: str) -> CatalogPackageResolution:
        matched = next(
            (item for item in self._entries if item.catalog_entry_id == entry.catalog_entry_id),
            None,
        )
        if matched is None:
            raise DynamicAgentAcquisitionResolutionError(
                "catalog entry is not published by this provider",
            )
        resolution = self._resolutions_by_version.get(version_selector)
        if resolution is None:
            raise DynamicAgentAcquisitionResolutionError(
                f"catalog provider has no resolution for version {version_selector!r}",
            )
        if resolution.entry.catalog_entry_id != entry.catalog_entry_id:
            raise DynamicAgentAcquisitionResolutionError(
                "resolved catalog entry id does not match requested entry",
            )
        return resolution

    def register_resolution(self, resolution: CatalogPackageResolution) -> None:
        """Test seam: add alternate exact release resolutions without replacing provider."""
        version = resolution.package_candidate.package_version
        self._resolutions_by_version[version] = resolution

    def health(self) -> None:
        return None


class _Stage15TrustRecordFactory:
    def build_trust_record(
        self,
        *,
        package_digest: str,
        package_id: str,
    ) -> AgentInstallationTrustRecord:
        del package_id
        return AgentInstallationTrustRecord(
            qualification_status=QualificationStatus.PRODUCTION_QUALIFIED,
            package_digest=package_digest,
            publisher_identity_ref="publisher:stage15",
            source_provider_id="builtin-stage15",
            trust_evidence_refs=(
                AgentTrustEvidenceRef(
                    evidence_id="evidence:stage15",
                    kind=AgentQualificationEvidenceKind.SIGNATURE_VERIFICATION,
                ),
            ),
        )


def _build_application_composition(
    config: CanonicalLifecycleProofConfig,
    tmp_path: Path,
    catalog_provider: CatalogSourceProvider,
    metadata_provider: _MetadataProvider,
) -> AgentCapabilityApplicationComposition:
    capability_rule = (
        build_task_capability_rule(
            rule_id="rule.me16.mixed.v1",
            task_kind=ME16_MIXED_CAPABILITY,
            required=(ME16_MIXED_CAPABILITY,),
        )
        if config.capability == ME16_MIXED_CAPABILITY
        else build_task_capability_rule(
            rule_id="rule.canonical.ping.v1",
            task_kind="canonical.ping",
            required=(CANONICAL_PING_CAPABILITY,),
        )
    )
    return AgentCapabilityApplicationComposition(
        capability_resolver=build_deterministic_task_capability_resolver(
            rules=(capability_rule,),
        ),
        catalog_providers=(catalog_provider,),
        package_metadata_refs={config.distribution_package_id: config.metadata_ref},
        package_logical_agents={config.distribution_package_id: config.logical_agent_id},
        trust_record_factory=_Stage15TrustRecordFactory(),
        admin_config=ProductionAgentPlatformAdminConfig(
            metadata_provider=metadata_provider,
            materialization_service=RuntimeMaterializationService(
                {
                    MaterializationTopology.VENV_BUNDLE: _LifecycleVenvBundleMaterializer(
                        tmp_path,
                    ),
                }
            ),
            dependency_resolver=make_identity_dependency_resolver(),
            mutation_authorization_boundary=allow_mutation_boundary(),
            environment_tenant_resolver=StaticApplicationEnvironmentTenantResolver(
                "tenant-test",
            ),
            package_trust=lab_package_trust_composition(),
            catalog_provider=catalog_provider,
        ),
        delegated_plan_config=ProductionDelegatedSubtaskPlanConfig(
            application_id=config.application_id,
            application_environment_id=config.environment_id,
            application_release_id="rel-stage15",
            package_metadata_refs={config.distribution_package_id: config.metadata_ref},
            package_logical_agents={
                config.distribution_package_id: config.logical_agent_id,
            },
        ),
    )


class _LifecycleVenvBundleMaterializer:
    topology = MaterializationTopology.VENV_BUNDLE
    materializer_id = "intergrax.stage15-lifecycle-proof"
    materializer_version = "1.0.0"

    def __init__(self, artifact_root_base: Path) -> None:
        self._artifact_root_base = artifact_root_base

    def materialize(self, materialization_input: MaterializationInput) -> MaterializationOutput:
        revision_id = materialization_input.runtime_revision.runtime_revision_id
        artifact_root = self._artifact_root_base / revision_id
        site_packages = artifact_root / "site-packages"
        site_packages.mkdir(parents=True, exist_ok=True)
        package_dir = site_packages / "example_agent"
        package_dir.mkdir(exist_ok=True)
        (package_dir / "__init__.py").write_text("", encoding="utf-8")

        for entry in materialization_input.effective_roster.entries:
            if not entry.effective_enablement:
                continue
            factory_reference = entry.factory_reference
            if factory_reference is None or factory_reference.factory_path is None:
                continue
            module_name, function_name = factory_reference.factory_path.rsplit(".", 1)
            relative_module = module_name.removeprefix("example_agent.")
            if entry.logical_agent_id == ME16_MIXED_CONTRACT_ID:
                from testing_support.me16_materialized_agent_source import (
                    render_me16_materialized_agent_module,
                )

                (package_dir / f"{relative_module}.py").write_text(
                    render_me16_materialized_agent_module(function_name=function_name),
                    encoding="utf-8",
                )
                continue
            (package_dir / f"{relative_module}.py").write_text(
                textwrap.dedent(
                    f"""
                    from intergrax.agents.authoring.patterns.reflex import ReflexAgent
                    from intergrax.agents.authoring.patterns.types import (
                        AgentEvaluation,
                        CognitiveEvaluation,
                        Observation,
                        ReasoningResult,
                    )
                    from intergrax.contracts.agent_contract_meta import AgentContract, AgentRiskLevel
                    from intergrax.contracts.agent_lifecycle_state import AgentLifecycleState
                    from intergrax.contracts.agent_run_enums import CognitivePattern
                    from intergrax.contracts.agent_step_context import AgentStepContext
                    from intergrax.contracts.capability import CapabilityMatchResult
                    from intergrax.agents.reference_harness import default_reference_harness
                    from intergrax.runtime.nexus.agents.reference_harness_runtime import (
                        build_lab_agent_runtime_context,
                    )
                    from testing_support.builder import MeteringFakeLLMAdapter
                    from intergrax.runtime.nexus.engine.runtime_context import RuntimeContext
                    from intergrax.runtime.nexus.responses.response_schema import RuntimeRequest
                    from intergrax.runtime.task.task import TaskContext

                    _CONTRACT_ID = "canonical-ping-agent"
                    _CAPABILITY = "canonical.ping"
                    _PING_INPUT = "ping"
                    _PING_OUTPUT = "canonical-agent-ok"


                    class _MaterializedCanonicalPingAgent(ReflexAgent):
                        contract_id = _CONTRACT_ID
                        capabilities = (_CAPABILITY,)
                        agent_name = "Canonical Ping Agent"
                        agent_description = "Stage 15 materialized lifecycle proof agent."
                        agent_version = "1.0.0"
                        risk_level = AgentRiskLevel.LOW
                        max_steps = 1
                        cognitive_pattern = CognitivePattern.REFLEX

                        def get_contract(self) -> AgentContract:
                            return AgentContract(
                                id=self.contract_id,
                                name=self.agent_name,
                                description=self.agent_description,
                                version=self.agent_version,
                                capabilities=list(self.capabilities),
                                skills=[],
                                extra_tools=[],
                                risk_level=self.risk_level,
                                lifecycle_state=AgentLifecycleState.PRODUCTION,
                                production_eligible=True,
                                owner_team="platform",
                                owner_contact="harness@intergrax",
                                on_call_contact="harness@intergrax",
                                runbook_ref="docs/project/architecture/AGENT_DISTRIBUTION.md",
                                modality_profile_id="lab.default",
                                output_schema={{"type": "object", "properties": {{"answer": {{"type": "string"}}}}}},
                                validation_rules=["structured_output"],
                                max_steps=self.max_steps,
                                cognitive_pattern=self.cognitive_pattern,
                                pattern_version=self.pattern_version,
                            )

                        def can_handle(self, task_context: TaskContext) -> CapabilityMatchResult:
                            capability = task_context.capability
                            if capability in (None, _CAPABILITY):
                                return CapabilityMatchResult(
                                    matched=True,
                                    agent_id=self.contract_id,
                                    matched_capabilities=[_CAPABILITY],
                                    score=1.0,
                                    rationale="canonical lifecycle proof agent",
                                )
                            return CapabilityMatchResult(
                                matched=False,
                                rationale="capability not supported",
                            )

                        def build_context(self, request: RuntimeRequest) -> RuntimeContext:
                            return build_lab_agent_runtime_context(
                                request=request,
                                llm_adapter=MeteringFakeLLMAdapter(),
                                harness=default_reference_harness(),
                            )

                        async def perceive(self, step_ctx: AgentStepContext) -> Observation:
                            message = self.read_run_input(step_ctx)
                            return Observation(summary=message or "")

                        async def reason(
                            self,
                            step_ctx: AgentStepContext,
                            observation: Observation,
                        ) -> ReasoningResult:
                            del step_ctx
                            return ReasoningResult(thought=observation.summary)

                        async def act(
                            self,
                            step_ctx: AgentStepContext,
                            reasoning: ReasoningResult,
                        ) -> dict[str, object]:
                            del step_ctx
                            if reasoning.thought == _PING_INPUT:
                                return {{"summary": _PING_OUTPUT, "answer": _PING_OUTPUT}}
                            return {{
                                "summary": f"unexpected-input:{{reasoning.thought}}",
                                "answer": f"unexpected-input:{{reasoning.thought}}",
                            }}

                        def evaluate(
                            self,
                            step_ctx: AgentStepContext,
                            output: dict[str, object],
                        ) -> AgentEvaluation:
                            del step_ctx, output
                            return AgentEvaluation(
                                verdict=CognitiveEvaluation.COMPLETE,
                                reason="canonical_ping_goal_met",
                            )


                    def {function_name}(ctx, binding):
                        del ctx, binding
                        return _MaterializedCanonicalPingAgent()
                    """
                ).strip()
                + "\n",
                encoding="utf-8",
            )

        lock = materialization_input.materialized_runtime_lock
        (artifact_root / RUNTIME_LOCK_MANIFEST_FILENAME).write_text(
            json.dumps(lock.model_dump(mode="json"), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (artifact_root / ".intergrax-runtime-graph.json").write_text(
            "{}\n",
            encoding="utf-8",
        )
        digest = directory_content_digest(artifact_root)
        return MaterializationOutput(
            materialization_artifact_digest=digest,
            artifact_locator=f"test://{artifact_root.resolve().as_posix()}",
            health_check_evidence_ref=f"test://{artifact_root.resolve().as_posix()}",
            runtime_graph_manifest_path=".intergrax-runtime-graph.json",
            topology=self.topology,
        )


def me16_mixed_lifecycle_proof_config(
    *,
    catalog_provider_kind: CatalogProviderKind = CatalogProviderKind.BUILTIN,
    catalog_source_id: str = "builtin-me16",
) -> CanonicalLifecycleProofConfig:
    return CanonicalLifecycleProofConfig(
        application_id="me16_mixed_app",
        environment_id="env_me16_mixed",
        logical_agent_id=ME16_MIXED_CONTRACT_ID,
        catalog_source_id=catalog_source_id,
        catalog_entry_id="cat-me16-mixed",
        catalog_provider_kind=catalog_provider_kind,
        distribution_package_id="intergrax-me16-mixed-worker",
        package_version="1.0.0",
        package_digest=_DEFAULT_DIGEST,
        installation_slot_id="slot-me16-mixed",
        application_binding_id="bind-me16-mixed",
        installation_id="inst-me16-mixed",
        metadata_ref="meta://me16-mixed",
        factory_reference=AgentBindingFactoryReference(
            factory_path="example_agent.factory.build_me16_mixed_agent",
        ),
        revision_id="rev-me16-mixed",
        test_input=ME16_MIXED_TASK_INPUT,
        expected_output="",
        capability=ME16_MIXED_CAPABILITY,
    )


def default_stage15_proof_config(
    *,
    catalog_provider_kind: CatalogProviderKind = CatalogProviderKind.BUILTIN,
    catalog_source_id: str = "builtin-stage15",
) -> CanonicalLifecycleProofConfig:
    return CanonicalLifecycleProofConfig(
        application_id="stage15_app",
        environment_id="env_stage15",
        logical_agent_id=CANONICAL_PING_CONTRACT_ID,
        catalog_source_id=catalog_source_id,
        catalog_entry_id="cat-canonical-ping",
        catalog_provider_kind=catalog_provider_kind,
        distribution_package_id="intergrax-canonical-ping-agent",
        package_version="1.0.0",
        package_digest=_DEFAULT_DIGEST,
        installation_slot_id="slot-canonical-ping",
        application_binding_id="bind-canonical-ping",
        installation_id="inst-canonical-ping",
        metadata_ref="meta://canonical-ping",
        factory_reference=AgentBindingFactoryReference(
            factory_path="example_agent.factory.build_agent",
        ),
        revision_id="rev-stage15-canonical",
        test_input="ping",
        expected_output="canonical-agent-ok",
    )


@dataclass(frozen=True, slots=True)
class CanonicalAgentLifecycleProofStack:
    config: CanonicalLifecycleProofConfig
    runtime_root: Path
    composition: ProductionProcessComposition
    launcher: ReferenceProductionLifecycleLauncher
    governance: ReferenceProductionControlPlaneGovernance
    catalog_provider: CatalogSourceProvider
    manifest: ApplicationManifest
    environment: ApplicationEnvironmentProfile
    agent_manager_query: AgentManagerQueryService

    @property
    def admin(self) -> AgentPlatformAdminService:
        capability_runtime = self.composition.agent_capability_runtime
        assert capability_runtime is not None
        return capability_runtime.admin_service

    @classmethod
    def build(
        cls,
        tmp_path: Path,
        config: CanonicalLifecycleProofConfig | None = None,
    ) -> CanonicalAgentLifecycleProofStack:
        resolved = config or default_stage15_proof_config()
        environment = _stage15_proof_environment(resolved.environment_id)
        catalog_entry = AgentCatalogEntry(
            catalog_entry_id=resolved.catalog_entry_id,
            catalog_source=CatalogSourceIdentity(
                catalog_source_id=resolved.catalog_source_id,
                provider_kind=resolved.catalog_provider_kind,
            ),
            display_name="Canonical Ping",
            package_id_line=resolved.distribution_package_id,
        )
        catalog_provider = _StaticCatalogProvider(
            (catalog_entry,),
            resolutions_by_version={
                resolved.package_version: catalog_package_resolution_for_config(
                    config=resolved,
                    entry=catalog_entry,
                    package_version=resolved.package_version,
                ),
            },
        )
        metadata_provider = _MetadataProvider(
            {
                resolved.metadata_ref: _stage15_project_metadata(resolved),
            }
        )
        application_composition = _build_application_composition(
            resolved,
            tmp_path,
            catalog_provider,
            metadata_provider,
        )
        base_composition = create_reference_production_process_composition()
        lifecycle_services = wire_reference_production_lifecycle_services(base_composition)
        capability_runtime = build_production_agent_capability_runtime(
            agent_platform_runtime=base_composition.agent_platform_runtime,
            application_composition=application_composition,
            lifecycle_services=lifecycle_services,
        )
        composition = ProductionProcessComposition(
            agent_platform_runtime=base_composition.agent_platform_runtime,
            agent_capability_runtime=capability_runtime,
        )
        governance = build_reference_production_control_plane_governance(
            environment,
            tenant_id="tenant-test",
        )
        launcher = ReferenceProductionLifecycleLauncher(
            composition,
            services=lifecycle_services,
            mutation_authorization_boundary=allow_mutation_boundary(),
            environment_tenant_resolver=governance.environment_tenant_resolver,
        )
        state = composition.agent_platform_runtime.distribution_state
        stores = composition.agent_platform_runtime.stores
        installation_store = InMemoryAgentInstallationStore(state)
        agent_manager_query = AgentManagerQueryService(
            catalog_provider=catalog_provider,
            installation_store=installation_store,
            binding_store=InMemoryApplicationAgentBindingStore(state),
            revision_store=stores.revision_store,
            serving_store=stores.serving_store,
            roster_builder=EffectiveRosterBuilder(installation_store),
        )
        manifest = ApplicationManifest.lab(
            app_id=resolved.application_id,
            name="Stage 15 Canonical Lifecycle Proof",
            agents=_stage15_lab_manifest_agent_bindings(resolved),
        )
        return cls(
            config=resolved,
            runtime_root=tmp_path,
            composition=composition,
            launcher=launcher,
            governance=governance,
            catalog_provider=catalog_provider,
            manifest=manifest,
            environment=environment,
            agent_manager_query=agent_manager_query,
        )

    def discover_catalog_entry(self) -> AgentCatalogEntry:
        entries = self.catalog_provider.list_entries()
        assert len(entries) == 1
        entry = entries[0]
        assert entry.catalog_source.catalog_source_id == self.config.catalog_source_id
        assert entry.package_id_line == self.config.distribution_package_id
        return entry

    def install_from_catalog(self, *, mutation_id: str = "mut-stage15-install") -> None:
        catalog_entry = self.discover_catalog_entry()
        assert catalog_entry.package_id_line == self.config.distribution_package_id
        principal = admin_test_principal()
        self.admin.install_agent(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            request=InstallAgentRequest(
                mutation_id=mutation_id,
                installation_id=self.config.installation_id,
                installation_slot_id=self.config.installation_slot_id,
                package_identity=AgentPackageIdentity(
                    distribution_package_id=self.config.distribution_package_id,
                    package_version=self.config.package_version,
                    package_digest=self.config.package_digest,
                ),
                artifact_store_ref=f"store://artifacts/{self.config.installation_id}",
                trust_record=AgentInstallationTrustRecord(
                    qualification_status=QualificationStatus.PRODUCTION_QUALIFIED,
                    package_digest=self.config.package_digest,
                    publisher_identity_ref="publisher:stage15",
                    source_provider_id=catalog_entry.catalog_source.catalog_source_id,
                    trust_evidence_refs=(
                        AgentTrustEvidenceRef(
                            evidence_id="evidence:stage15",
                            kind=AgentQualificationEvidenceKind.SIGNATURE_VERIFICATION,
                        ),
                    ),
                ),
                agent_project_metadata_ref=self.config.metadata_ref,
                package_contract_authority=_stage15_install_package_contract_authority_records(
                    self.config,
                    package_digest=self.config.package_digest,
                    distribution_package_id=self.config.distribution_package_id,
                    artifact_store_ref=f"store://artifacts/{self.config.installation_id}",
                    agent_project_metadata_ref=self.config.metadata_ref,
                ),
            ),
            principal=principal,
        )

    def bind_enabled_agent(self, *, mutation_id: str = "mut-stage15-bind") -> int:
        principal = admin_test_principal()
        self.admin.bind_agent(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            request=BindAgentRequest(
                mutation_id=mutation_id,
                application_binding_id=self.config.application_binding_id,
                logical_agent_id=self.config.logical_agent_id,
                installation_slot_id=self.config.installation_slot_id,
                factory_reference=self.config.factory_reference,
                enablement=True,
            ),
            principal=principal,
        )
        binding = self.admin.list_bindings(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        ).bindings[0]
        self.admin.enable_binding(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            application_binding_id=self.config.application_binding_id,
            request=SetAgentEnablementRequest(
                mutation_id=f"{mutation_id}:enable",
                expected_revision=binding.binding_revision,
            ),
            principal=principal,
        )
        enabled_binding = self.admin.list_bindings(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        ).bindings[0]
        return enabled_binding.binding_revision

    def inspect_effective_roster(self) -> EffectiveRosterView:
        roster = self.admin.inspect_effective_roster(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        )
        entry = next(item for item in roster.entries if item.logical_agent_id == self.config.logical_agent_id)
        assert entry.installation_slot_id == self.config.installation_slot_id
        assert entry.effective_enablement is True
        assert entry.package_digest == self.config.package_digest
        assert entry.distribution_package_id == self.config.distribution_package_id
        return roster

    def build_revision(
        self,
        *,
        revision_id: str | None = None,
        mutation_id: str = "mut-stage15-build",
    ) -> BuildRevisionResult:
        resolved_revision_id = revision_id or self.config.revision_id
        return self.admin.build_application_revision(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            request=BuildApplicationRevisionRequest(
                mutation_id=mutation_id,
                runtime_revision_id=resolved_revision_id,
                application_release_id="rel-stage15",
                platform_version="0.1.0",
                python_version="3.12",
                source_context_root="/tmp/src",
                output_root="/tmp/out",
                application_source_root=f"applications/{self.config.application_id}",
                materialization_topology=MaterializationTopology.VENV_BUNDLE,
                repository_declaration=RepositoryDependencyDeclaration(
                    application_release_id="rel-stage15",
                    direct_dependencies=(),
                ),
                resolver_algorithm_id="intergrax.stage15-resolver",
                resolver_algorithm_version="1.0.0",
            ),
            principal=admin_test_principal(),
        )

    def register_projection_and_activate(self, built: BuildRevisionResult) -> str:
        assert built.artifact_locator is not None
        assert built.materialization_artifact_digest is not None
        assert built.materialized_runtime_lock_digest is not None
        assert built.runtime_graph_digest is not None

        bundle = build_production_registry_projection_input_bundle_for_revision(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            runtime_revision_id=built.runtime_revision_id,
            manifest=self.manifest,
            build_context=ApplicationBuildContext.for_manifest(self.manifest),
            authority=self.composition.agent_platform_runtime.registry_projection_authority,
        )
        serving_before = self.admin.inspect_serving(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        )
        activation_request = ActivateRuntimeRevisionRequest(
            mutation_id=f"mut-stage15-activate:{built.runtime_revision_id}",
            runtime_revision_id=built.runtime_revision_id,
            artifact_locator=built.artifact_locator,
            expected_artifact_digest=built.materialization_artifact_digest,
            expected_serving_pointer_revision=serving_before.serving_pointer_revision,
            expected_prior_traffic_revision_id=serving_before.traffic_serving_revision_id,
        )
        result = self.launcher.deploy_and_activate(
            projection_input=bundle,
            activation_request=activation_request,
            principal=self.governance.principal,
            admission_mutation_id=reference_admission_mutation_id(
                built.runtime_revision_id,
            ),
        )
        assert result.runtime_revision_id == built.runtime_revision_id
        assert result.application_id == self.config.application_id
        assert result.application_environment_id == self.config.environment_id
        assert result.resolved_projection.evidence.runtime_revision_id == built.runtime_revision_id
        assert result.serving_pointer_revision == serving_before.serving_pointer_revision + 1
        serving = self.admin.inspect_serving(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        )
        assert serving.traffic_serving_revision_id == built.runtime_revision_id
        assert serving.serving_pointer_revision == result.serving_pointer_revision
        return serving.traffic_serving_revision_id

    def resolve_serving_projection(self) -> MaterializedRegistryProjection:
        serving = self.admin.inspect_serving(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
        )
        assert serving.traffic_serving_revision_id is not None
        projection = bootstrap_production_registry_projection(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            stores=self.composition.agent_platform_runtime.stores,
        )
        assert projection.evidence.runtime_revision_id == serving.traffic_serving_revision_id
        return projection

    def resolve_registry_read(self) -> AgentRegistryRead:
        projection = self.resolve_serving_projection()
        registry, evidence = resolve_harness_host_registry(
            manifest=self.manifest,
            build_context=ApplicationBuildContext.for_manifest(self.manifest),
            environment=self.environment,
            assembly_mode=RegistryAssemblyMode.REVISION_BOUND,
            registry_projection=projection,
        )
        assert evidence is projection.evidence
        assert registry.has(self.config.logical_agent_id)
        return registry

    def resolve_projection_for_revision(
        self,
        runtime_revision_id: str,
    ) -> MaterializedRegistryProjection:
        return build_production_registry_projection_for_revision(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            runtime_revision_id=runtime_revision_id,
            manifest=self.manifest,
            build_context=ApplicationBuildContext.for_manifest(self.manifest),
            authority=self.composition.agent_platform_runtime.registry_projection_authority,
        )

    async def execute_canonical(self) -> tuple[str, str]:
        projection = self.resolve_serving_projection()
        profile_stores = lifecycle_proof_durable_profile_stores(self.runtime_root)
        authority = self.composition.agent_platform_runtime.registry_projection_authority
        resolved_revision = authority.require_for_revision(
            application_id=self.config.application_id,
            application_environment_id=self.config.environment_id,
            runtime_revision_id=projection.evidence.runtime_revision_id,
        )
        contract_authority = authority.roster_contract_authority_for(
            resolved=resolved_revision,
            manifest=self.manifest,
        )
        collaborative_work = open_sqlite_collaborative_work_repositories(
            str(self.runtime_root / "collaborative-work.sqlite"),
        )
        continuation_backing = ExecutionContinuationDurableBacking()
        continuation_store = execution_continuation_state_store_from_durable_export(
            export_durable_continuation_state(continuation_backing),
        )
        host_runtime = build_harness_host_runtime(
            self.manifest,
            self.environment,
            tenant_id="tenant-test",
            registry_projection=projection,
            registry_assembly_mode=RegistryAssemblyMode.REVISION_BOUND,
            agent_contract_authority=contract_authority,
            collaborative_work_repositories=collaborative_work,
            orchestration_decision_requirement_policy=(lab_orchestration_decision_requirement_policy()),
            execution_continuation_state_store=continuation_store,
            trace_db_path=self.runtime_root / "trace.db",
            runtime_events_db_path=self.runtime_root / "runtime_events.db",
            human_decision_store=SQLiteHumanDecisionStore(db_path=self.runtime_root / "human-decisions.sqlite"),
            document_store=SqliteFileDocumentStore(
                self.runtime_root / "documents.sqlite",
                cursor_secret=b"harness-proof-document-store-cursor-fixture",
            ),
            revision_store=profile_stores.revision_store,
            pinning_store=profile_stores.pinning_store,
            active_store=profile_stores.active_store,
        )
        task = Task(
            tenant_id="tenant-test",
            user_id="proof-user",
            message=self.config.test_input,
            agent_id=self.config.logical_agent_id,
            context=TaskContext(capability=self.config.capability),
        )
        try:
            result = await host_runtime.execution.execute(task)
        finally:
            close_harness_host_runtime(host_runtime)
        assert result.agent_id == self.config.logical_agent_id
        assert result.answer == self.config.expected_output
        assert result.agent_id is not None
        assert result.answer is not None
        return result.agent_id, result.answer

    def run_happy_path(self, *, verify_execution: bool = True) -> CanonicalLifecycleProofResult:
        self.install_from_catalog()
        binding_revision = self.bind_enabled_agent()
        roster = self.inspect_effective_roster()
        built = self.build_revision()
        traffic_revision_id = self.register_projection_and_activate(built)
        registry = self.resolve_registry_read()
        assert isinstance(registry, AgentRegistryRead)
        assert registry.has(self.config.logical_agent_id)
        materialization = self.composition.agent_platform_runtime.stores.materialization_store.get_by_revision(
            built.runtime_revision_id,
        )
        assert materialization is not None
        assert materialization.runtime_revision_id == built.runtime_revision_id
        assert materialization.materialization_artifact_digest == built.materialization_artifact_digest
        assert built.materialization_artifact_digest is not None
        assert built.materialized_runtime_lock_digest is not None
        assert built.runtime_graph_digest is not None
        assert built.artifact_locator is not None
        assert roster.effective_roster_revision_id is not None
        if verify_execution:
            execution_agent_id, execution_answer = asyncio.run(self.execute_canonical())
        else:
            execution_agent_id = self.config.logical_agent_id
            execution_answer = self.config.expected_output
        return CanonicalLifecycleProofResult(
            catalog_source_id=self.config.catalog_source_id,
            distribution_package_id=self.config.distribution_package_id,
            package_digest=self.config.package_digest,
            installation_id=self.config.installation_id,
            application_binding_id=self.config.application_binding_id,
            binding_revision=binding_revision,
            effective_roster_revision_id=roster.effective_roster_revision_id,
            runtime_revision_id=built.runtime_revision_id,
            materialization_artifact_digest=built.materialization_artifact_digest,
            materialized_runtime_lock_digest=built.materialized_runtime_lock_digest,
            runtime_graph_digest=built.runtime_graph_digest,
            traffic_serving_revision_id=traffic_revision_id,
            execution_agent_id=execution_agent_id,
            execution_answer=execution_answer,
        )


__all__ = [
    "CanonicalAgentLifecycleProofStack",
    "CanonicalLifecycleProofConfig",
    "CanonicalLifecycleProofResult",
    "catalog_package_resolution_for_config",
    "default_stage15_proof_config",
]

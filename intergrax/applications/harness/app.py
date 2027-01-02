# © Artur Czarnecki. All rights reserved.

"""HarnessApplication facade — graph-style authoring entry (Phase DX-2.1, no LangGraph)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import FastAPI

from intergrax.agents.agent_contract import Agent
from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.execution_mode import ExecutionMode
from intergrax.applications.contracts.graph_builder import AgentGraph
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
from intergrax.applications.harness.yaml_loader import merge_manifest_with_files
from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy
from intergrax.harness.application_host import ApplicationHost
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.llm_adapters.registry.profile import LLMProfile
from intergrax.runtime.registry.agent_registry import AgentRegistry

if TYPE_CHECKING:
    from intergrax.applications._shared.harness_host_runtime import HarnessHostRuntime


class HarnessApplication:
    """
    Fluent builder for a Tier-3 harness host.

    Example::

        app = (
            HarnessApplication("my_lab")
            .agents(EchoAgent, contract_id="echo")
            .integrations(lab_stack())
            .mode("balanced")
            .build_fastapi()
        )
    """

    def __init__(
        self,
        app_id: str,
        *,
        name: str | None = None,
        route_prefix: str | None = None,
        env_prefix: str | None = None,
        tenant_id: str | None = None,
    ) -> None:
        """``tenant_id`` names the one tenant the host serves; a fail-closed posture refuses every task without it."""
        slug = app_id.strip().lower()
        self._app_id = slug
        self._tenant_id = (tenant_id or "").strip() or None
        self._name = name or f"{slug.replace('_', ' ').title()} Application"
        self._route_prefix = route_prefix or f"/v1/{slug}"
        self._env_prefix = env_prefix or f"{slug.upper()}_"
        self._agent_bindings: list[AgentBinding] = []
        self._integration_profile: IntegrationProfile | None = None
        self._environment: ApplicationEnvironmentProfile | None = None
        self._graph: AgentGraph | None = None
        self._execution_mode: ExecutionMode = ExecutionMode.BALANCED
        self._llm_profile: LLMProfile | None = None
        self._host: ApplicationHost | None = None
        self._manifest: ApplicationManifest | None = None
        self._runtime: HarnessHostRuntime | None = None

    def agents(
        self,
        agent_type: type[Agent],
        /,
        *,
        contract_id: str,
        capabilities: list[str] | None = None,
    ) -> HarnessApplication:
        self._agent_bindings.append(
            AgentBinding.mount(
                agent_type,
                contract_id=contract_id,
                capabilities=capabilities,
            )
        )
        return self

    def integrations(self, profile: IntegrationProfile) -> HarnessApplication:
        self._integration_profile = profile
        return self

    def environment(self, profile: ApplicationEnvironmentProfile) -> HarnessApplication:
        self._environment = profile
        return self

    def graph(self, graph: AgentGraph) -> HarnessApplication:
        self._graph = graph
        return self

    def mode(self, mode: str | ExecutionMode) -> HarnessApplication:
        if isinstance(mode, str):
            self._execution_mode = ExecutionMode(mode)
        else:
            self._execution_mode = mode
        return self

    def llm(self, profile: LLMProfile) -> HarnessApplication:
        self._llm_profile = profile
        return self

    def hooks(self, host: ApplicationHost) -> HarnessApplication:
        self._host = host
        return self

    def manifest(self, manifest: ApplicationManifest) -> HarnessApplication:
        self._manifest = manifest
        return self

    def from_files(
        self,
        *,
        env_path: Path | None = None,
        agents_path: Path | None = None,
    ) -> HarnessApplication:
        base = self._build_manifest()
        self._manifest = merge_manifest_with_files(base, env_path=env_path, agents_path=agents_path)
        if self._manifest.environment is not None:
            self._environment = self._manifest.environment
        return self

    def _build_manifest(self) -> ApplicationManifest:
        if self._manifest is not None:
            return self._manifest
        bindings = list(self._agent_bindings)
        return ApplicationManifest.lab(
            app_id=self._app_id,
            name=self._name,
            route_prefix=self._route_prefix,
            env_prefix=self._env_prefix,
            agents=bindings,
            environment=self._resolve_environment(),
        )

    def _resolve_environment(self) -> ApplicationEnvironmentProfile:
        if self._environment is not None:
            env = self._environment
        else:
            env = ApplicationEnvironmentProfile.lab_defaults(profile_id=f"{self._app_id}.harness")
        if self._integration_profile is not None:
            env = env.model_copy(update={"integration_profile": self._integration_profile})
        if self._graph is not None:
            graph_spec = self._graph.build()
            env = env.model_copy(update={"graph_spec": graph_spec})
        if self._llm_profile is not None:
            env = env.model_copy(update={"llm_profile": self._llm_profile})
        env = env.model_copy(update={"execution_mode": self._execution_mode})
        return env

    def build_runtime(
        self,
        *,
        settings: Any = None,
        use_in_memory_trace: bool = True,
        trace_db_path: Path | None = None,
        runtime_events_db_path: Path | None = None,
        orchestration_decision_requirement_policy: DecisionRequirementPolicy | None = None,
    ) -> HarnessHostRuntime:
        from intergrax.applications._shared.harness_host_runtime import (
            build_harness_host_runtime,
        )

        manifest = self._build_manifest()
        environment = manifest.environment or self._resolve_environment()
        self._runtime = build_harness_host_runtime(
            manifest,
            environment,
            settings=settings,
            trace_db_path=trace_db_path,
            runtime_events_db_path=runtime_events_db_path,
            use_in_memory_trace=use_in_memory_trace,
            application_host=self._host,
            orchestration_decision_requirement_policy=orchestration_decision_requirement_policy,
            disable_human_decision_persistence=True,
            tenant_id=self._tenant_id,
        )
        return self._runtime

    def registry(self) -> AgentRegistry:
        if self._runtime is None:
            self.build_runtime()
        assert self._runtime is not None
        return self._runtime.registry

    @releases_resources_on_startup_failure
    def build_fastapi(
        self,
        *,
        settings: Any = None,
        mount_routes: bool = True,
    ) -> FastAPI:
        """Build a lab-style FastAPI app with run + agents routes."""
        runtime = self.build_runtime(settings=settings)
        from intergrax.applications.harness.lab_fastapi import create_lab_fastapi_from_runtime

        return create_lab_fastapi_from_runtime(
            runtime,
            route_prefix=self._route_prefix,
            mount_routes=mount_routes,
        )

    def serve(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 8090,
        settings: Any = None,
    ) -> None:
        """Run uvicorn on :meth:`build_fastapi` (local development; refuses strict mode)."""
        import uvicorn

        from intergrax.applications._shared.development_serving_guard import refuse_strict_development_serving

        refuse_strict_development_serving(
            entrypoint="HarnessApplication.serve",
            execution_mode=self._execution_mode,
        )
        app = self.build_fastapi(settings=settings)
        uvicorn.run(app, host=host, port=port)

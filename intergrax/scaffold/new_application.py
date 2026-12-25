# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 application scaffold CLI (Phase N.3–N.4) — lab and product profiles."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from textwrap import dedent

from intergrax.scaffold.adr_templates import write_application_adr_scaffold
from intergrax.scaffold.agent_catalog import ScaffoldAgentSpec, resolve_agent_specs
from intergrax.scaffold.application_configuration_doc import (
    render_application_configuration_doc,
    render_application_env_example,
)
from intergrax.scaffold.application_extension_templates import (
    extensions_readme,
    local_prefix_echo_plugin_py,
    tool_wiring_local_extension_block,
)
from intergrax.scaffold.application_layout import (
    write_application_journal_scaffold,
    write_sample_docs_scaffold,
)
from intergrax.scaffold.application_names import (
    ScaffoldApplicationNames,
)
from intergrax.scaffold.application_pyproject import (
    platform_extras_for_profile,
    render_application_pyproject,
)
from intergrax.scaffold.build_deploy_doc import render_build_deploy_doc
from intergrax.scaffold.doc_templates import (
    render_application_architecture_doc,
    render_application_implementation_plan,
)
from intergrax.scaffold.docker_templates import write_application_docker
from intergrax.scaffold.package_writer import resolve_scaffold_package_writer
from intergrax.scaffold.signal_templates import write_application_signal_scaffold
from intergrax.scaffold.tracing_templates import write_application_tracing_scaffold

_PROFILES = ("lab", "product")


def _write(path: Path, content: str, *, force: bool) -> None:
    if path.exists() and not force:
        raise FileExistsError(f"File already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _manifest_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    short = names.short
    route_prefix = names.route_prefix
    env_prefix_value = names.env_prefix
    agent_imports = "\n".join(f"from {s.module} import {s.class_name}" for s in specs)
    mounts = []
    for s in specs:
        caps = ", ".join(repr(c) for c in s.capabilities)
        cap_arg = f", capabilities=[{caps}]" if s.capabilities else ""
        mounts.append(f'        AgentBinding.mount({s.class_name}, contract_id="{s.contract_id}"{cap_arg}),')
    mounts_block = "\n".join(mounts)
    body = dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Declarative agent roster for {pkg}."""

        from __future__ import annotations

        from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
        from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
        from intergrax.integrations.registry.profile import IntegrationProfile
        from intergrax.integrations.registry.presets import lab_stack
        # __AGENT_IMPORTS__

        def build_{short}_manifest() -> ApplicationManifest:
            environment = ApplicationEnvironmentProfile.lab_defaults(profile_id="{short}.scaffold")
            return ApplicationManifest.lab(
                app_id="{short}",
                name="{names.display} Lab Application",
                route_prefix="{route_prefix}",
                env_prefix="{env_prefix_value}",
                integration_profile=lab_stack(),
                environment=environment,
                agents=[
        {mounts_block}
                ],
                description="Scaffolded Tier-3 lab environment (Phase DX-1.5)",
            )


        APPLICATION_MANIFEST = build_{short}_manifest()
        '''
    )
    return body.replace("# __AGENT_IMPORTS__", agent_imports)


def _agent_builders_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    builders_const = names.builders_const
    agent_imports = "\n".join(f"from {s.module} import {s.class_name}" for s in specs)
    entries = "\n".join(f"        {s.class_name}: _zero_arg_factory({s.class_name})," for s in specs)
    body = dedent(
        f"""\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        from intergrax.agents.agent_contract import Agent
        from intergrax.applications.contracts.build_context import ApplicationBuildContext
        from intergrax.applications.contracts.factory import AgentFactory
        from intergrax.applications.contracts.manifest import AgentBinding
        # __AGENT_IMPORTS__

        def _zero_arg_factory(agent_cls: type[Agent]) -> AgentFactory:
            def _build(
                _ctx: ApplicationBuildContext[None],
                _binding: AgentBinding,
            ) -> Agent:
                return agent_cls()

            return _build


        {builders_const}: dict[type[Agent], AgentFactory] = {{
        # __BUILDER_ENTRIES__
        }}
        """
    )
    return body.replace("# __AGENT_IMPORTS__", agent_imports).replace("# __BUILDER_ENTRIES__", entries)


def _settings_py(names: ScaffoldApplicationNames) -> str:
    pascal = names.pascal
    env_prefix_value = names.env_prefix
    route_prefix = names.route_prefix
    port = names.port
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        from dataclasses import dataclass
        from typing import ClassVar

        from intergrax.applications._shared.settings_loader import (
            ApplicationSettingsEnvHost,
            EnvReader,
        )
        from intergrax.applications.contracts.settings import IntergraxApplicationSettingsBase


        @dataclass(frozen=True, kw_only=True)
        class {pascal}ApplicationSettings(ApplicationSettingsEnvHost, IntergraxApplicationSettingsBase):
            """Environment for {names.pkg} (scaffolded lab profile)."""

            env_prefix: ClassVar[str] = "{env_prefix_value}"
            route_prefix: str = "{route_prefix}"
            backend_port: int = {port}

            # ------------------------------------------------------------------
            # Application-specific settings
            # Add your own env-backed fields here.
            # ------------------------------------------------------------------

            @classmethod
            def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
                return {{}}
        '''
    )


def _wiring_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    builders_const = names.builders_const
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Development registry bootstrap for {pkg} (explicit non-production path)."""

        from __future__ import annotations

        from intergrax.applications._shared.environment_wiring import wire_application_environment
        from intergrax.applications._shared.wiring import build_manifest_development_registry
        from intergrax.runtime.registry.agent_registry import AgentRegistry
        from {pkg}.host.agent_builders import {builders_const}
        from {pkg}.host.environment_profile import build_{short}_environment_profile
        from {pkg}.host.settings import {pascal}ApplicationSettings
        from {pkg}.manifest import build_{short}_manifest


        def build_{short}_development_registry(
            *,
            settings: {pascal}ApplicationSettings | None = None,
        ) -> AgentRegistry:
            """Assemble a mutable development registry from manifest bindings.

            This is the explicit lab/development bootstrap only. Production hosts must
            consume ``MaterializedRegistryProjection`` via ``build_harness_host_runtime``.
            """
            settings = settings or {pascal}ApplicationSettings.from_env()
            manifest = build_{short}_manifest()
            env = manifest.environment or build_{short}_environment_profile(settings)
            if manifest.environment is None:
                manifest = manifest.model_copy(update={{"environment": env}})
            env_wiring = wire_application_environment(manifest, env, settings=settings)
            return build_manifest_development_registry(
                manifest,
                env_wiring.build_context,
                builders={builders_const},
            )
        '''
    )


def _environment_profile_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Tier-3 environment profile for {pkg} (Phase H-APP.5.5)."""

        from __future__ import annotations

        from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
        from {pkg}.host.settings import {names.pascal}ApplicationSettings


        def build_{short}_environment_profile(
            settings: {names.pascal}ApplicationSettings,
        ) -> ApplicationEnvironmentProfile:
            return ApplicationEnvironmentProfile.lab_defaults(profile_id="{short}.scaffold")
        '''
    )


def _tool_wiring_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    local_block = tool_wiring_local_extension_block(names)
    header = dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Tool catalog wiring for {pkg} (Phase O.8)."""

        from __future__ import annotations

        from intergrax.applications._shared.tool_wiring import ApplicationToolWiring, build_application_tool_wiring
        from intergrax.core.plugins import PluginQualificationResult
        from intergrax.integrations.registry.profile import IntegrationProfile
        from intergrax.tools.registry.profile import ToolProfile
        '''
    ).strip()
    footer = dedent(
        f'''\
        def wire_{short}_tools(
            *,
            integration_profile: IntegrationProfile | None = None,
            local_prefix_echo_qualification: PluginQualificationResult,
        ) -> ApplicationToolWiring:
            register_{short}_local_tool_extensions(
                local_prefix_echo_qualification=local_prefix_echo_qualification,
            )
            profile = ToolProfile(
                enabled=[
                    "rag.retrieve",
                    "websearch.query",
                    "websearch.read_url",
                    "sandbox.exec",
                    "local_prefix_echo.ping",
                ],
            )
            return build_application_tool_wiring(
                profile,
                integration_profile=integration_profile,
                extras={{"echo_prefix": "{short}"}},
            )
        '''
    ).strip()
    return f"{header}\n\n{local_block}\n\n{footer}\n"


def _integration_wiring_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Integration composition for {pkg} (lab profile)."""

        from __future__ import annotations

        from dataclasses import dataclass
        from pathlib import Path
        from typing import Optional

        from intergrax.integrations.contracts.base import IntegrationCategory
        from intergrax.runtime.persistence.sqlite_composition import (
            SQLiteRuntimePersistenceBundle,
            create_sqlite_runtime_persistence,
        )
        from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
        from intergrax.integrations.registry.profile import IntegrationProfile
        from intergrax.runtime.events.persistence_contract import RuntimeEventPersistence
        from intergrax.runtime.interactions.adapter_contract import InteractionAdapter
        from intergrax.runtime.interactions.factory import (
            InteractionSurface,
            create_interaction_adapter,
            resolve_interaction_settings,
        )
        from intergrax.runtime.long_running.persistence_contract import TaskCheckpointPersistence
        from intergrax.applications._shared.notification_wiring import (
            create_resilient_notification_adapter,
            open_host_delivery_ledger,
        )
        from intergrax.runtime.notifications.deliveries.delivery_ledger_protocol import DeliveryLedger
        from intergrax.runtime.notifications.adapter_contract import NotificationAdapter
        from intergrax.runtime.execution.run_trace_store_factories import create_in_memory_run_trace_store
        from intergrax.contracts.run_trace_store import RunTraceWriter
        from {pkg}.host.settings import {pascal}ApplicationSettings


        @dataclass(frozen=True)
        class {pascal}IntegrationWiring:
            profile: IntegrationProfile
            sqlite_bundle: SQLiteRuntimePersistenceBundle
            trace_store: RunTraceWriter
            runtime_event_store: RuntimeEventPersistence | None
            checkpoint_store: TaskCheckpointPersistence
            notification_adapter: NotificationAdapter
            interaction_adapter: InteractionAdapter
            trace_db_path: Path | None
            runtime_events_db_path: Path | None
            experiments_db_path: Path | None
            checkpoints_db_path: Path | None
            delivery_ledger: DeliveryLedger | None


        def _sqlite_config_overrides(
            *,
            db_path: Path | None,
            experiments_db_path: Path | None,
            runtime_events_db_path: Path | None,
            checkpoints_db_path: Path | None,
        ) -> dict[str, Path]:
            overrides: dict[str, Path] = {{}}
            if db_path is not None:
                overrides["trace_db"] = db_path
            if experiments_db_path is not None:
                overrides["experiments_db"] = experiments_db_path
            if runtime_events_db_path is not None:
                overrides["runtime_events_db"] = runtime_events_db_path
            if checkpoints_db_path is not None:
                overrides["task_checkpoints_db"] = checkpoints_db_path
            return overrides


        def create_{short}_interaction_adapter(
            settings: {pascal}ApplicationSettings,
        ) -> InteractionAdapter:
            surface = settings.interaction_surface.strip().lower()
            return create_interaction_adapter(
                resolve_interaction_settings(surface=surface or InteractionSurface.AUTO.value)
            )


        def wire_{short}_integrations(
            *,
            settings: {pascal}ApplicationSettings,
            db_path: Path | None = None,
            experiments_db_path: Path | None = None,
            runtime_events_db_path: Path | None = None,
            checkpoints_db_path: Path | None = None,
        ) -> {pascal}IntegrationWiring:
            bootstrap_application_integration_catalog(integration_preset="full")
            sqlite_overrides = _sqlite_config_overrides(
                db_path=db_path,
                experiments_db_path=experiments_db_path,
                runtime_events_db_path=runtime_events_db_path,
                checkpoints_db_path=checkpoints_db_path,
            )
            profile = IntegrationProfile.lab()
            if sqlite_overrides:
                profile = profile.model_copy(
                    update={{"options": {{"sqlite": dict(sqlite_overrides)}}}}
                )
            sqlite_bundle = create_sqlite_runtime_persistence(**sqlite_overrides)
            if db_path is None:
                trace_store: RunTraceWriter = create_in_memory_run_trace_store()
                trace_db_path = None
            else:
                trace_store = sqlite_bundle.trace_store  # type: ignore[assignment]
                trace_db_path = db_path
            runtime_event_store = (
                sqlite_bundle.runtime_event_store if runtime_events_db_path is not None else None
            )
            delivery_ledger = open_host_delivery_ledger(
                db_path=db_path,
                checkpoints_db_path=checkpoints_db_path,
            )
            notification_adapter = create_resilient_notification_adapter(
                profile,
                delivery_ledger=delivery_ledger,
            )
            interaction_adapter = create_{short}_interaction_adapter(settings)
            return {pascal}IntegrationWiring(
                profile=profile,
                sqlite_bundle=sqlite_bundle,
                trace_store=trace_store,
                runtime_event_store=runtime_event_store,  # type: ignore[arg-type]
                checkpoint_store=sqlite_bundle.task_checkpoint_store,  # type: ignore[arg-type]
                notification_adapter=notification_adapter,  # type: ignore[arg-type]
                interaction_adapter=interaction_adapter,
                trace_db_path=trace_db_path,
                runtime_events_db_path=runtime_events_db_path,
                experiments_db_path=experiments_db_path or sqlite_bundle.paths.experiments,
                checkpoints_db_path=checkpoints_db_path or sqlite_bundle.paths.task_checkpoints,
                delivery_ledger=delivery_ledger,
            )
        '''
    )


def _factory_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    title = f"Intergrax {names.display} Lab Application"
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Assemble lab routes + debug API for {pkg}."""

        from __future__ import annotations

        from pathlib import Path
        from typing import Optional

        from fastapi import FastAPI

        from intergrax.debug.hitl_service import DebugHitlResumeService
        from intergrax.debug.store import open_default_task_checkpoint_persistence
        from intergrax.applications._shared.harness_host_auxiliary_wiring import (
            bootstrap_harness_host_platform,
            create_harness_host_debug_app,
            wire_harness_host_interaction_intake,
            wire_harness_host_long_running_scheduler,
        )
        from intergrax.runtime.interactions.router import create_interaction_intake_router
        from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
        from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
        from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
        from intergrax.runtime.registry.agent_registry import AgentRegistry
        from intergrax.applications._shared.task_control_wiring import (
            build_reliability_task_enricher,
            wire_harness_task_control,
        )
        from {pkg}.host.settings import {pascal}ApplicationSettings
        from {pkg}.host.environment_profile import build_{short}_environment_profile
        from {pkg}.manifest import build_{short}_manifest
        from intergrax.applications._shared.workspace_cleanup_wiring import (
            apply_factory_lifespans,
            build_factory_lifespans,
        )
        from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
        from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity
        from {pkg}.serving.fastapi_router import mount_{short}_routes


        @releases_resources_on_startup_failure
        def create_{short}_application(
            *,
            settings: Optional[{pascal}ApplicationSettings] = None,
            db_path: Path | None = None,
            experiments_db_path: Path | None = None,
            runtime_events_db_path: Path | None = None,
            checkpoints_db_path: Path | None = None,
            registry: Optional[AgentRegistry] = None,
        ) -> FastAPI:
            settings = settings or {pascal}ApplicationSettings.from_env()
            manifest = build_{short}_manifest()
            env = manifest.environment or build_{short}_environment_profile(settings)
            checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
            runtime = build_harness_host_runtime(
                manifest,
                env,
                settings=settings,
                trace_db_path=db_path,
                runtime_events_db_path=runtime_events_db_path,
                use_in_memory_trace=db_path is None,
                checkpoint_store=checkpoint_store,
                human_decision_store=create_sqlite_human_decision_store(
                    data_dir=checkpoints_db_path.parent if checkpoints_db_path is not None else None,
                ),
            )
            host_execution = runtime.execution
            resolved_registry = registry or runtime.registry
            platform = bootstrap_harness_host_platform(runtime)
            task_enricher = build_reliability_task_enricher(env)
            scheduler_wiring = wire_harness_host_long_running_scheduler(
                runtime,
                checkpoint_store=checkpoint_store,
                host_execution=host_execution,
                task_enricher=task_enricher,
                notification_adapter=None,
                poll_interval_seconds=settings.scheduler_poll_seconds,
                enabled=settings.include_scheduler,
            )
            interaction_service = wire_harness_host_interaction_intake(
                runtime,
                host_execution=host_execution,
                interaction_surface=settings.interaction_surface,
                task_enricher=task_enricher,
            )
            hitl_service = DebugHitlResumeService(
                host_execution=host_execution,
                checkpoint_store=checkpoint_store,
            )
            app = create_harness_host_debug_app(
                runtime,
                registry=resolved_registry,
                experiments_db_path=experiments_db_path,
                checkpoints_db_path=checkpoints_db_path,
                checkpoint_store=checkpoint_store,
                interaction_service=interaction_service,
                hitl_service=hitl_service,
            )
            app.title = "{title}"
            mount_{short}_routes(
                app,
                host_execution=host_execution,
                registry=runtime.registry,
                require_authenticated_principal=bind_fail_closed_harness_identity(app, env),
                prefix=settings.route_prefix,
            )
            if settings.include_task_control:
                wire_harness_task_control(
                    app,
                    enabled=True,
                    host_execution=host_execution,
                    env=env,
                    checkpoint_store=checkpoint_store,
                    task_route_prefix=settings.task_control_route_prefix,
                    task_enricher=task_enricher,
                    runtime=runtime,
                )
            if settings.include_interaction_routes:
                app.include_router(
                    create_interaction_intake_router(
                        interaction_service,
                        execute_default=True,
                    ),
                    prefix=settings.interaction_route_prefix,
                )
            scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
            if settings.include_mcp:
                from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

                couple_fastapi_with_mcp = load_mcp_coupling()
                from intergrax.applications._shared.identity_wiring import (
                    resolve_mcp_composition_harness_auth,
                )
                from intergrax.applications._shared.wiring_posture import wiring_fails_closed
                from {pkg}.mcp.server import build_{short}_mcp_server

                tool_registry = runtime.env_wiring.tool_wiring.registry
                mcp = build_{short}_mcp_server(
                    host_execution=host_execution,
                    registry=runtime.registry,
                    route_prefix=settings.route_prefix,
                    tool_registry=tool_registry,
                    fails_closed=wiring_fails_closed(env),
                    harness_auth=resolve_mcp_composition_harness_auth(
                        env.identity_profile,
                        integration_profile=env.integration_profile,
                    ),
                )
                extra_lifespans = build_factory_lifespans(
                    runtime,
                    schedulers=[scheduler] if scheduler else None,
                )
                app = couple_fastapi_with_mcp(
                    app,
                    mcp,
                    mount_path=settings.mcp_mount_path,
                    extra_lifespans=extra_lifespans,
                )
            else:
                apply_factory_lifespans(app, runtime, schedulers=[scheduler] if scheduler else None)
            attach_plugin_shutdown(app, platform.shutdown_callbacks)
            return app
        '''
    )


def _factory_minimal_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    title = f"Intergrax {names.display} (minimal)"
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Minimal harness host for {pkg} (Phase DX-3.1 — no MCP/debug scheduler)."""

        from __future__ import annotations

        from typing import Optional

        from fastapi import FastAPI

        from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
        from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
        from intergrax.applications.harness.lab_fastapi import create_lab_fastapi_from_runtime
        from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
        from intergrax.runtime.registry.agent_registry import AgentRegistry
        from {pkg}.host.agent_builders import {names.builders_const}
        from {pkg}.host.settings import {pascal}ApplicationSettings
        from {pkg}.host.environment_profile import build_{short}_environment_profile
        from {pkg}.manifest import build_{short}_manifest


        @releases_resources_on_startup_failure
        def create_{short}_application(
            *,
            settings: Optional[{pascal}ApplicationSettings] = None,
            registry: Optional[AgentRegistry] = None,
        ) -> FastAPI:
            settings = settings or {pascal}ApplicationSettings.from_env()
            manifest = build_{short}_manifest()
            env = manifest.environment or build_{short}_environment_profile(settings)
            runtime = build_harness_host_runtime(
                manifest,
                env,
                settings=settings,
                registry=registry,
                builders={names.builders_const},
                use_in_memory_trace=True,
                human_decision_store=create_sqlite_human_decision_store(),
            )
            app = create_lab_fastapi_from_runtime(
                runtime,
                route_prefix=settings.route_prefix,
            )
            app.title = "{title}"
            return app
        '''
    )


def _main_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    env_prefix_value = names.env_prefix
    port = names.port
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        import os

        from dotenv import load_dotenv

        from {pkg}.host.factory import create_{short}_application

        load_dotenv()

        app = create_{short}_application()


        def run() -> None:
            import uvicorn

            host = os.environ.get("{env_prefix_value}BACKEND_HOST", "127.0.0.1")
            port = int(os.environ.get("{env_prefix_value}BACKEND_PORT", "{port}"))
            uvicorn.run(
                "{pkg}.host.main:app",
                host=host,
                port=port,
                reload=os.environ.get("{env_prefix_value}BACKEND_RELOAD", "").lower()
                in {{"1", "true", "yes"}},
            )


        if __name__ == "__main__":
            run()
        '''
    )


def _serving_router_py(names: ScaffoldApplicationNames) -> str:
    from intergrax.scaffold.canonical_host_templates import (
        render_canonical_lab_serving_router_py,
    )

    return render_canonical_lab_serving_router_py(names)


def _mcp_server_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    from intergrax.scaffold.canonical_host_templates import (
        render_canonical_mcp_server_py,
    )

    return render_canonical_mcp_server_py(names, specs)


def _env_example(env_prefix: str, route_prefix: str, port: int, specs: list[ScaffoldAgentSpec]) -> str:
    caps = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    return render_application_env_example(
        env_prefix=env_prefix,
        route_prefix=route_prefix,
        port=port,
        profile="lab",
        example_capability=caps,
    )


def _agent_dirs(specs: list[ScaffoldAgentSpec]) -> list[str]:
    return sorted({s.slug for s in specs})


def _readme(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    display = names.display
    env_prefix_value = names.env_prefix
    route_prefix = names.route_prefix
    port = names.port
    cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    agents_list = ", ".join(s.class_name for s in specs)
    return dedent(
        f'''\
        # {display} Application (Tier-3)

        Scaffolded lab-profile application — debug API + ``POST {route_prefix}/run``.

        **Architecture:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md) · **ADRs:** [`docs/adr/README.md`](docs/adr/README.md)

        **Configuration:** [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) · **Build & deploy:** [`docs/BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md)

        ## Three-command quickstart

        From **repository root**:

        ```bash
        uv run pytest applications/{pkg}/tests -q
        cp applications/{pkg}/.env.example applications/{pkg}/.env
        uv run uvicorn {pkg}.host.main:app --host 127.0.0.1 --port {port}
        applications/{pkg}/docker/build-docker.sh
        # Windows: applications\\{pkg}\\docker\\build-docker.bat
        ```

        ## Agents

        {agents_list}

        ## Start

        ```bash
        cp applications/{pkg}/.env.example applications/{pkg}/.env
        uv run uvicorn {pkg}.host.main:app --host 127.0.0.1 --port {port}
        ```

        ## Run

        ```bash
        curl -s http://127.0.0.1:{port}{route_prefix}/agents
        curl -s -X POST http://127.0.0.1:{port}{route_prefix}/run \\
          -H "Content-Type: application/json" \\
          -d '{{"tenant_id":"local-dev","message":"hello","capability":"{cap}"}}'
        ```

        ## MCP (FastMCP)

        FastMCP is mounted on the **same** uvicorn process as FastAPI (default ``/mcp``).
        Tools: ``list_agents``, ``run_agent`` — same Nexus loop as HTTP.

        Configure via ``{env_prefix_value}INCLUDE_MCP`` and ``{env_prefix_value}MCP_MOUNT_PATH``.

        ## Docs

        - Engine: `intergrax/applications/USAGE.md`
        - Layout: `applications/USAGE.md`
        - Agent + app: `python -m intergrax.scaffold new-stack <slug> --profile lab`
        '''  # noqa: E501 - generated markdown, long lines are part of the emitted text
    )


def _smoke_test(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    short = names.short
    route_prefix = names.route_prefix
    cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        import pytest
        from fastapi.testclient import TestClient

        from {pkg}.host.factory import create_{short}_application

        pytestmark = [pytest.mark.unit]

        _PREFIX = "{route_prefix}"


        def test_{short}_application_lists_agents():
            client = TestClient(create_{short}_application())
            response = client.get(f"{{_PREFIX}}/agents")
            assert response.status_code == 200
            payload = response.json()
            assert "agents" in payload
            assert len(payload["agents"]) >= 1


        def test_{short}_application_run_echo():
            client = TestClient(create_{short}_application())
            response = client.post(
                f"{{_PREFIX}}/run",
                json={{"tenant_id": "local-dev", "message": "hello", "capability": "{cap}"}},
            )
            assert response.status_code == 200
            body = response.json()
            assert body.get("state") == "completed"
        '''
    )


def _create_lab_application(
    *,
    names: ScaffoldApplicationNames,
    specs: list[ScaffoldAgentSpec],
    target: Path,
    profile: str,
    force: bool,
    full_scaffold: bool = False,
    minimal: bool = False,
) -> None:
    agent_dirs = _agent_dirs(specs)
    cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    health_path = f"{names.route_prefix}/agents"

    _write(target / "__init__.py", "", force=force)
    _write(target / "manifest.py", _manifest_py(names, specs), force=force)
    _write(target / "README.md", _readme(names, specs), force=force)
    _write(
        target / "pyproject.toml",
        render_application_pyproject(
            pkg=names.pkg,
            display=names.display,
            platform_extras=platform_extras_for_profile(profile, minimal=minimal),
            agent_dirs=agent_dirs,
        ),
        force=force,
    )
    from intergrax.scaffold.workspace_members import ensure_workspace_member

    ensure_workspace_member(target.parent.parent, f"applications/{names.pkg}")
    docs_dir = target / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    _write(
        docs_dir / "ARCHITECTURE.md",
        render_application_architecture_doc(
            names=names,
            specs=specs,
            profile=profile,
            minimal=minimal,
        ),
        force=force,
    )
    _write(
        docs_dir / "IMPLEMENTATION_PLAN.md",
        render_application_implementation_plan(
            names=names,
            specs=specs,
            profile=profile,
            minimal=minimal,
        ),
        force=force,
    )
    _write(
        docs_dir / "CONFIGURATION.md",
        render_application_configuration_doc(names=names, profile=profile),
        force=force,
    )
    write_sample_docs_scaffold(target, force=force)
    write_application_journal_scaffold(target, force=force)
    _write(
        target / ".env.example",
        _env_example(names.env_prefix, names.route_prefix, names.port, specs),
        force=force,
    )

    _write(target / "host" / "__init__.py", "", force=force)
    _write(target / "host" / "settings.py", _settings_py(names), force=force)
    _write(
        target / "host" / "agent_builders.py",
        _agent_builders_py(names, specs),
        force=force,
    )
    _write(target / "host" / "wiring.py", _wiring_py(names), force=force)
    _write(
        target / "host" / "environment_profile.py",
        _environment_profile_py(names),
        force=force,
    )
    _write(target / "host" / "policy" / "rules" / ".gitkeep", "", force=force)
    _write(target / "extensions" / "__init__.py", "", force=force)
    _write(target / "extensions" / "README.md", extensions_readme(names), force=force)
    _write(
        target / "extensions" / "local_prefix_echo_plugin.py",
        local_prefix_echo_plugin_py(names),
        force=force,
    )
    if full_scaffold:
        _write(
            target / "host" / "integration_wiring.py",
            _integration_wiring_py(names),
            force=force,
        )
        _write(target / "host" / "tool_wiring.py", _tool_wiring_py(names), force=force)
    factory_src = _factory_minimal_py if minimal else _factory_py
    _write(target / "host" / "factory.py", factory_src(names), force=force)
    _write(target / "host" / "main.py", _main_py(names), force=force)

    if not minimal:
        _write(target / "serving" / "__init__.py", "", force=force)
        _write(
            target / "serving" / "fastapi_router.py",
            _serving_router_py(names),
            force=force,
        )
        _write(target / "mcp" / "__init__.py", "", force=force)
        _write(target / "mcp" / "server.py", _mcp_server_py(names, specs), force=force)

    _write(target / names.tests_pkg / "__init__.py", "", force=force)
    _write(
        target / names.tests_pkg / "host" / f"test_{names.short}_host_smoke.py",
        _smoke_test(names, specs),
        force=force,
    )
    _write(target / names.tests_pkg / "host" / "__init__.py", "", force=force)

    if not minimal:
        write_application_docker(
            target,
            pkg=names.pkg,
            short=names.short,
            port=names.port,
            env_prefix=names.env_prefix,
            agent_dirs=agent_dirs,
            health_path=health_path,
            factory_import=f"from {names.pkg}.host.factory import create_{names.short}_application",
            factory_call=f"create_{names.short}_application()",
            route_prefix=names.route_prefix,
            force=force,
        )

        _write(
            docs_dir / "BUILD_AND_DEPLOY.md",
            render_build_deploy_doc(
                pkg=names.pkg,
                short=names.short,
                port=names.port,
                env_prefix=names.env_prefix,
                route_prefix=names.route_prefix,
                profile=profile,
                agent_dirs=agent_dirs,
                example_capability=cap,
                health_path=health_path,
                tests_pkg=names.tests_pkg,
                display=names.display,
            ),
            force=force,
        )
    write_application_adr_scaffold(
        app_dir=target,
        pkg=names.pkg,
        short=names.short,
        display=names.display,
        force=force,
    )
    write_application_tracing_scaffold(
        target=target,
        pkg=names.pkg,
        short=names.short,
        force=force,
    )
    write_application_signal_scaffold(
        target=target,
        pkg=names.pkg,
        short=names.short,
        force=force,
    )
    resolve_scaffold_package_writer()(target, names, specs, profile, force=force)


def _create_product_application(
    *,
    names: ScaffoldApplicationNames,
    specs: list[ScaffoldAgentSpec],
    target: Path,
    profile: str,
    force: bool,
) -> None:
    from intergrax.scaffold import new_application_product as product_tpl

    agent_dirs = _agent_dirs(specs)
    cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    health_path = "/health"

    _write(target / "__init__.py", "", force=force)
    _write(target / "manifest.py", product_tpl.manifest_py(names, specs), force=force)
    _write(target / "README.md", product_tpl.readme(names, specs), force=force)
    _write(
        target / "pyproject.toml",
        render_application_pyproject(
            pkg=names.pkg,
            display=names.display,
            platform_extras=platform_extras_for_profile(profile),
            agent_dirs=agent_dirs,
        ),
        force=force,
    )
    from intergrax.scaffold.workspace_members import ensure_workspace_member

    ensure_workspace_member(target.parent.parent, f"applications/{names.pkg}")
    docs_dir = target / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    _write(
        docs_dir / "ARCHITECTURE.md",
        render_application_architecture_doc(
            names=names,
            specs=specs,
            profile=profile,
        ),
        force=force,
    )
    _write(
        docs_dir / "IMPLEMENTATION_PLAN.md",
        render_application_implementation_plan(
            names=names,
            specs=specs,
            profile=profile,
        ),
        force=force,
    )
    _write(
        docs_dir / "CONFIGURATION.md",
        render_application_configuration_doc(names=names, profile=profile),
        force=force,
    )
    write_sample_docs_scaffold(target, force=force)
    write_application_journal_scaffold(target, force=force)
    _write(
        target / ".env.example",
        render_application_env_example(
            env_prefix=names.env_prefix,
            route_prefix=names.route_prefix,
            port=names.port,
            profile=profile,
            example_capability=cap,
        ),
        force=force,
    )

    _write(target / "host" / "__init__.py", "", force=force)
    product_wiring = target / "host" / "wiring.py"
    if product_wiring.is_file():
        product_wiring.unlink()
    _write(target / "host" / "settings.py", product_tpl.settings_py(names), force=force)
    _write(
        target / "host" / "agent_builders.py",
        product_tpl.agent_builders_py(names, specs),
        force=force,
    )
    _write(
        target / "host" / "agent_factories.py",
        product_tpl.agent_factories_py(names, specs),
        force=force,
    )
    _write(
        target / "host" / "environment_profile.py",
        product_tpl.environment_profile_py(names),
        force=force,
    )
    _write(
        target / "host" / "host_runtime_composition.py",
        product_tpl.host_runtime_composition_py(names),
        force=force,
    )
    _write(
        target / "host" / "orchestration_decision_requirement_policy.py",
        product_tpl.orchestration_decision_requirement_policy_py(names),
        force=force,
    )
    _write(target / "host" / "policy" / "rules" / ".gitkeep", "", force=force)
    _write(target / "extensions" / "__init__.py", "", force=force)
    _write(target / "extensions" / "README.md", extensions_readme(names), force=force)
    _write(
        target / "extensions" / "local_prefix_echo_plugin.py",
        local_prefix_echo_plugin_py(names),
        force=force,
    )
    _write(
        target / "host" / "integration_wiring.py",
        product_tpl.integration_wiring_py(names),
        force=force,
    )
    _write(
        target / "host" / "tool_wiring.py",
        product_tpl.tool_wiring_py(names),
        force=force,
    )
    _write(target / "host" / "factory.py", product_tpl.factory_py(names), force=force)
    _write(target / "host" / "main.py", product_tpl.main_py(names), force=force)

    _write(target / "serving" / "__init__.py", "", force=force)
    _write(target / "serving" / "schemas.py", product_tpl.schemas_py(names), force=force)
    _write(
        target / "serving" / "fastapi_router.py",
        product_tpl.serving_router_py(names, specs),
        force=force,
    )

    _write(target / "mcp" / "__init__.py", "", force=force)
    _write(
        target / "mcp" / "server.py",
        product_tpl.mcp_server_py(names, specs),
        force=force,
    )

    _write(target / names.tests_pkg / "__init__.py", "", force=force)
    _write(
        target / names.tests_pkg / "host" / f"test_{names.short}_host_smoke.py",
        product_tpl.smoke_test(names, specs),
        force=force,
    )
    _write(target / names.tests_pkg / "host" / "__init__.py", "", force=force)

    write_application_docker(
        target,
        pkg=names.pkg,
        short=names.short,
        port=names.port,
        env_prefix=names.env_prefix,
        agent_dirs=agent_dirs,
        health_path=health_path,
        factory_import=f"from {names.pkg}.host.factory import create_{names.short}_backend_app",
        factory_call=f"create_{names.short}_backend_app()",
        route_prefix=names.route_prefix,
        force=force,
    )

    _write(
        docs_dir / "BUILD_AND_DEPLOY.md",
        render_build_deploy_doc(
            pkg=names.pkg,
            short=names.short,
            port=names.port,
            env_prefix=names.env_prefix,
            route_prefix=names.route_prefix,
            profile=profile,
            agent_dirs=agent_dirs,
            example_capability=cap,
            health_path=health_path,
            tests_pkg=names.tests_pkg,
            display=names.display,
        ),
        force=force,
    )
    write_application_adr_scaffold(
        app_dir=target,
        pkg=names.pkg,
        short=names.short,
        display=names.display,
        force=force,
    )
    write_application_tracing_scaffold(
        target=target,
        pkg=names.pkg,
        short=names.short,
        force=force,
    )
    write_application_signal_scaffold(
        target=target,
        pkg=names.pkg,
        short=names.short,
        force=force,
    )
    resolve_scaffold_package_writer()(target, names, specs, profile, force=force)


def create_application(
    *,
    name: str,
    agents: list[str],
    profile: str,
    root: Path,
    route_prefix: str | None = None,
    port: int = 8091,
    force: bool = False,
    full_scaffold: bool = False,
    minimal: bool = False,
) -> Path:
    if profile not in _PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}; choose: {', '.join(_PROFILES)}")

    names = ScaffoldApplicationNames.resolve(
        name,
        route_prefix=route_prefix,
        port=port,
    )
    specs = resolve_agent_specs(agents)

    target = root / "applications" / names.pkg
    if target.exists() and not force:
        raise FileExistsError(f"Application directory already exists: {target}")

    if profile == "lab":
        _create_lab_application(
            names=names,
            specs=specs,
            target=target,
            profile=profile,
            force=force,
            full_scaffold=full_scaffold,
            minimal=minimal,
        )
    else:
        _create_product_application(
            names=names,
            specs=specs,
            target=target,
            profile=profile,
            force=force,
        )

    # When scaffolding into a real monorepo, register the application project.
    from intergrax.scaffold.workspace_members import ensure_workspace_member

    ensure_workspace_member(root, f"applications/{names.pkg}")
    return target


def register_parser(sub: argparse._SubParsersAction) -> None:
    parser = sub.add_parser(
        "new-application",
        help="Create applications/<name>_application/ (lab or product profile, Tier-3)",
    )
    parser.add_argument("name", help="Application name (e.g. my_lab → my_lab_application)")
    parser.add_argument(
        "--agents",
        default="echo",
        help="Comma-separated agent slugs (echo, research, signoff_probe, or your agent slug)",
    )
    parser.add_argument(
        "--profile",
        choices=_PROFILES,
        default="lab",
        help="Application profile: lab (debug API) or product (FastAPI Core host)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Default HTTP port (lab default 8091, product default 8000)",
    )
    parser.add_argument(
        "--prefix",
        dest="route_prefix",
        default=None,
        help="HTTP route prefix (default: /v1/<short_id>)",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root (default: cwd)",
    )
    parser.add_argument("--force", action="store_true", help="Overwrite if exists")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Emit legacy integration_wiring.py and tool_wiring.py (advanced hosts only)",
    )
    parser.add_argument(
        "--minimal",
        action="store_true",
        help="Lab profile only: skip Docker/MCP/deploy doc; use minimal harness factory",
    )


def _default_port(profile: str, port: int | None) -> int:
    if port is not None:
        return port
    return 8000 if profile == "product" else 8091


def run_new_application(args: argparse.Namespace) -> int:
    agent_list = [a.strip() for a in args.agents.split(",") if a.strip()]
    port = _default_port(args.profile, args.port)
    try:
        path = create_application(
            name=args.name,
            agents=agent_list,
            profile=args.profile,
            root=args.root.resolve(),
            route_prefix=args.route_prefix,
            port=port,
            force=args.force,
            full_scaffold=bool(args.full),
            minimal=bool(args.minimal),
        )
    except (ValueError, FileExistsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    names = ScaffoldApplicationNames.resolve(
        args.name,
        route_prefix=args.route_prefix,
        port=port,
    )
    mode = "minimal" if args.minimal else args.profile
    print(f"Created Tier-3 application at {path}  (profile={mode})")
    print(f"  Package: {names.pkg}  (app_id={names.short!r}, env={names.env_prefix})")
    print(f"  Start:  uv run uvicorn {names.pkg}.host.main:app --host 127.0.0.1 --port {names.port}")
    print(f"  Test:   uv run pytest {path / names.tests_pkg} -q")
    if args.profile == "product":
        print(f"  Health: GET http://127.0.0.1:{names.port}/health")
    print(f"  Agents: GET http://127.0.0.1:{names.port}{names.route_prefix}/agents")
    print(f"  Run:    POST http://127.0.0.1:{names.port}{names.route_prefix}/run")
    print(f"  MCP:    http://127.0.0.1:{names.port}/mcp  (FastMCP, coupled to FastAPI)")
    print(f"  Docker: applications/{names.pkg}/docker/build-docker.sh")
    print(f"          applications\\{names.pkg}\\docker\\build-docker.bat  (Windows)")
    print(f"  Deploy: applications/{names.pkg}/docs/BUILD_AND_DEPLOY.md")
    print("  Docs:   intergrax/applications/USAGE.md · applications/USAGE.md")
    return 0

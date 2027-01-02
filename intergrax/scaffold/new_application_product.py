# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Tier-3 application scaffold templates — product profile (Phase N.4)."""

from __future__ import annotations

from textwrap import dedent

from intergrax.scaffold.agent_catalog import ScaffoldAgentSpec
from intergrax.scaffold.application_configuration_doc import render_application_env_example
from intergrax.scaffold.application_names import ScaffoldApplicationNames


def manifest_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    short = names.short
    route_prefix = names.route_prefix
    env_prefix_value = names.env_prefix
    agent_imports = "\n".join(f"from {s.module} import {s.class_name}" for s in specs)
    factory_imports = "\n".join(
        f"from {pkg}.host.agent_factories import build_{short}_{s.slug}_from_context" for s in specs
    )
    mounts = []
    for i, s in enumerate(specs):
        caps = ", ".join(repr(c) for c in s.capabilities)
        cap_arg = f", capabilities=[{caps}]" if s.capabilities else ""
        default_arg = ", default=True" if i == 0 else ""
        mounts.append(
            f"        AgentBinding.mount("
            f"{s.class_name}, "
            f'contract_id="{s.contract_id}", '
            f"factory=build_{short}_{s.slug}_from_context"
            f"{cap_arg}{default_arg}),"
        )
    mounts_block = "\n".join(mounts)
    first_cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    body = dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Declarative agent roster for {pkg} (product profile)."""

        from __future__ import annotations

        from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest
        from intergrax.integrations.registry.profile import IntegrationProfile
        # __AGENT_IMPORTS__
        # __FACTORY_IMPORTS__

        def _resolve_integration_profile() -> IntegrationProfile:
            import json
            import os

            raw = os.environ.get("INTERGRAX_INTEGRATION_PROFILE_JSON", "").strip()
            if raw:
                return IntegrationProfile.model_validate_json(raw)
            return IntegrationProfile.legal_product()


        def build_{short}_manifest() -> ApplicationManifest:
            return ApplicationManifest.product(
                app_id="{short}",
                name="{names.display} API",
                route_prefix="{route_prefix}",
                env_prefix="{env_prefix_value}",
                default_capability="{first_cap}",
                integration_profile=_resolve_integration_profile(),
                agents=[
        {mounts_block}
                ],
                description="Scaffolded Tier-3 product host (Phase N.4)",
            )


        APPLICATION_MANIFEST = build_{short}_manifest()
        '''
    )
    return body.replace("# __AGENT_IMPORTS__", agent_imports).replace("# __FACTORY_IMPORTS__", factory_imports)


def settings_py(names: ScaffoldApplicationNames) -> str:
    pascal = names.pascal
    pkg = names.pkg
    env_prefix_value = names.env_prefix
    route_prefix = names.route_prefix
    port = names.port
    short = names.short
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        import json
        import os
        from dataclasses import dataclass, field
        from typing import ClassVar, FrozenSet, Literal, Mapping, Optional

        from intergrax.applications._shared.settings_loader import (
            ApplicationSettingsEnvHost,
            EnvReader,
        )
        from intergrax.applications.contracts.settings import IntergraxApplicationSettingsBase
        from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
        from intergrax.fastapi_core.config import ApiEnvironment

        {pascal}IdentitySource = Literal["body_or_context", "context_only"]


        def _parse_api_key_map(raw: Optional[str]) -> Mapping[str, ApiKeyIdentity]:
            if not raw or not raw.strip():
                return {{}}
            data = json.loads(raw)
            if not isinstance(data, dict):
                raise ValueError("{env_prefix_value}BACKEND_API_KEYS_JSON must be a JSON object.")
            out: dict[str, ApiKeyIdentity] = {{}}
            for key, val in data.items():
                if not isinstance(val, dict):
                    raise ValueError(f"Identity for key {{key!r}} must be an object.")
                tenant = val.get("tenant_id")
                if not tenant or not isinstance(tenant, str):
                    raise ValueError(f"tenant_id required for API key {{key!r}}.")
                user_id = val.get("user_id")
                scopes = val.get("scopes", ("*",))
                if isinstance(scopes, list):
                    scopes = tuple(str(s) for s in scopes)
                elif isinstance(scopes, tuple):
                    scopes = tuple(str(s) for s in scopes)
                else:
                    scopes = ("*",)
                out[str(key)] = ApiKeyIdentity(
                    tenant_id=str(tenant),
                    user_id=str(user_id) if user_id is not None else None,
                    scopes=scopes,
                )
            return out


        @dataclass(frozen=True, kw_only=True)
        class {pascal}BackendSettings(ApplicationSettingsEnvHost, IntergraxApplicationSettingsBase):
            """Environment for {pkg} (scaffolded product profile)."""

            env_prefix: ClassVar[str] = "{env_prefix_value}"
            route_prefix: str = "{route_prefix}"
            backend_port: int = {port}
            include_scheduler: bool = False
            include_queue_worker: bool = False
            default_agent_id: str = "echo"
            identity_source: {pascal}IdentitySource = "body_or_context"
            cors_allow_origins: FrozenSet[str] = field(default_factory=frozenset)
            allowed_hosts: FrozenSet[str] = field(default_factory=frozenset)
            openapi_enabled_override: Optional[bool] = None
            api_keys_map: Mapping[str, ApiKeyIdentity] = field(default_factory=dict)
            interaction_execute_default: bool = True
            host_tenant_id: str = ""

            # ------------------------------------------------------------------
            # Application-specific settings
            # Add your own env-backed fields here.
            # ------------------------------------------------------------------

            @classmethod
            def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
                env_raw = (
                    env.optional_str("BACKEND_ENV")
                    or (os.environ.get("INTERGRAX_ENV") or "dev").strip().lower()
                )
                environment = ApiEnvironment(env_raw)

                agent_id = env.str("DEFAULT_AGENT_ID", default="echo") or "echo"

                id_src_env = env.optional_str("IDENTITY_SOURCE")
                if id_src_env in {{"body_or_context", "context_only"}}:
                    identity_source = id_src_env
                else:
                    identity_source = (
                        "context_only" if environment == ApiEnvironment.PROD else "body_or_context"
                    )

                cors = env.csv_set("BACKEND_CORS_ORIGINS")
                hosts = env.csv_set("BACKEND_ALLOWED_HOSTS")

                openapi_override: Optional[bool] = None
                if env.raw("BACKEND_OPENAPI") is not None:
                    openapi_override = env.bool("BACKEND_OPENAPI")

                keys: Mapping[str, ApiKeyIdentity] = {{}}
                bootstrap_key = env.str("BACKEND_BOOTSTRAP_API_KEY", default="")
                if bootstrap_key:
                    tenant = env.str("BACKEND_BOOTSTRAP_TENANT_ID", default="")
                    user = env.str("BACKEND_BOOTSTRAP_USER_ID", default="")
                    if not tenant or not user:
                        raise ValueError(
                            "When {env_prefix_value}BACKEND_BOOTSTRAP_API_KEY is set, "
                            "{env_prefix_value}BACKEND_BOOTSTRAP_TENANT_ID and "
                            "{env_prefix_value}BACKEND_BOOTSTRAP_USER_ID are required."
                        )
                    keys = {{
                        bootstrap_key: ApiKeyIdentity(
                            tenant_id=tenant,
                            user_id=user,
                            scopes=("*",),
                        )
                    }}
                json_keys = env.str("BACKEND_API_KEYS_JSON", default="")
                if json_keys:
                    if keys:
                        raise ValueError(
                            "Use either {env_prefix_value}BACKEND_BOOTSTRAP_API_KEY or "
                            "{env_prefix_value}BACKEND_API_KEYS_JSON, not both."
                        )
                    keys = _parse_api_key_map(json_keys)

                if environment == ApiEnvironment.PROD and identity_source != "context_only":
                    raise ValueError(
                        "{env_prefix_value}BACKEND_ENV=prod requires "
                        "{env_prefix_value}IDENTITY_SOURCE=context_only (or omit to default)."
                    )
                if environment == ApiEnvironment.PROD and not env.bool(
                    "BACKEND_ALLOW_UNAUTHENTICATED", default=False
                ):
                    if not keys:
                        raise ValueError(
                            "Production {short} backend requires API keys: set "
                            "{env_prefix_value}BACKEND_BOOTSTRAP_API_KEY (+ tenant/user) or "
                            "{env_prefix_value}BACKEND_API_KEYS_JSON. "
                            "For local disaster debugging only, set "
                            "{env_prefix_value}BACKEND_ALLOW_UNAUTHENTICATED=true."
                        )

                return {{
                    "default_agent_id": agent_id,
                    "identity_source": identity_source,
                    "cors_allow_origins": cors,
                    "allowed_hosts": hosts,
                    "openapi_enabled_override": openapi_override,
                    "api_keys_map": keys,
                    "interaction_execute_default": env.bool(
                        "INTERACTION_EXECUTE_DEFAULT",
                        default=cls._field_default("interaction_execute_default"),  # type: ignore[arg-type]
                    ),
                    "host_tenant_id": (env.optional_str("HOST_TENANT_ID") or "").strip(),
                }}
        '''
    )


def agent_factories_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    short = names.short
    agent_imports = "\n".join(f"from {s.module} import {s.class_name}" for s in specs)
    builders_const = names.builders_const
    factories = []
    for s in specs:
        factories.append(
            dedent(
                f"""
                def build_{short}_{s.slug}_from_context(
                    ctx: ApplicationBuildContext,
                    binding: AgentBinding,
                ) -> {s.class_name}:
                    _ = ctx, binding
                    factory = {builders_const}.get({s.class_name})
                    if factory is None:
                        raise ValueError(f"No builder registered for {{binding.import_path!r}}")
                    return factory(ctx, binding)
                """
            ).strip()
        )
    factories_block = "\n\n\n".join(factories)
    header = (
        dedent(
            f"""
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        from intergrax.applications.contracts.build_context import ApplicationBuildContext
        from intergrax.applications.contracts.manifest import AgentBinding
        # __AGENT_IMPORTS__
        from {pkg}.host.agent_builders import {builders_const}


        """
        )
        .strip()
        .replace("# __AGENT_IMPORTS__", agent_imports)
    )
    return header + "\n\n\n" + factories_block + "\n"


def agent_builders_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    from intergrax.scaffold.new_application import _agent_builders_py

    return _agent_builders_py(names, specs)


def environment_profile_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Tier-3 environment profile for {pkg} (Phase H-APP.5.5, DX-5.5)."""

        from __future__ import annotations

        from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
        from intergrax.fastapi_core.config import ApiEnvironment
        from intergrax.integrations.contracts.binding import IntegrationBinding
        from intergrax.integrations.contracts.shipped_manifests import OTEL
        from {pkg}.host.settings import {pascal}BackendSettings


        def build_{short}_environment_profile(
            settings: {pascal}BackendSettings,
        ) -> ApplicationEnvironmentProfile:
            profile = ApplicationEnvironmentProfile.product_defaults(
                skill_bundles=["harness"],
                profile_id="{short}.product",
            )
            profile.observability_profile.otel_enabled = True
            profile.observability_profile.debug_surface_override = True
            otel_backend = IntegrationBinding.from_manifest(OTEL)
            profile.integration_profile = profile.integration_profile.model_copy(
                update={{
                    "observability_backend": otel_backend,
                    "options": {{**profile.integration_profile.options, OTEL.slug: {{}}}},
                }},
            )
            if settings.environment == ApiEnvironment.DEV:
                profile = profile.model_copy(
                    update={{
                        "reliability_profile": profile.reliability_profile.model_copy(
                            update={{"middleware_hook_timeout_seconds": 2.0}},
                        ),
                    }},
                )
            return profile.with_reference_host_platform_defaults()
        '''
    )


def tool_wiring_py(names: ScaffoldApplicationNames) -> str:
    from intergrax.scaffold.application_extension_templates import tool_wiring_local_extension_block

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
                    "rag.ingest_document",
                    "rag.list_collections",
                    "websearch.query",
                    "websearch.read_url",
                    "websearch.fetch_batch",
                    "local_prefix_echo.ping",
                ],
            )
            return build_application_tool_wiring(
                profile,
                integration_profile=integration_profile or IntegrationProfile(),
                extras={{"echo_prefix": "{short}"}},
            )
        '''
    ).strip()
    return f"{header}\n\n{local_block}\n\n{footer}\n"


def integration_wiring_py(names: ScaffoldApplicationNames) -> str:
    short = names.short
    pkg = names.pkg
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Observability wiring for {pkg} (product profile)."""

        from __future__ import annotations

        from pathlib import Path

        from intergrax.applications._shared.integration_wiring import bootstrap_application_integration_catalog
        from intergrax.integrations.registry.profile import IntegrationProfile
        from intergrax.contracts.host_observability_stores import HostObservabilityStores
        from intergrax.runtime.execution.host_observability_composition import wire_host_observability


        def wire_{short}_integrations(
            *,
            trace_db_path: Path | None = None,
            runtime_events_db_path: Path | None = None,
            integration_profile: IntegrationProfile | None = None,
        ) -> HostObservabilityStores:
            bootstrap_application_integration_catalog(integration_preset="full")
            return wire_host_observability(
                trace_db_path=trace_db_path,
                runtime_events_db_path=runtime_events_db_path,
                integration_profile=integration_profile or IntegrationProfile(),
            )
        '''
    )


def host_runtime_composition_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    pascal = names.pascal
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """EBH-2D-D-R3 — {pkg} host runtime composition (not declarative settings)."""

        from __future__ import annotations

        from dataclasses import dataclass

        from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy


        @dataclass(frozen=True, slots=True)
        class {pascal}HostRuntimeComposition:
            """Host-scoped runtime overrides for {pkg}."""

            orchestration_decision_requirement_policy: DecisionRequirementPolicy | None = None


        __all__ = ["{pascal}HostRuntimeComposition"]
        '''
    )


def orchestration_decision_requirement_policy_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Host-owned orchestration DecisionRequirementPolicy for {pkg} (GR-10-R10-R2)."""

        from __future__ import annotations

        from intergrax.contracts.decision_requirement_policy import DecisionRequirementPolicy
        from intergrax.runtime.governance.decision_requirement_policy import (
            PermissiveDecisionRequirementPolicy,
        )

        def default_{short}_harness_orchestration_decision_requirement_policy() -> (
            DecisionRequirementPolicy
        ):
            """Explicit host strategy — replace with configured policy when decision-bound effects exist."""
            return PermissiveDecisionRequirementPolicy()


        def resolve_{short}_harness_orchestration_decision_requirement_policy(
            runtime_override: DecisionRequirementPolicy | None = None,
        ) -> DecisionRequirementPolicy:
            if runtime_override is not None:
                return runtime_override
            return default_{short}_harness_orchestration_decision_requirement_policy()


        __all__ = [
            "default_{short}_harness_orchestration_decision_requirement_policy",
            "resolve_{short}_harness_orchestration_decision_requirement_policy",
        ]
        '''
    )


def factory_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    pascal = names.pascal
    title = f"Intergrax {names.display} API"
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        """Assemble FastAPI Core + product routes for {pkg}."""

        from __future__ import annotations

        from pathlib import Path
        from typing import Optional

        from fastapi import FastAPI
        from starlette.middleware.cors import CORSMiddleware

        from intergrax.applications._shared.workspace_cleanup_wiring import (
            apply_factory_lifespans,
            build_factory_lifespans,
        )
        from intergrax.applications._shared.harness_host_auxiliary_wiring import (
            bootstrap_harness_host_platform,
            wire_harness_host_interaction_intake,
            wire_harness_host_long_running_scheduler,
        )
        from intergrax.fastapi_core.app_factory import create_app
        from intergrax.fastapi_core.auth.api_key import ApiKeyConfig
        from intergrax.fastapi_core.config import ApiConfig
        from intergrax.applications._shared.harness_host_runtime import build_harness_host_runtime
        from intergrax.applications._shared.startup_resource_release import releases_resources_on_startup_failure
        from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
        from intergrax.applications._shared.plugin_bootstrap import attach_plugin_shutdown
        from intergrax.runtime.interactions.router import create_interaction_intake_router
        from intergrax.applications._shared.task_control_wiring import (
            build_reliability_task_enricher,
            wire_harness_task_control,
        )
        from intergrax.applications._shared.product_observability_dashboard_wiring import (
            wire_harness_product_observability_dashboard,
        )
        from intergrax.debug.store import open_default_task_checkpoint_persistence
        from intergrax.runtime.persistence.sqlite_composition import create_sqlite_human_decision_store
        from {pkg}.host.host_runtime_composition import {pascal}HostRuntimeComposition
        from {pkg}.host.orchestration_decision_requirement_policy import (
            resolve_{short}_harness_orchestration_decision_requirement_policy,
        )
        from {pkg}.host.settings import {pascal}BackendSettings
        from {pkg}.host.environment_profile import build_{short}_environment_profile
        from {pkg}.manifest import build_{short}_manifest
        from intergrax.applications._shared.identity_wiring import bind_fail_closed_harness_identity
        from {pkg}.serving.fastapi_router import mount_{short}_routes


        @releases_resources_on_startup_failure
        def create_{short}_backend_app(
            *,
            registry_projection: MaterializedRegistryProjection,
            settings: Optional[{pascal}BackendSettings] = None,
            trace_db_path: Path | None = None,
            runtime_events_db_path: Path | None = None,
            checkpoints_db_path: Path | None = None,
            host_runtime: {pascal}HostRuntimeComposition | None = None,
        ) -> FastAPI:
            settings = settings or {pascal}BackendSettings.from_env()
            resolved_host_runtime = host_runtime or {pascal}HostRuntimeComposition()
            api_key_config = ApiKeyConfig(keys=settings.api_keys_map) if settings.api_keys_map else None

            manifest = build_{short}_manifest()
            env = manifest.environment or build_{short}_environment_profile(settings)
            checkpoint_store = open_default_task_checkpoint_persistence(db_path=checkpoints_db_path)
            runtime = build_harness_host_runtime(
                manifest,
                env,
                settings=settings,
                trace_db_path=trace_db_path,
                runtime_events_db_path=runtime_events_db_path,
                checkpoints_db_path=checkpoints_db_path,
                use_in_memory_trace=trace_db_path is None,
                registry_projection=registry_projection,
                orchestration_decision_requirement_policy=(
                    resolve_{short}_harness_orchestration_decision_requirement_policy(
                        resolved_host_runtime.orchestration_decision_requirement_policy,
                    )
                ),
                human_decision_store=create_sqlite_human_decision_store(
                    data_dir=checkpoints_db_path.parent if checkpoints_db_path is not None else None
                ),
                checkpoint_store=checkpoint_store,
                tenant_id=settings.host_tenant_id.strip() or None,
            )
            host_execution = runtime.execution
            registry = runtime.registry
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

            api_cfg = ApiConfig(
                environment=settings.environment,
                api_prefix="/v1",
                cors_allow_origins=settings.cors_allow_origins,
                allowed_hosts=settings.allowed_hosts,
                api_key_config=api_key_config,
            )
            app = create_app(api_cfg)

            if settings.openapi_enabled_override is True:
                app.docs_url = "/docs"
                app.redoc_url = "/redoc"
                app.openapi_url = "/openapi.json"
            elif settings.openapi_enabled_override is False:
                app.docs_url = None
                app.redoc_url = None
                app.openapi_url = None

            if settings.cors_allow_origins:
                app.add_middleware(
                    CORSMiddleware,
                    allow_origins=sorted(settings.cors_allow_origins),
                    allow_credentials=True,
                    allow_methods=["*"],
                    allow_headers=["*"],
                )

            mount_{short}_routes(
                app,
                host_execution=host_execution,
                registry=registry,
                require_authenticated_principal=bind_fail_closed_harness_identity(app, env),
                prefix=settings.route_prefix,
                default_agent_id=settings.default_agent_id,
            )

            wire_harness_product_observability_dashboard(app, runtime=runtime)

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
                        execute_default=settings.interaction_execute_default,
                    ),
                    prefix=settings.interaction_route_prefix,
                )

            app.title = "{title}" if settings.environment.value == "prod" else "{title} (dev)"

            scheduler = scheduler_wiring.scheduler if scheduler_wiring is not None else None
            if settings.include_mcp:
                from intergrax.applications._shared.mcp_import_guard import load_mcp_coupling

                couple_fastapi_with_mcp = load_mcp_coupling()
                from intergrax.applications._shared.identity_wiring import (
                    resolve_mcp_composition_harness_auth,
                )
                from intergrax.applications._shared.wiring_posture import wiring_fails_closed
                from {pkg}.mcp.server import build_{short}_mcp_server

                mcp = build_{short}_mcp_server(
                    host_execution=host_execution,
                    registry=registry,
                    route_prefix=settings.route_prefix,
                    tool_registry=runtime.env_wiring.tool_wiring.registry,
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


def main_py(names: ScaffoldApplicationNames) -> str:
    pkg = names.pkg
    short = names.short
    return dedent(
        f'''\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        from dotenv import load_dotenv
        from fastapi import FastAPI

        from intergrax.applications._shared.harness_registry_authority import HarnessHostRegistryAuthorityError
        from intergrax.applications._shared.production_host_composition import (
            StrictProductionAsgiPlaceholder,
            bootstrap_production_registry_projection,
        )
        from intergrax.applications._shared.production_process_composition import (
            ProductionProcessComposition,
        )
        from {pkg}.host.environment_profile import build_{short}_environment_profile
        from {pkg}.host.factory import create_{short}_backend_app
        from {pkg}.manifest import build_{short}_manifest

        load_dotenv()

        _STRICT_RUN_MESSAGE = (
            "{pkg} STRICT production requires explicit lifecycle deploy/activate before serving. "
            "Wire ReferenceProductionLifecycleLauncher with explicit lifecycle input, then "
            "create_{short}_process_app(process_composition=...)."
        )


        def create_{short}_process_app(
            *,
            process_composition: ProductionProcessComposition,
        ) -> FastAPI:
            manifest = build_{short}_manifest()
            env = manifest.environment or build_{short}_environment_profile()
            return create_{short}_backend_app(
                registry_projection=bootstrap_production_registry_projection(
                    application_id=manifest.app_id,
                    application_environment_id=env.profile_id,
                    stores=process_composition.agent_platform_runtime.stores,
                ),
            )


        def create_app(
            *,
            process_composition: ProductionProcessComposition | None = None,
        ) -> FastAPI:
            if process_composition is None:
                raise HarnessHostRegistryAuthorityError(_STRICT_RUN_MESSAGE)
            return create_{short}_process_app(process_composition=process_composition)


        app = StrictProductionAsgiPlaceholder(application_package="{pkg}")


        def run() -> None:
            import sys

            print(_STRICT_RUN_MESSAGE, file=sys.stderr)
            raise SystemExit(1)


        if __name__ == "__main__":
            run()
        '''
    )


def schemas_py(names: ScaffoldApplicationNames) -> str:
    pascal = names.pascal
    return dedent(
        f"""\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        from typing import Any, Optional

        from pydantic import BaseModel, Field


        class {pascal}RunRequestV1(BaseModel):
            tenant_id: Optional[str] = None
            user_id: str = "default-user"
            session_id: Optional[str] = None
            message: str = Field(min_length=1)
            capability: str = Field(min_length=1)
            metadata: dict[str, Any] = Field(default_factory=dict)


        class {pascal}RunResponseV1(BaseModel):
            task_id: str
            run_id: Optional[str] = None
            state: str
            answer: str = ""
            agent_id: Optional[str] = None
            metadata: dict[str, Any] = Field(default_factory=dict)
        """
    )


def serving_router_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    from intergrax.scaffold.canonical_host_templates import render_canonical_product_serving_router_py

    return render_canonical_product_serving_router_py(names, specs)


def mcp_server_py(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    from intergrax.scaffold.canonical_host_templates import render_canonical_mcp_server_py

    return render_canonical_mcp_server_py(names, specs)


def env_example(
    env_prefix: str,
    route_prefix: str,
    port: int,
    specs: list[ScaffoldAgentSpec],
) -> str:
    caps = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    return render_application_env_example(
        env_prefix=env_prefix,
        route_prefix=route_prefix,
        port=port,
        profile="product",
        example_capability=caps,
    )


def readme(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    display = names.display
    env_prefix_value = names.env_prefix
    route_prefix = names.route_prefix
    port = names.port
    cap = specs[0].capabilities[0] if specs and specs[0].capabilities else "echo.basic"
    agents_list = ", ".join(s.class_name for s in specs)
    return dedent(
        f'''\
        # {display} API (Tier-3)

        Scaffolded **product** profile — FastAPI Core (`/health`, `/v1/*`) + ``POST {route_prefix}/run``.

        **Architecture:** [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · **Plan:** [`docs/IMPLEMENTATION_PLAN.md`](docs/IMPLEMENTATION_PLAN.md)

        **Configuration:** [`docs/CONFIGURATION.md`](docs/CONFIGURATION.md) · **Build & deploy:** [`docs/BUILD_AND_DEPLOY.md`](docs/BUILD_AND_DEPLOY.md)

        ## Three-command quickstart

        From **repository root**:

        ```bash
        uv run pytest applications/{pkg}/tests -q
        cp applications/{pkg}/.env.example applications/{pkg}/.env
        uv run uvicorn {pkg}.host.main:app --host 127.0.0.1 --port {port}
        applications/{pkg}/docker/build-docker.sh
        ```

        ## Agents

        {agents_list}

        ## HTTP

        ```bash
        curl -s http://127.0.0.1:{port}/health
        curl -s http://127.0.0.1:{port}{route_prefix}/agents
        curl -s -X POST http://127.0.0.1:{port}{route_prefix}/run \\
          -H "Content-Type: application/json" \\
          -d '{{"tenant_id":"local-dev","message":"hello","capability":"{cap}"}}'
        ```

        ## MCP

        Default ``/mcp`` — ``list_agents``, ``run_agent``. Configure ``{env_prefix_value}INCLUDE_MCP``, ``{env_prefix_value}MCP_MOUNT_PATH``.

        ## Extending beyond the generic product skeleton

        This host uses ``POST {route_prefix}/run`` and ``/agents``. For chat-style routes,
        API-key auth, and domain-specific serving (like Legal), copy patterns from
        ``applications/legal_application/serving/`` after the scaffold — do not put agent logic here.

        ## Docs

        - Engine: `intergrax/applications/USAGE.md`
        - Layout: `applications/USAGE.md`
        - Full stack (agent + app): `python -m intergrax.scaffold new-stack <slug>`
        '''  # noqa: E501 - generated markdown, long lines are part of the emitted text
    )


def smoke_test(names: ScaffoldApplicationNames, specs: list[ScaffoldAgentSpec]) -> str:
    pkg = names.pkg
    short = names.short
    return dedent(
        f"""\
        # © Artur Czarnecki. All rights reserved.

        from __future__ import annotations

        import inspect

        import pytest

        from {pkg}.host.factory import create_{short}_backend_app

        pytestmark = [pytest.mark.unit]


        def test_{short}_backend_requires_registry_projection_parameter():
            signature = inspect.signature(create_{short}_backend_app)
            param = signature.parameters["registry_projection"]
            assert param.default is inspect.Parameter.empty


        def test_{short}_backend_fails_without_registry_projection():
            with pytest.raises(TypeError):
                create_{short}_backend_app()  # type: ignore[call-arg]
        """
    )

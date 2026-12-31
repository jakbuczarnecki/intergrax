# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import ClassVar, Literal

from intergrax.applications._shared.settings_loader import (
    ApplicationSettingsEnvHost,
    EnvReader,
)
from intergrax.applications.contracts.settings import IntergraxApplicationSettingsBase
from intergrax.contracts.runtime_policy_bundle import ImmutableRuntimePolicyBundle
from intergrax.fastapi_core.auth.api_key import ApiKeyIdentity
from intergrax.fastapi_core.config import ApiEnvironment
from intergrax.runtime.governance.history_policy_config import HistoryPolicyConfig
from intergrax.runtime.replay.policy_config import ExecutionPolicyConfig

from governed_contractor_application.host.runtime_policy_bundle_source import (
    load_runtime_policy_bundle_from_path,
)

GovernedContractorIdentitySource = Literal["body_or_context", "context_only"]


def _parse_api_key_map(raw: str | None) -> Mapping[str, ApiKeyIdentity]:
    if not raw or not raw.strip():
        return {}
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("GOVERNED_CONTRACTOR_BACKEND_API_KEYS_JSON must be a JSON object.")
    out: dict[str, ApiKeyIdentity] = {}
    for key, val in data.items():
        if not isinstance(val, dict):
            raise ValueError(f"Identity for key {key!r} must be an object.")
        tenant = val.get("tenant_id")
        if not tenant or not isinstance(tenant, str):
            raise ValueError(f"tenant_id required for API key {key!r}.")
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
class GovernedContractorBackendSettings(ApplicationSettingsEnvHost, IntergraxApplicationSettingsBase):
    """Environment for governed_contractor_application (scaffolded product profile)."""

    env_prefix: ClassVar[str] = "GOVERNED_CONTRACTOR_"
    route_prefix: str = "/v1/governed_contractor"
    backend_port: int = 8000
    include_scheduler: bool = False
    include_queue_worker: bool = False
    default_agent_id: str = "external_contractor_adapter"
    identity_source: GovernedContractorIdentitySource = "body_or_context"
    cors_allow_origins: frozenset[str] = field(default_factory=frozenset)
    allowed_hosts: frozenset[str] = field(default_factory=frozenset)
    openapi_enabled_override: bool | None = None
    api_keys_map: Mapping[str, ApiKeyIdentity] = field(default_factory=dict)
    interaction_execute_default: bool = True

    # Declarative policy pack (immutable config artifact — not a live runtime service).
    runtime_policy_bundle: ImmutableRuntimePolicyBundle | None = None
    attestation_required: bool = False
    strict_external_work_provider_id: str | None = None
    strict_external_work_provider_descriptor_digest: str | None = None

    # Post-run governance of strict serving with external work: required there, never defaulted.
    post_run_governance_trace_db_path: Path | None = None
    post_run_governance_run_record_db_path: Path | None = None
    post_run_governance_metrics_db_path: Path | None = None
    post_run_replay_policy_config: ExecutionPolicyConfig | None = None
    post_run_history_policy_config: HistoryPolicyConfig | None = None

    # Strict persistence paths: named by the deployment, never taken from the ambient process environment.
    runtime_events_db_path: Path | None = None
    task_memory_db_path: Path | None = None

    # OTLP collector of the deployment: strict startup fails closed while it is empty.
    observability_otlp_endpoint: str = ""
    observability_otlp_timeout_seconds: float = 30.0

    # Accepted goals on this host (IIS-W2-06); needs the strict serving tenant binding.
    accepted_goals_enabled: bool = False

    # ------------------------------------------------------------------
    # Application-specific settings
    # Add your own env-backed fields here.
    # ------------------------------------------------------------------

    @classmethod
    def _load_app_env(cls, env: EnvReader) -> dict[str, object]:
        env_raw = env.optional_str("BACKEND_ENV") or (os.environ.get("INTERGRAX_ENV") or "dev").strip().lower()
        environment = ApiEnvironment(env_raw)

        agent_id = env.str("DEFAULT_AGENT_ID", default="external_contractor_adapter") or "external_contractor_adapter"

        id_src_env = env.optional_str("IDENTITY_SOURCE")
        if id_src_env in {"body_or_context", "context_only"}:
            identity_source = id_src_env
        else:
            identity_source = "context_only" if environment == ApiEnvironment.PROD else "body_or_context"

        cors = env.csv_set("BACKEND_CORS_ORIGINS")
        hosts = env.csv_set("BACKEND_ALLOWED_HOSTS")

        openapi_override: bool | None = None
        if env.raw("BACKEND_OPENAPI") is not None:
            openapi_override = env.bool("BACKEND_OPENAPI")

        keys: Mapping[str, ApiKeyIdentity] = {}
        bootstrap_key = env.str("BACKEND_BOOTSTRAP_API_KEY", default="")
        if bootstrap_key:
            tenant = env.str("BACKEND_BOOTSTRAP_TENANT_ID", default="")
            user = env.str("BACKEND_BOOTSTRAP_USER_ID", default="")
            if not tenant or not user:
                raise ValueError(
                    "When GOVERNED_CONTRACTOR_BACKEND_BOOTSTRAP_API_KEY is set, "
                    "GOVERNED_CONTRACTOR_BACKEND_BOOTSTRAP_TENANT_ID and "
                    "GOVERNED_CONTRACTOR_BACKEND_BOOTSTRAP_USER_ID are required."
                )
            keys = {
                bootstrap_key: ApiKeyIdentity(
                    tenant_id=tenant,
                    user_id=user,
                    scopes=("*",),
                )
            }
        json_keys = env.str("BACKEND_API_KEYS_JSON", default="")
        if json_keys:
            if keys:
                raise ValueError(
                    "Use either GOVERNED_CONTRACTOR_BACKEND_BOOTSTRAP_API_KEY or "
                    "GOVERNED_CONTRACTOR_BACKEND_API_KEYS_JSON, not both."
                )
            keys = _parse_api_key_map(json_keys)

        if environment == ApiEnvironment.PROD and identity_source != "context_only":
            raise ValueError(
                "GOVERNED_CONTRACTOR_BACKEND_ENV=prod requires "
                "GOVERNED_CONTRACTOR_IDENTITY_SOURCE=context_only (or omit to default)."
            )
        if environment == ApiEnvironment.PROD and not env.bool("BACKEND_ALLOW_UNAUTHENTICATED", default=False):
            if not keys:
                raise ValueError(
                    "Production governed_contractor backend requires API keys: set "
                    "GOVERNED_CONTRACTOR_BACKEND_BOOTSTRAP_API_KEY (+ tenant/user) or "
                    "GOVERNED_CONTRACTOR_BACKEND_API_KEYS_JSON. "
                    "For local disaster debugging only, set "
                    "GOVERNED_CONTRACTOR_BACKEND_ALLOW_UNAUTHENTICATED=true."
                )

        strict_provider_id = env.optional_str("STRICT_EXTERNAL_WORK_PROVIDER_ID")
        strict_provider_digest = env.optional_str(
            "STRICT_EXTERNAL_WORK_PROVIDER_DESCRIPTOR_DIGEST",
        )

        post_run_paths: dict[str, Path | None] = {}
        for name in ("trace", "run_record", "metrics"):
            raw_path = env.optional_str(f"POST_RUN_GOVERNANCE_{name.upper()}_DB_PATH")
            post_run_paths[f"post_run_governance_{name}_db_path"] = (
                Path(raw_path.strip()) if raw_path and raw_path.strip() else None
            )

        persistence_paths: dict[str, Path | None] = {}
        for name in ("runtime_events", "task_memory"):
            raw_path = env.optional_str(f"{name.upper()}_DB_PATH")
            persistence_paths[f"{name}_db_path"] = Path(raw_path.strip()) if raw_path and raw_path.strip() else None

        bundle_path_raw = (env.optional_str("RUNTIME_POLICY_BUNDLE_PATH") or "").strip()
        runtime_policy_bundle = None
        if bundle_path_raw:
            runtime_policy_bundle = load_runtime_policy_bundle_from_path(
                Path(bundle_path_raw),
                expected_digest=env.optional_str("RUNTIME_POLICY_BUNDLE_DIGEST"),
            )
        elif (env.optional_str("RUNTIME_POLICY_BUNDLE_DIGEST") or "").strip():
            raise ValueError(
                "GOVERNED_CONTRACTOR_RUNTIME_POLICY_BUNDLE_DIGEST requires "
                "GOVERNED_CONTRACTOR_RUNTIME_POLICY_BUNDLE_PATH",
            )

        return {
            **post_run_paths,
            **persistence_paths,
            "runtime_policy_bundle": runtime_policy_bundle,
            "accepted_goals_enabled": env.bool("ACCEPTED_GOALS_ENABLED", default=False),
            "observability_otlp_endpoint": (env.optional_str("OBSERVABILITY_OTLP_ENDPOINT") or "").strip(),
            "observability_otlp_timeout_seconds": float(env.optional_str("OBSERVABILITY_OTLP_TIMEOUT_SECONDS") or 30.0),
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
            "strict_external_work_provider_id": (strict_provider_id.strip() if strict_provider_id else None),
            "strict_external_work_provider_descriptor_digest": (
                strict_provider_digest.strip() if strict_provider_digest else None
            ),
        }

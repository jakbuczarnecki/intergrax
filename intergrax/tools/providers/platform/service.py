# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from urllib.parse import quote

from intergrax.integrations.contracts.ci_cd import CiCdBackend
from intergrax.integrations.contracts.feature_flag import FeatureFlagBackend
from intergrax.integrations.contracts.secrets_store import SecretsStore
from intergrax.tools.providers.platform.contracts import (
    PlatformCancelWorkflowRunInput,
    PlatformCheckSuiteOutput,
    PlatformDeleteSecretInput,
    PlatformDeleteSecretOutput,
    PlatformEvaluateFeatureFlagInput,
    PlatformFeatureFlagOutput,
    PlatformGetSecretInput,
    PlatformGetSecretOutput,
    PlatformGetWorkflowRunInput,
    PlatformListCheckSuitesInput,
    PlatformListCheckSuitesOutput,
    PlatformListWorkflowRunsInput,
    PlatformListWorkflowRunsOutput,
    PlatformPutSecretInput,
    PlatformPutSecretOutput,
    PlatformWorkflowRunOutput,
)
from intergrax.tools.registry.tenant_binding import require_run_principal, require_run_tenant
from intergrax.tools.registry.wiring import ToolWiringContext

PLATFORM_GET_SECRET_TOOL_ID = "platform.get_secret"
PLATFORM_PUT_SECRET_TOOL_ID = "platform.put_secret"
PLATFORM_DELETE_SECRET_TOOL_ID = "platform.delete_secret"
PLATFORM_EVALUATE_FEATURE_FLAG_TOOL_ID = "platform.evaluate_feature_flag"
PLATFORM_GET_WORKFLOW_RUN_TOOL_ID = "platform.get_workflow_run"
PLATFORM_LIST_CHECK_SUITES_TOOL_ID = "platform.list_check_suites"
PLATFORM_LIST_WORKFLOW_RUNS_TOOL_ID = "platform.list_workflow_runs"
PLATFORM_CANCEL_WORKFLOW_RUN_TOOL_ID = "platform.cancel_workflow_run"


SECRET_TENANT_PATH_PREFIX = "tenants/"


class SecretTenantScopeRequiredError(RuntimeError):
    """The secret tools run without a trusted runtime tenant, or the path escapes the tenant scope."""


def _tenant_scoped_secret_path(ctx: ToolWiringContext, caller_path: str) -> str:
    """Store path confined to the runtime tenant (``ctx.tenant_id``, bound by the host, never model input).

    Fails closed without a tenant. The tenant is percent-encoded so it cannot contain the separator; a
    caller path with an empty, ``.`` or ``..`` segment, a backslash or a leading ``/`` is refused, so it
    cannot leave the tenant prefix.
    """
    tenant = (ctx.tenant_id or "").strip()
    if not tenant:
        raise SecretTenantScopeRequiredError("secret_tools_require_runtime_tenant")
    path = caller_path.strip()
    segments = path.split("/")
    if not path or "\\" in path or any(segment in ("", ".", "..") for segment in segments):
        raise SecretTenantScopeRequiredError("secret_path_outside_tenant_scope")
    return f"{SECRET_TENANT_PATH_PREFIX}{quote(tenant, safe='')}/{path}"


def platform_get_secret(ctx: ToolWiringContext, params: PlatformGetSecretInput) -> PlatformGetSecretOutput:
    """Report whether the tenant-scoped secret exists; the raw value never reaches the tool result."""
    store: SecretsStore | None = ctx.secrets_store
    if store is None:
        raise RuntimeError("secrets_store_not_configured")
    store_path = _tenant_scoped_secret_path(ctx, params.path)
    try:
        value = store.get_secret(store_path, version=params.version)
    except LookupError:
        return PlatformGetSecretOutput(path=params.path.strip(), version=params.version, present=False)
    present = bool(value)
    del value
    return PlatformGetSecretOutput(path=params.path.strip(), version=params.version, present=present)


def platform_put_secret(ctx: ToolWiringContext, params: PlatformPutSecretInput) -> PlatformPutSecretOutput:
    store: SecretsStore | None = ctx.secrets_store
    if store is None:
        raise RuntimeError("secrets_store_not_configured")
    store.put_secret(_tenant_scoped_secret_path(ctx, params.path), params.value.get_secret_value())
    return PlatformPutSecretOutput(path=params.path.strip(), stored=True)


def platform_delete_secret(ctx: ToolWiringContext, params: PlatformDeleteSecretInput) -> PlatformDeleteSecretOutput:
    store: SecretsStore | None = ctx.secrets_store
    if store is None:
        raise RuntimeError("secrets_store_not_configured")
    store.delete_secret(_tenant_scoped_secret_path(ctx, params.path))
    return PlatformDeleteSecretOutput(path=params.path.strip(), deleted=True)


def platform_evaluate_feature_flag(
    ctx: ToolWiringContext,
    params: PlatformEvaluateFeatureFlagInput,
) -> PlatformFeatureFlagOutput:
    backend: FeatureFlagBackend | None = ctx.feature_flag_backend
    if backend is None:
        raise RuntimeError("feature_flag_backend_not_configured")
    evaluation = backend.evaluate(
        params.flag_key.strip(),
        tenant_id=params.tenant_id.strip(),
        user_id=params.user_id,
    )
    return PlatformFeatureFlagOutput(
        key=evaluation.key,
        enabled=evaluation.enabled,
        variant=evaluation.variant,
        metadata=dict(evaluation.metadata),
    )


def platform_get_workflow_run(
    ctx: ToolWiringContext,
    params: PlatformGetWorkflowRunInput,
) -> PlatformWorkflowRunOutput:
    backend: CiCdBackend | None = ctx.ci_cd_backend
    if backend is None:
        raise RuntimeError("ci_cd_backend_not_configured")
    record = backend.get_workflow_run(params.run_id.strip())
    return PlatformWorkflowRunOutput(
        id=record.id,
        name=record.name,
        status=record.status,
        conclusion=record.conclusion,
        url=record.url,
    )


def platform_list_check_suites(
    ctx: ToolWiringContext,
    params: PlatformListCheckSuitesInput,
) -> PlatformListCheckSuitesOutput:
    backend: CiCdBackend | None = ctx.ci_cd_backend
    if backend is None:
        raise RuntimeError("ci_cd_backend_not_configured")
    suites = [
        PlatformCheckSuiteOutput(
            id=item.id,
            name=item.name,
            status=item.status,
            conclusion=item.conclusion,
            url=item.url,
        )
        for item in backend.list_check_suites(ref=params.ref.strip(), limit=params.limit)
    ]
    return PlatformListCheckSuitesOutput(ref=params.ref.strip(), suites=suites, total=len(suites))


def platform_list_workflow_runs(
    ctx: ToolWiringContext,
    params: PlatformListWorkflowRunsInput,
) -> PlatformListWorkflowRunsOutput:
    backend: CiCdBackend | None = ctx.ci_cd_backend
    if backend is None:
        raise RuntimeError("ci_cd_backend_not_configured")
    runs = [
        PlatformWorkflowRunOutput(
            id=item.id,
            name=item.name,
            status=item.status,
            conclusion=item.conclusion,
            url=item.url,
        )
        for item in backend.list_workflow_runs(
            workflow_id=params.workflow_id.strip(),
            ref=params.ref.strip(),
            limit=params.limit,
        )
    ]
    return PlatformListWorkflowRunsOutput(runs=runs, total=len(runs))


def platform_cancel_workflow_run(
    ctx: ToolWiringContext,
    params: PlatformCancelWorkflowRunInput,
) -> PlatformWorkflowRunOutput:
    backend: CiCdBackend | None = ctx.ci_cd_backend
    if backend is None:
        raise RuntimeError("ci_cd_backend_not_configured")
    record = backend.cancel_workflow_run(params.run_id.strip())
    return PlatformWorkflowRunOutput(
        id=record.id,
        name=record.name,
        status=record.status,
        conclusion=record.conclusion,
        url=record.url,
    )


def platform_evaluate_feature_flag_for_run(
    ctx: ToolWiringContext,
    params: PlatformEvaluateFeatureFlagInput,
) -> PlatformFeatureFlagOutput:
    """Catalog entry point: tenant and targeted user may only agree with the run."""
    user_id = params.user_id.strip()
    if user_id:
        tenant_id, _ = require_run_principal(ctx, asserted_tenant_id=params.tenant_id, asserted_user_id=user_id)
    else:
        tenant_id = require_run_tenant(ctx, params.tenant_id)
    return platform_evaluate_feature_flag(ctx, params.model_copy(update={"tenant_id": tenant_id, "user_id": user_id}))

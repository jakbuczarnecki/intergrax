# © Artur Czarnecki. All rights reserved.

"""What the API and MCP doors share: caller to context, one invocation, one error mapping."""

from __future__ import annotations

from agents.scenario_factory.contracts.base import Door
from agents.scenario_factory.services import (
    SfxError,
    SfxPolicyError,
    SfxRequestContext,
    SfxResult,
    SfxServiceLayer,
)
from fastapi import HTTPException
from intergrax.contracts.agent_run_enums import PrincipalType
from intergrax.http_auth.harness_auth import HarnessAuthState, resolve_harness_authenticated_principal_for_state
from intergrax.http_auth.harness_principal import HarnessAuthenticatedPrincipal
from pydantic import ValidationError

_STATUS = {
    "sfx.policy.principal_required": 401,
    "sfx.port.unbound": 503,
    "sfx.persistence.not_found": 404,
    "sfx.operation.unknown": 404,
    "sfx.persistence.conflict": 409,
    "sfx.input.too_large": 413,
}


def authenticate(
    harness_auth: HarnessAuthState, *, x_api_key: str | None, authorization: str | None
) -> HarnessAuthenticatedPrincipal | None:
    """The verified principal, or ``None``; there is no unauthenticated bypass."""
    try:
        return resolve_harness_authenticated_principal_for_state(
            harness_auth=harness_auth, x_api_key=x_api_key, authorization=authorization
        )
    except HTTPException:
        return None


def request_context(
    principal: HarnessAuthenticatedPrincipal | None,
    *,
    door: Door,
    mode: str,
    level: str | None,
    workspace: str | None = None,
) -> SfxRequestContext:
    """Tenant and principal come from the verified credential only; ``level`` can only restrict."""
    if principal is None or not principal.tenant_id or not principal.auth_subject:
        raise SfxPolicyError("sfx.policy.principal_required", "an authenticated principal with a tenant is required")
    bearer = principal.auth_mode == "identity_provider"
    human = bearer and principal.principal_type is PrincipalType.USER
    try:
        return SfxRequestContext.model_validate(
            {
                "door": door,
                "mode": mode,
                "requested_level": level,
                "credential": "IDP_BEARER" if bearer else "API_KEY",
                "actor_kind": "HUMAN" if human else "SYSTEM",
                "tenant_id": principal.tenant_id,
                "principal_id": principal.auth_subject,
                "workspace_id": workspace,
            }
        )
    except ValidationError as error:
        raise SfxPolicyError("sfx.policy.context_invalid", "the request context is invalid") from error


def result_body(result: SfxResult) -> dict[str, object]:
    body: dict[str, object] = {
        "operation_id": result.operation_id,
        "schema_id": result.schema_id,
        "canonical_digest": result.canonical_digest,
        "record": result.record,
    }
    if result.canonical_bytes is not None:
        body["canonical_json"] = result.canonical_bytes.decode("utf-8")
    return body


def invoke(layer: SfxServiceLayer, operation_id: str, content: bytes, context: SfxRequestContext) -> dict[str, object]:
    return result_body(layer.invoke(operation_id, content, context))


def error_body(error: SfxError) -> dict[str, object]:
    return {"sfx.error": error.payload()}


def error_status(error: SfxError) -> int:
    status = _STATUS.get(error.code)
    if status is not None:
        return status
    return 403 if isinstance(error, SfxPolicyError) else 422

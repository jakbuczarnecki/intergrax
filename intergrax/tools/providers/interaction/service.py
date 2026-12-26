# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.contracts.agent_run import RequestIdentity
from intergrax.memory.contracts.memory_control import MemoryControlAccessDenied
from intergrax.runtime.notifications.models import NotificationMessage
from intergrax.tools.providers.interaction.contracts import (
    InteractionGetLastInputInput,
    InteractionGetLastInputOutput,
    InteractionGetSessionHistoryInput,
    InteractionGetSessionHistoryOutput,
    InteractionHistoryMessageOutput,
    InteractionListSessionsInput,
    InteractionListSessionsOutput,
    InteractionPostReplyInput,
    InteractionPostReplyOutput,
    InteractionSessionOutput,
)
from intergrax.tools.providers.notify.service import _dispatch_notify
from intergrax.tools.providers.storage.service import TenantScopeRequiredError
from intergrax.tools.registry.runtime_bindings import SessionStorageBinding
from intergrax.tools.registry.wiring import ToolWiringContext

INTERACTION_LIST_SESSIONS_TOOL_ID = "interaction.list_sessions"
INTERACTION_GET_LAST_INPUT_TOOL_ID = "interaction.get_last_input"
INTERACTION_GET_SESSION_HISTORY_TOOL_ID = "interaction.get_session_history"
INTERACTION_POST_REPLY_TOOL_ID = "interaction.post_reply"

# A session outside this many of the principal's sessions is refused, never assumed owned.
_OWNED_SESSION_LOOKUP_LIMIT = 10_000


def _require_session_storage(ctx: ToolWiringContext) -> SessionStorageBinding:
    storage = ctx.session_storage
    if storage is None:
        raise RuntimeError("session_storage_not_configured")
    if not isinstance(storage, SessionStorageBinding):
        raise RuntimeError("session_storage_invalid_type")
    return storage


def _require_principal(
    ctx: ToolWiringContext,
    *,
    asserted_tenant_id: str,
    asserted_user_id: str = "",
) -> tuple[str, str]:
    """Tenant of the run and its user; tool arguments may only agree with them."""
    tenant_id = (ctx.run_tenant_id or "").strip()
    if not tenant_id:
        raise TenantScopeRequiredError("tool execution requires the run tenant")
    if asserted_tenant_id.strip() not in ("", tenant_id):
        raise TenantScopeRequiredError("tool input tenant_id does not match the run tenant")
    identity = ctx.extras.get("request_identity")
    if not isinstance(identity, RequestIdentity) or not (identity.user_id or "").strip():
        raise MemoryControlAccessDenied("trusted request identity required")
    if identity.tenant_id != tenant_id:
        raise TenantScopeRequiredError("request identity tenant_id does not match the run tenant")
    user_id = (identity.user_id or "").strip()
    if asserted_user_id.strip() not in ("", user_id):
        raise MemoryControlAccessDenied("tool input user_id conflicts with canonical RequestIdentity")
    return tenant_id, user_id


def _require_own_session(storage: SessionStorageBinding, tenant_id: str, user_id: str, session_id: str) -> None:
    owned = storage.list_sessions(tenant_id, user_id, limit=_OWNED_SESSION_LOOKUP_LIMIT)
    if not any(item.get("session_id") == session_id for item in owned):
        raise MemoryControlAccessDenied("session is not owned by the canonical principal")


def interaction_list_sessions(
    ctx: ToolWiringContext,
    params: InteractionListSessionsInput,
) -> InteractionListSessionsOutput:
    storage = _require_session_storage(ctx)
    tenant_id, user_id = _require_principal(
        ctx,
        asserted_tenant_id=params.tenant_id,
        asserted_user_id=params.user_id,
    )
    raw = storage.list_sessions(tenant_id, user_id, limit=params.limit)
    sessions = [
        InteractionSessionOutput(
            session_id=str(item.get("session_id") or ""),
            user_id=str(item.get("user_id") or user_id),
            tenant_id=str(item.get("tenant_id") or tenant_id),
            updated_at_utc=str(item.get("updated_at_utc") or ""),
        )
        for item in raw
        if str(item.get("session_id") or "")
    ]
    return InteractionListSessionsOutput(
        used=True,
        sessions=sessions,
        total=len(sessions),
        reason="ok",
    )


def interaction_get_last_input(
    ctx: ToolWiringContext,
    params: InteractionGetLastInputInput,
) -> InteractionGetLastInputOutput:
    storage = _require_session_storage(ctx)
    tenant_id, user_id = _require_principal(ctx, asserted_tenant_id=params.tenant_id)
    session_id = params.session_id.strip()
    _require_own_session(storage, tenant_id, user_id, session_id)
    message = storage.get_last_user_input(tenant_id, session_id)
    if not message:
        return InteractionGetLastInputOutput(used=True, found=False, reason="input_not_found")
    return InteractionGetLastInputOutput(used=True, found=True, message=message, reason="ok")


def interaction_get_session_history(
    ctx: ToolWiringContext,
    params: InteractionGetSessionHistoryInput,
) -> InteractionGetSessionHistoryOutput:
    storage = _require_session_storage(ctx)
    tenant_id, user_id = _require_principal(ctx, asserted_tenant_id=params.tenant_id)
    session_id = params.session_id.strip()
    _require_own_session(storage, tenant_id, user_id, session_id)
    raw = storage.get_session_history(tenant_id, session_id, limit=params.limit)
    messages = [
        InteractionHistoryMessageOutput(
            role=str(item.get("role") or ""),
            content=str(item.get("content") or ""),
        )
        for item in raw
        if str(item.get("content") or "")
    ]
    return InteractionGetSessionHistoryOutput(
        used=True,
        messages=messages,
        total=len(messages),
        reason="ok",
    )


def interaction_post_reply(ctx: ToolWiringContext, params: InteractionPostReplyInput) -> InteractionPostReplyOutput:
    tenant_id, user_id = _require_principal(ctx, asserted_tenant_id=params.tenant_id)
    session_id = params.session_id.strip()
    if session_id and ctx.session_storage is not None:
        _require_own_session(_require_session_storage(ctx), tenant_id, user_id, session_id)
    channel = ctx.notification_channel
    if channel is None:
        return InteractionPostReplyOutput(
            sent=False, channel=params.channel, detail="notification_channel_not_configured"
        )
    metadata: dict[str, str] = {}
    if session_id:
        metadata["session_id"] = session_id
    if params.thread_id.strip():
        metadata["thread_id"] = params.thread_id.strip()
    message = NotificationMessage(
        channel=params.channel.strip(),
        subject=params.subject,
        body=params.body,
        task_id=params.task_id.strip() or "interaction_reply",
        tenant_id=tenant_id,
        metadata=metadata,
    )
    _dispatch_notify(channel, message)
    return InteractionPostReplyOutput(sent=True, channel=params.channel.strip(), detail="ok")

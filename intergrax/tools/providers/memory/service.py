# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.memory.contracts.memory_control import (
    MemoryControlAccessDenied,
    MemoryControlPlane,
    MemoryControlRecallRequest,
    user_memory_scope,
)
from intergrax.runtime.task_memory.models import TaskMemoryRecord
from intergrax.tools._shared.async_dispatch import run_async
from intergrax.tools.core.run_tenant_handler import RUN_TENANT_MISMATCH, RunTenantRefusedError
from intergrax.tools.providers.ltm.service import (
    _assert_tool_user_matches_identity,
)
from intergrax.tools.providers.memory.contracts import (
    MemoryDeleteKeyInput,
    MemoryDeleteKeyOutput,
    MemoryKeyRecord,
    MemoryListKeysInput,
    MemoryListKeysOutput,
    MemoryReadInput,
    MemoryReadOutput,
    MemorySearchInput,
    MemorySearchMatch,
    MemorySearchOutput,
    MemorySemanticHit,
    MemorySemanticSearchInput,
    MemorySemanticSearchOutput,
    MemoryWriteInput,
    MemoryWriteOutput,
)
from intergrax.tools.providers.memory.tool_ids import (
    MEMORY_DELETE_KEY_TOOL_ID,  # noqa: F401 - re-exported for bundle.py
    MEMORY_LIST_KEYS_TOOL_ID,  # noqa: F401
    MEMORY_READ_TOOL_ID,  # noqa: F401
    MEMORY_SEARCH_TOOL_ID,  # noqa: F401
    MEMORY_SEMANTIC_SEARCH_TOOL_ID,  # noqa: F401
    MEMORY_WRITE_TOOL_ID,  # noqa: F401
)
from intergrax.tools.registry.runtime_bindings import TaskMemoryViewBinding
from intergrax.tools.registry.tenant_binding import run_bound_tenant_id, trusted_request_identity
from intergrax.tools.registry.wiring import ToolWiringContext


def _require_memory_view(ctx: ToolWiringContext) -> TaskMemoryViewBinding:
    view = ctx.memory_view
    if view is None:
        raise RuntimeError("memory_view_not_configured")
    return view


def _to_key_record(record: TaskMemoryRecord) -> MemoryKeyRecord:
    return MemoryKeyRecord(
        key=record.key,
        record_id=record.record_id,
        updated_at_utc=record.updated_at_utc,
    )


def memory_read(ctx: ToolWiringContext, params: MemoryReadInput) -> MemoryReadOutput:
    view = _require_memory_view(ctx)
    value = run_async(view.read(params.namespace.strip(), params.key.strip()))
    found = value is not None
    return MemoryReadOutput(
        namespace=params.namespace.strip(),
        key=params.key.strip(),
        found=found,
        value=dict(value or {}),
    )


def memory_write(ctx: ToolWiringContext, params: MemoryWriteInput) -> MemoryWriteOutput:
    view = _require_memory_view(ctx)
    run_async(
        view.write(
            params.namespace.strip(),
            params.key.strip(),
            dict(params.value),
            policy=params.policy,
        )
    )
    return MemoryWriteOutput(
        namespace=params.namespace.strip(),
        key=params.key.strip(),
        written=True,
    )


def memory_list_keys(ctx: ToolWiringContext, params: MemoryListKeysInput) -> MemoryListKeysOutput:
    view = _require_memory_view(ctx)
    records = run_async(view.list(params.namespace.strip(), params.prefix))
    keys: list[MemoryKeyRecord] = []
    for record in records:
        if isinstance(record, TaskMemoryRecord):
            keys.append(_to_key_record(record))
        elif isinstance(record, dict):
            keys.append(
                MemoryKeyRecord(
                    key=str(record.get("key", "")),
                    record_id=str(record.get("record_id", "")),
                    updated_at_utc=str(record.get("updated_at_utc", "")),
                )
            )
    return MemoryListKeysOutput(
        namespace=params.namespace.strip(),
        prefix=params.prefix,
        keys=keys,
        total=len(keys),
    )


def _value_matches_query(value: dict, query: str) -> bool:
    needle = query.lower()
    for key, item in value.items():
        if needle in str(key).lower():
            return True
        if needle in str(item).lower():
            return True
    return False


def memory_search(ctx: ToolWiringContext, params: MemorySearchInput) -> MemorySearchOutput:
    view = _require_memory_view(ctx)
    records = run_async(view.list(params.namespace.strip(), params.prefix))
    query = params.query.strip()
    matches: list[MemorySearchMatch] = []
    for record in records:
        key = ""
        if isinstance(record, TaskMemoryRecord):
            key = record.key
        elif isinstance(record, dict):
            key = str(record.get("key") or "")
        else:
            continue
        if query.lower() not in key.lower():
            value = run_async(view.read(params.namespace.strip(), key)) or {}
            if not _value_matches_query(dict(value), query):
                continue
        else:
            value = run_async(view.read(params.namespace.strip(), key)) or {}
        matches.append(MemorySearchMatch(key=key, value=dict(value)))
        if len(matches) >= params.limit:
            break
    return MemorySearchOutput(
        namespace=params.namespace.strip(),
        query=query,
        matches=matches,
        total=len(matches),
    )


def memory_delete_key(ctx: ToolWiringContext, params: MemoryDeleteKeyInput) -> MemoryDeleteKeyOutput:
    view = _require_memory_view(ctx)
    deleted = run_async(view.delete(params.namespace.strip(), params.key.strip()))
    return MemoryDeleteKeyOutput(
        namespace=params.namespace.strip(),
        key=params.key.strip(),
        deleted=bool(deleted),
    )


def _require_memory_control_plane(ctx: ToolWiringContext) -> MemoryControlPlane:
    plane = ctx.extras.get("memory_control_plane")
    if not isinstance(plane, MemoryControlPlane):
        raise MemoryControlAccessDenied("memory_control_plane_not_configured")
    return plane


def _session_manager_from_context(ctx: ToolWiringContext):
    manager = ctx.extras.get("session_manager")
    if manager is None:
        raise RuntimeError("session_manager_not_configured")
    return manager


def memory_semantic_search(
    ctx: ToolWiringContext,
    params: MemorySemanticSearchInput,
) -> MemorySemanticSearchOutput:
    """Unified semantic search across LTM vector index and episodic session index."""
    query = params.query.strip()
    user_id = params.user_id.strip()
    if not query:
        return MemorySemanticSearchOutput(used=False, reason="empty_query")

    hits: list[MemorySemanticHit] = []
    episodic_requested = params.include_episodic and bool(params.session_id.strip())
    if params.include_ltm or episodic_requested:
        run_tenant = run_bound_tenant_id(ctx, params.tenant_id)
        identity = trusted_request_identity(ctx)
        if identity is None or not (identity.user_id or "").strip():
            raise MemoryControlAccessDenied("trusted request identity required")
        if identity.tenant_id != run_tenant:
            raise RunTenantRefusedError(RUN_TENANT_MISMATCH)
        _assert_tool_user_matches_identity(user_id, identity)

    if params.include_ltm:
        plane = _require_memory_control_plane(ctx)
        scope = user_memory_scope(identity)
        recall = run_async(
            plane.recall(
                identity,
                scope,
                MemoryControlRecallRequest(query=query, top_k=params.top_k),
            )
        )
        for item in recall.items:
            hits.append(
                MemorySemanticHit(
                    source="ltm",
                    entry_id=item.entry_id,
                    content=item.content,
                    kind=item.kind.value,
                    score=float(item.score or 0.0),
                )
            )

    if episodic_requested:
        session_manager = _session_manager_from_context(ctx)
        episodic = run_async(
            session_manager.search_session_semantic_recall(
                tenant_id=run_tenant,
                session_id=params.session_id.strip(),
                user_id=(identity.user_id or "").strip(),
                query=query,
                top_k=params.top_k,
                include_cross_session=params.include_cross_session_episodic,
            )
        )
        for row in episodic:
            hits.append(
                MemorySemanticHit(
                    source="episodic",
                    entry_id=str(row.get("message_id") or ""),
                    content=str(row.get("text") or ""),
                    score=float(row.get("score") or 0.0),
                    session_id=str(row.get("session_id") or ""),
                    role=str(row.get("role") or ""),
                )
            )

    hits.sort(key=lambda item: item.score, reverse=True)
    trimmed = hits[: params.top_k]
    return MemorySemanticSearchOutput(
        used=bool(trimmed),
        hits=trimmed,
        reason="hits" if trimmed else "no_hits",
    )

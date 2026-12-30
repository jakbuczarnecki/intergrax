# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.document.contracts import (
    DocumentParseInput,
    DocumentParseOutput,
    DocumentParsePreviewInput,
    DocumentParsePreviewOutput,
)
from intergrax.tools.providers.document.service import document_parse, document_parse_preview
from intergrax.tools.providers.filesystem.allowlist import require_read_allowlist_roots, resolve_allowed_path
from intergrax.tools.tool_executor import InModelT, OutModelT


class _AllowlistedSourceHandler(ServiceToolHandler[InModelT, OutModelT]):
    """``source_path`` is confined to the wired read allowlist; without one nothing is parsed."""

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        ctx = effective_wiring_for_request(request, self._ctx)
        path = resolve_allowed_path(
            request.input.model_dump()["source_path"],
            require_read_allowlist_roots(ctx.read_allowlist_roots),
        )
        service = type(self)._service
        return service(ctx, request.input.model_copy(update={"source_path": str(path)}))


class DocumentParseHandler(_AllowlistedSourceHandler[DocumentParseInput, DocumentParseOutput]):
    _service = document_parse


class DocumentParsePreviewHandler(_AllowlistedSourceHandler[DocumentParsePreviewInput, DocumentParsePreviewOutput]):
    _service = document_parse_preview

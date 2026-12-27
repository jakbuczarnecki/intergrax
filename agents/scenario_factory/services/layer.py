# © Artur Czarnecki. All rights reserved.

"""The one service layer that every door calls (H1, H9, PC-2, PC-3)."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

from ..canonical import canonical_json_bytes
from ..contracts import SfxRecord
from .artifacts import load_artifact, load_draft
from .catalog import CANONICALIZE, CORE_CATALOG, SHOW, VALIDATE, OperationCatalog
from .errors import SfxError, SfxPolicyError
from .policy import SfxRequestContext, authorize


@dataclass(frozen=True, slots=True)
class SfxResult:
    """Outcome of one operation; ``record`` and ``canonical_bytes`` depend on the operation."""

    operation_id: str
    schema_id: str
    canonical_digest: str
    record: dict[str, Any] | None = None
    canonical_bytes: bytes | None = None


@dataclass(frozen=True, slots=True)
class OperationHandler:
    """``load`` turns bytes into the input; exactly one of ``run`` and ``run_as`` acts on it.

    ``run`` takes an artifact after tenant reconciliation. ``run_as`` takes a command that
    carries no tenant; its handler scopes every effect by the caller's context.
    """

    load: Callable[[bytes], Any]
    run: Callable[[Any], SfxResult] | None = None
    run_as: Callable[[Any, SfxRequestContext], SfxResult] | None = None

    def __post_init__(self) -> None:
        if (self.run is None) == (self.run_as is None):
            raise ValueError("a handler has exactly one of run and run_as")


def _validate(record: SfxRecord) -> SfxResult:
    return SfxResult(VALIDATE.operation_id, record.SCHEMA_ID, record.canonical_digest)


def _show(record: SfxRecord) -> SfxResult:
    return SfxResult(
        SHOW.operation_id,
        record.SCHEMA_ID,
        record.canonical_digest,
        record=record.model_dump(mode="json", by_alias=True),
    )


def _canonicalize(record: SfxRecord) -> SfxResult:
    return SfxResult(
        CANONICALIZE.operation_id,
        record.SCHEMA_ID,
        record.canonical_digest,
        canonical_bytes=canonical_json_bytes(record),
    )


CORE_HANDLERS: Final[Mapping[str, OperationHandler]] = {
    VALIDATE.operation_id: OperationHandler(load_artifact, _validate),
    SHOW.operation_id: OperationHandler(load_artifact, _show),
    CANONICALIZE.operation_id: OperationHandler(load_draft, _canonicalize),
}


def _reconcile_tenant(record: SfxRecord, context: SfxRequestContext) -> None:
    """Refuse an artifact of another tenant than the caller's (fail closed)."""
    if context.tenant_id is not None and record.model_dump(mode="json").get("tenant_id") != context.tenant_id:
        raise SfxPolicyError(
            "sfx.policy.tenant_mismatch",
            "the artifact belongs to another tenant",
            pointer="/tenant_id",
        )


class SfxServiceLayer:
    """Authorizes, then runs one catalog operation. Doors parse transport and render."""

    def __init__(
        self,
        catalog: OperationCatalog = CORE_CATALOG,
        handlers: Mapping[str, OperationHandler] = CORE_HANDLERS,
    ) -> None:
        unmatched = {operation.operation_id for operation in catalog.operations} ^ set(handlers)
        if unmatched:
            raise ValueError(f"catalog and handlers differ: {sorted(unmatched)}")
        self._catalog = catalog
        self._handlers = dict(handlers)

    @property
    def catalog(self) -> OperationCatalog:
        return self._catalog

    def invoke(self, operation_id: str, content: bytes, context: SfxRequestContext) -> SfxResult:
        """Run ``operation_id`` on ``content``; raises :class:`SfxError`."""
        try:
            operation = self._catalog.get(operation_id)
        except KeyError as error:
            raise SfxError("sfx.operation.unknown", "no such operation") from error
        if context.door == "CLI" and (not operation.offline or operation.writes_shared_state):
            raise SfxPolicyError("sfx.policy.offline_forbidden", "not available offline; use the API or MCP door")
        authorize(context, operation_level=operation.level)
        if context.mode not in operation.modes:
            raise SfxPolicyError("sfx.policy.mode_not_allowed", "the operation is not offered in this mode")
        handler = self._handlers[operation_id]
        record = handler.load(content)
        if handler.run_as is not None:
            return handler.run_as(record, context)
        _reconcile_tenant(record, context)
        assert handler.run is not None
        return handler.run(record)

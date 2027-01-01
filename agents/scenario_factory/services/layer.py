# © Artur Czarnecki. All rights reserved.

"""The one service layer that every door calls (H1, H9, PC-2, PC-3)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import Any, Final

from pydantic import BaseModel

from ..canonical import canonical_json_bytes
from ..contracts import SfxRecord
from ..intake.secrets import content_holds_secret, holds_secret_value, is_secret_reference
from ..proof_level import ProofLevelRefused, require_proven, require_proven_bytes
from .artifacts import MAX_INPUT_BYTES, load_artifact, load_draft
from .catalog import CANONICALIZE, CORE_CATALOG, SHOW, VALIDATE, OperationCatalog, SfxOperation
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

    def __post_init__(self) -> None:
        """Every door gets its output from here, so nothing leaves above its proof level."""
        if self.record is not None:
            require_proven(self.schema_id, self.record)
        if self.canonical_bytes is not None:
            require_proven_bytes(self.schema_id, self.canonical_bytes)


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

    #: Fills input members the caller may omit, before ``load``.
    complete: Callable[[bytes, SfxRequestContext], bytes] | None = None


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


def _caller_scope(record: BaseModel, context: SfxRequestContext) -> SfxRequestContext:
    """A payload may name the caller's tenant and one workspace; it never changes the identity."""
    payload = record.model_dump(mode="json")
    if "tenant_id" in payload and context.tenant_id is not None and payload["tenant_id"] != context.tenant_id:
        raise SfxPolicyError("sfx.policy.tenant_mismatch", "the input names another tenant", pointer="/tenant_id")
    declared = payload.get("workspace_id")
    if declared is None:
        return context
    if context.workspace_id is not None and context.workspace_id != declared:
        raise SfxPolicyError(
            "sfx.policy.workspace_mismatch", "the input names another workspace", pointer="/workspace_id"
        )
    return context.model_copy(update={"workspace_id": declared})


#: Members that name the value beside them, as in ``{"name": "password", "value": "..."}``.
_NAMING: Final = ("name", "key", "field", "label", "parameter", "id")
_NAMED: Final = ("value", "values", "default", "example")


def _texts(node: object, name: str, labels: tuple[str, ...] = ()) -> Iterator[tuple[str, str]]:
    """Every string value and member name, each with the name of the member that holds it.

    A value is also given as ``name=value``: the name alone may tell that it is a credential.
    ``labels`` name the value from beside it and hold for everything below, until nearer ones do.
    A reference to a secret is given without a name, so only the credential formats refuse it.
    The content of an uploaded source is left out; intake screens it decoded.
    """
    if isinstance(node, str):
        if is_secret_reference(node):
            yield "", node
            return
        for known in (name, *labels):
            yield known, node
            # Without the name beside it: the added text would make a short word look random.
            yield "", f"{known}={node}"
    elif isinstance(node, int) and not isinstance(node, bool):
        for known in (name, *labels):
            yield "", f"{known}={node}"
    elif isinstance(node, Mapping):
        nearest = tuple(node[member] for member in _NAMING if isinstance(node.get(member), str)) or labels
        for member, value in node.items():
            if (name, member) != ("sources", "content_base64"):
                yield name, str(member)
                yield from _texts(value, str(member), nearest if member in _NAMED else labels)
    elif isinstance(node, (list, tuple)):
        # A credential split over neighbouring items is still written down.
        # One item is no split, and it is read below.
        texts = [value for value in node if isinstance(value, str)]
        for separator in (" ", "") if len(texts) > 1 else ():
            for known in (name, *labels):
                yield known, separator.join(texts)
        for value in node:
            yield from _texts(value, name, labels)


def _refuse_secrets(record: BaseModel) -> None:
    """Records are immutable, so a credential is refused before anything is stored; it is never echoed."""
    for name, value in record.model_dump(mode="json").items():
        if any(
            holds_secret_value(text, field_name=member) or content_holds_secret(text.encode("utf-8", errors="replace"))
            for member, text in _texts(value, name)
        ):
            raise SfxPolicyError("sfx.policy.secret_value", "the input holds a secret value", pointer=f"/{name}")


class SfxServiceLayer:
    """Authorizes, then runs one catalog operation. Doors parse transport and render."""

    def __init__(
        self,
        catalog: OperationCatalog = CORE_CATALOG,
        handlers: Mapping[str, OperationHandler] = CORE_HANDLERS,
        guard: Callable[[SfxOperation, SfxRequestContext], None] | None = None,
    ) -> None:
        """``guard`` checks access of the caller to the workspace of a ``run_as`` operation."""
        unmatched = {operation.operation_id for operation in catalog.operations} ^ set(handlers)
        if unmatched:
            raise ValueError(f"catalog and handlers differ: {sorted(unmatched)}")
        self._catalog = catalog
        self._handlers = dict(handlers)
        self._guard = guard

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
        if len(content) > MAX_INPUT_BYTES:
            raise SfxError("sfx.input.too_large", f"input exceeds {MAX_INPUT_BYTES} bytes")
        handler = self._handlers[operation_id]
        if handler.complete is not None:
            content = handler.complete(content, context)
        record = handler.load(content)
        try:
            return self._run(operation, handler, record, context)
        except ProofLevelRefused as refused:
            raise SfxError(refused.code, refused.message) from refused

    def _run(
        self, operation: SfxOperation, handler: OperationHandler, record: Any, context: SfxRequestContext
    ) -> SfxResult:
        if handler.run_as is not None:
            scoped = _caller_scope(record, context)
            if self._guard is not None:
                self._guard(operation, scoped)
            if operation.writes_shared_state:
                _refuse_secrets(record)
            return handler.run_as(record, scoped)
        _reconcile_tenant(record, context)
        assert handler.run is not None
        return handler.run(record)

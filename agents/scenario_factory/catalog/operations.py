# © Artur Czarnecki. All rights reserved.

"""Catalog operations for ``OperationCatalog.extended`` and their service handlers.

A request is one sealed record naming its tenant and workspace, so the service layer
reconciles the tenant. The acting principal and the clock come from the composing host,
never from the request. The offline door is refused for all of them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Annotated, Any, ClassVar, Final, Literal

from pydantic import ValidationError

from ..canonical import CanonicalizationError, canonical_digest, parse_json_strict
from ..contracts import Door, Identifier, PrincipalRef, SemVer, SfxRecord
from ..contracts.base import bounded
from ..persistence import SfxPersistenceError, SfxScope
from ..services import MAX_INPUT_BYTES, OperationHandler, SfxError, SfxOperation, SfxResult
from .errors import CatalogError
from .reuse import ScenarioReuse
from .service import ScenarioCatalog

ActorSource = Callable[[], PrincipalRef]
Clock = Callable[[], datetime]


class CatalogListRequest(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.catalog_list_request.v1"

    schema_version: Literal["sfx.catalog_list_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    tag: Annotated[str, bounded(200)] | None


class CatalogLookupRequest(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.catalog_lookup_request.v1"

    schema_version: Literal["sfx.catalog_lookup_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    package_id: Identifier
    package_version: SemVer


class ScenarioCloneRequest(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.scenario_clone_request.v1"

    schema_version: Literal["sfx.scenario_clone_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    package_id: Identifier
    package_version: SemVer
    scenario_id: Identifier
    work_item_id: Identifier
    door: Door


def _operation(operation_id: str, *, writes: bool) -> SfxOperation:
    return SfxOperation(
        operation_id=operation_id,
        level="L1" if writes else "L0",
        modes=("ASSISTED", "MANUAL"),
        offline=False,
        writes_shared_state=writes,
    )


CATALOG_LIST: Final = _operation("sfx.catalog_list", writes=False)
CATALOG_LOOKUP: Final = _operation("sfx.catalog_lookup", writes=False)
SCENARIO_CLONE: Final = _operation("sfx.scenario_clone", writes=True)
CATALOG_OPERATIONS: Final = (CATALOG_LIST, CATALOG_LOOKUP, SCENARIO_CLONE)


def request_loader[R: SfxRecord](request_type: type[R]) -> Callable[[bytes], SfxRecord]:
    """Strict bytes to ``request_type``; refusals never echo input values."""

    def _load(content: bytes) -> SfxRecord:
        if len(content) > MAX_INPUT_BYTES:
            raise SfxError("sfx.input.too_large", f"input exceeds {MAX_INPUT_BYTES} bytes")
        try:
            data = parse_json_strict(content)
            return request_type.model_validate_json(json.dumps(data)).verify_digest()
        except CanonicalizationError as error:
            raise SfxError(error.code, "the request has no valid canonical form") from error
        except (ValidationError, RecursionError, ValueError) as error:
            raise SfxError("sfx.validation.failed", "the request is invalid") from error

    return _load


def request_handler[R: SfxRecord](request_type: type[R], run: Callable[[R], SfxResult]) -> OperationHandler:
    """Handler that renders the typed refusals of this package as ``sfx.error``."""

    def _run(record: SfxRecord) -> SfxResult:
        if not isinstance(record, request_type):
            raise SfxError("sfx.validation.failed", "the request is of another kind")
        try:
            return run(record)
        except SfxPersistenceError as error:
            raise SfxError(error.code, "the store refused the request") from error
        except CatalogError as error:
            raise SfxError(error.code, error.message) from error

    return OperationHandler(request_loader(request_type), _run)


def result(operation: SfxOperation, request: SfxRecord, body: dict[str, Any]) -> SfxResult:
    return SfxResult(operation.operation_id, request.SCHEMA_ID, canonical_digest(body), record=body)


def catalog_handlers(
    catalog: ScenarioCatalog, reuse: ScenarioReuse, *, actor: ActorSource, clock: Clock
) -> Mapping[str, OperationHandler]:
    def _list(request: CatalogListRequest) -> SfxResult:
        scope = SfxScope(request.tenant_id, request.workspace_id)
        entries = [item.model_dump(mode="json") for item in catalog.entries(scope, tag=request.tag)]
        return result(CATALOG_LIST, request, {"entries": entries})

    def _lookup(request: CatalogLookupRequest) -> SfxResult:
        scope = SfxScope(request.tenant_id, request.workspace_id)
        entry = catalog.lookup(scope, request.package_id, request.package_version)
        if entry is None:
            raise CatalogError("no such catalog entry", code="sfx.catalog.not_found")
        return result(CATALOG_LOOKUP, request, entry.model_dump(mode="json"))

    def _clone(request: ScenarioCloneRequest) -> SfxResult:
        cloned = reuse.clone(
            SfxScope(request.tenant_id, request.workspace_id),
            package_id=request.package_id,
            package_version=request.package_version,
            scenario_id=request.scenario_id,
            work_item_id=request.work_item_id,
            door=request.door,
            actor=actor(),
            at=clock(),
        )
        return result(SCENARIO_CLONE, request, cloned.lineage.model_dump(mode="json"))

    return {
        CATALOG_LIST.operation_id: request_handler(CatalogListRequest, _list),
        CATALOG_LOOKUP.operation_id: request_handler(CatalogLookupRequest, _lookup),
        SCENARIO_CLONE.operation_id: request_handler(ScenarioCloneRequest, _clone),
    }

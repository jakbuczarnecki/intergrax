# © Artur Czarnecki. All rights reserved.

"""Catalog operations for ``OperationCatalog.extended`` and their service handlers.

A request is one sealed record naming its tenant and workspace, so the service layer
reconciles the tenant. The acting principal and the clock come from the composing host,
never from the request, and a request that names a door names the one it came through.
The offline door is refused for all of them.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from datetime import datetime
from typing import Annotated, Any, ClassVar, Final, Literal

from pydantic import ValidationError

from ..canonical import CanonicalizationError, canonical_digest, parse_json_strict
from ..contracts import ArtifactVersionRef, Door, Identifier, PrincipalRef, SemVer, SfxRecord
from ..contracts.base import ArrayOf, bounded, sorted_set
from ..contracts.records import CatalogTags
from ..persistence import SfxPersistenceError, SfxScope
from ..services import MAX_INPUT_BYTES, OperationHandler, SfxError, SfxOperation, SfxPolicyError, SfxResult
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
    #: Retired entries stay readable; without this only listed and deprecated ones are answered.
    include_retired: bool


class CatalogLookupRequest(SfxRecord):
    SCHEMA_ID: ClassVar[str] = "sfx.catalog_lookup_request.v1"

    schema_version: Literal["sfx.catalog_lookup_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    package_id: Identifier
    package_version: SemVer


class CatalogListPackageRequest(SfxRecord):
    """Lists the package a sandbox certification names; the record carries its job, package and blueprint."""

    SCHEMA_ID: ClassVar[str] = "sfx.catalog_list_package_request.v1"

    schema_version: Literal["sfx.catalog_list_package_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    scenario_id: Identifier
    qualification_record_ref: ArtifactVersionRef
    title: Annotated[str, bounded(200)]
    summary: Annotated[str, bounded(2000)]
    tags: CatalogTags


class CatalogSetStateRequest(SfxRecord):
    """Deprecates or retires one listed package version; ``retired`` is final."""

    SCHEMA_ID: ClassVar[str] = "sfx.catalog_set_state_request.v1"

    schema_version: Literal["sfx.catalog_set_state_request.v1"]
    tenant_id: Identifier
    workspace_id: Identifier
    package_id: Identifier
    package_version: SemVer
    state: Literal["deprecated", "retired"]
    reason: Annotated[str, bounded(1000)]
    replacement_package_id: Identifier | None
    #: Retiring a package that others use: exactly the scenarios the refusal named.
    accepted_dependents: Annotated[ArrayOf[Identifier], sorted_set()] | None = None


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
CATALOG_LIST_PACKAGE: Final = _operation("sfx.catalog_list_package", writes=True)
CATALOG_SET_STATE: Final = _operation("sfx.catalog_set_state", writes=True)
SCENARIO_CLONE: Final = _operation("sfx.scenario_clone", writes=True)
CATALOG_OPERATIONS: Final = (CATALOG_LIST, CATALOG_LOOKUP, CATALOG_LIST_PACKAGE, CATALOG_SET_STATE, SCENARIO_CLONE)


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
    catalog: ScenarioCatalog, reuse: ScenarioReuse, *, actor: ActorSource, clock: Clock, door: Door
) -> Mapping[str, OperationHandler]:
    def _list(request: CatalogListRequest) -> SfxResult:
        scope = SfxScope(request.tenant_id, request.workspace_id)
        found = catalog.entries(scope, tag=request.tag, include_retired=request.include_retired)
        return result(CATALOG_LIST, request, {"entries": [item.model_dump(mode="json") for item in found]})

    def _lookup(request: CatalogLookupRequest) -> SfxResult:
        scope = SfxScope(request.tenant_id, request.workspace_id)
        entry = catalog.lookup(scope, request.package_id, request.package_version)
        if entry is None:
            raise CatalogError("no such catalog entry", code="sfx.catalog.not_found")
        return result(CATALOG_LOOKUP, request, entry.model_dump(mode="json"))

    def _list_package(request: CatalogListPackageRequest) -> SfxResult:
        entry = catalog.list_package(
            SfxScope(request.tenant_id, request.workspace_id),
            scenario_id=request.scenario_id,
            qualification_record_ref=request.qualification_record_ref,
            title=request.title,
            summary=request.summary,
            tags=request.tags,
            actor=actor(),
            at=clock(),
        )
        return result(CATALOG_LIST_PACKAGE, request, entry.model_dump(mode="json"))

    def _set_state(request: CatalogSetStateRequest) -> SfxResult:
        entry = catalog.set_listing_state(
            SfxScope(request.tenant_id, request.workspace_id),
            package_id=request.package_id,
            package_version=request.package_version,
            state=request.state,
            reason=request.reason,
            replacement_package_id=request.replacement_package_id,
            accepted_dependents=tuple(request.accepted_dependents or ()),
            actor=actor(),
            at=clock(),
        )
        return result(CATALOG_SET_STATE, request, entry.model_dump(mode="json"))

    def _clone(request: ScenarioCloneRequest) -> SfxResult:
        if request.door != door:
            raise SfxPolicyError("sfx.policy.door_mismatch", "the request names another door")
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
        CATALOG_LIST_PACKAGE.operation_id: request_handler(CatalogListPackageRequest, _list_package),
        CATALOG_SET_STATE.operation_id: request_handler(CatalogSetStateRequest, _set_state),
        SCENARIO_CLONE.operation_id: request_handler(ScenarioCloneRequest, _clone),
    }

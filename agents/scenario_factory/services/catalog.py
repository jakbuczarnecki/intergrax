# © Artur Czarnecki. All rights reserved.

"""Operation catalog of MANUAL and ASSISTED work, with stable digests (R2-W3-05).

A later task adds an operation by extending the catalog and registering its handler in the
service layer; every door then sees the same entry.
"""

from __future__ import annotations

from typing import Annotated, Final

from ..canonical import canonical_digest
from ..contracts import ArrayOf, AuthorityLevel, SfxContractModel
from ..contracts.base import matching, sorted_set
from .policy import Mode

#: One version constant shared by the CLI, API v1 and the MCP tool set (PC-6).
SFX_API_VERSION: Final = "1.0.0"


class SfxOperation(SfxContractModel):
    """Door-independent description of one service operation."""

    operation_id: Annotated[str, matching(r"^sfx\.[a-z][a-z_]*$")]
    level: AuthorityLevel
    modes: Annotated[ArrayOf[Mode], sorted_set()]
    #: Usable by the offline CLI on local files.
    offline: bool
    #: Writes a shared store (never offline).
    writes_shared_state: bool

    def digest(self) -> str:
        return canonical_digest(self)


class OperationCatalog(SfxContractModel):
    """Immutable, id-ordered set of operations."""

    catalog_version: str
    operations: Annotated[ArrayOf[SfxOperation], sorted_set("operation_id")]

    def get(self, operation_id: str) -> SfxOperation:
        for operation in self.operations:
            if operation.operation_id == operation_id:
                return operation
        raise KeyError(operation_id)

    def extended(self, *operations: SfxOperation) -> OperationCatalog:
        """New catalog with ``operations`` added; a duplicate id is refused."""
        return OperationCatalog(
            catalog_version=self.catalog_version,
            operations=(*self.operations, *operations),
        )

    def digest(self) -> str:
        return canonical_digest(self)


def _local_read(operation_id: str) -> SfxOperation:
    return SfxOperation(
        operation_id=operation_id,
        level="L0",
        modes=("ASSISTED", "MANUAL"),
        offline=True,
        writes_shared_state=False,
    )


VALIDATE: Final = _local_read("sfx.validate")
SHOW: Final = _local_read("sfx.show")
CANONICALIZE: Final = _local_read("sfx.canonicalize")

CORE_CATALOG: Final = OperationCatalog(catalog_version=SFX_API_VERSION, operations=(VALIDATE, SHOW, CANONICALIZE))

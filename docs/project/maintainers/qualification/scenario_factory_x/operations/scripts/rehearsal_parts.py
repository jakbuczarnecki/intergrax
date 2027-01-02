# © Artur Czarnecki. All rights reserved.

"""Stand-ins of a rehearsal on synthetic data. None of them is used on a real factory."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from intergrax.integrations.contracts.document_store import DocumentStore


@dataclass
class StandInRuntime:
    tenant_id: str

    def close(self) -> None:
        pass


class StandInBuilder:
    """Composes nothing: a real host hands in its builder over the platform scenario runtime."""

    def build(self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore) -> StandInRuntime:
        return StandInRuntime(tenant_id)


def stand_in_builder() -> StandInBuilder:
    return StandInBuilder()

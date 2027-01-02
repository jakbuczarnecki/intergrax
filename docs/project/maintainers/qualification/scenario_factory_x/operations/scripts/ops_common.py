# © Artur Czarnecki. All rights reserved.

"""Opens the stores of one factory data directory for the runbook scripts.

The layout is the one of the Scenario Studio host: Collaborative Work records in SQLite, content in the
platform filesystem object storage, suspension state and start jobs in the PostgreSQL document store.
A deployment with another integration profile needs its own version of :func:`open_stores`.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[7]
sys.path.insert(0, str(REPO_ROOT))

from agents.scenario_factory.contracts import PrincipalRef  # noqa: E402
from agents.scenario_factory.intake.errors import IntakeRefused  # noqa: E402
from agents.scenario_factory.persistence import SfxArtifactStore, SfxScope  # noqa: E402
from agents.scenario_factory.persistence.errors import SfxPersistenceError  # noqa: E402
from intergrax.collaborative_work.content_storage import ObjectStorageArtifactContentStore  # noqa: E402
from intergrax.collaborative_work.persistence import open_sqlite_collaborative_work_repositories  # noqa: E402
from intergrax.integrations.contracts.base import IntegrationCategory  # noqa: E402
from intergrax.integrations.contracts.binding import IntegrationBinding  # noqa: E402
from intergrax.integrations.contracts.document_store import ConditionalDocumentStore  # noqa: E402
from intergrax.integrations.contracts.object_storage import ConditionalObjectStorage  # noqa: E402
from intergrax.integrations.providers.document_store.postgresql import (  # noqa: E402
    create_postgresql_document_store,
)
from intergrax.integrations.providers.object_storage.filesystem.manifest import MANIFEST  # noqa: E402
from intergrax.integrations.providers.object_storage.filesystem.register import (  # noqa: E402
    register_filesystem_integration,
)
from intergrax.integrations.providers.relational_store.postgresql.config import (  # noqa: E402
    ENV_POSTGRESQL_DSN,
    ENV_POSTGRESQL_HOST,
    PostgreSQLIntegrationConfig,
)
from intergrax.integrations.registry.factory import resolve  # noqa: E402
from intergrax.integrations.registry.profile import IntegrationProfile  # noqa: E402

DEFAULT_SCHEMA = "scenario_studio"


def clock() -> datetime:
    return datetime.now(UTC)


def person(name: str) -> PrincipalRef:
    """The operator as typed on the command line; these scripts do not authenticate anyone."""
    return PrincipalRef(principal_id=name, actor_kind="HUMAN")


def parser(description: str) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=description)
    result.add_argument("--data", required=True, type=Path, help="data directory of the factory host")
    result.add_argument("--tenant", required=True)
    result.add_argument("--workspace", required=True)
    return result


@dataclass(frozen=True, slots=True)
class Stores:
    scope: SfxScope
    records: SfxArtifactStore
    content: ObjectStorageArtifactContentStore
    objects: ConditionalObjectStorage
    documents: ConditionalDocumentStore


def _object_storage(data: Path) -> ConditionalObjectStorage:
    root = str(data / "objects")
    if os.name == "nt":
        root = "\\\\?\\" + root
    profile = IntegrationProfile(
        object_storage=IntegrationBinding.from_manifest(MANIFEST),
        options={MANIFEST.slug: {"root_dir": root, "prefix": ""}},
    )
    register_filesystem_integration(override=True)
    storage = resolve(IntegrationCategory.OBJECT_STORAGE, profile=profile)
    if not isinstance(storage, ConditionalObjectStorage):
        raise SystemExit("the filesystem object storage does not offer conditional writes")
    return storage


def _document_store() -> ConditionalDocumentStore:
    if not any(os.environ.get(name, "").strip() for name in (ENV_POSTGRESQL_DSN, ENV_POSTGRESQL_HOST)):
        raise SystemExit(f"set {ENV_POSTGRESQL_DSN} or {ENV_POSTGRESQL_HOST} to the server of the factory host")
    schema = PostgreSQLIntegrationConfig.from_env().tenant_schema or DEFAULT_SCHEMA
    return create_postgresql_document_store(tenant_schema=schema)


@contextmanager
def open_stores(arguments: argparse.Namespace, *, create: bool = False) -> Iterator[Stores]:
    data = arguments.data.resolve()
    database = data / "collaborative_work.sqlite"
    if not create and not database.is_file():
        raise SystemExit(f"{database} is not there; --data must name the data directory of the host")
    data.mkdir(parents=True, exist_ok=True)
    documents = _document_store()
    repositories = open_sqlite_collaborative_work_repositories(str(database))
    objects = _object_storage(data)
    content = ObjectStorageArtifactContentStore(objects)
    records = SfxArtifactStore(
        work_items=repositories.shared_work.work_item,
        artifacts=repositories.artifacts.artifact,
        versions=repositories.artifacts.version,
        publication=repositories.artifacts.publication,
        content=content,
        decision_bindings=repositories.shared_work.decision_binding,
    )
    try:
        yield Stores(SfxScope(arguments.tenant, arguments.workspace), records, content, objects, documents)
    finally:
        repositories.close()


def run(main: Callable[[], None]) -> None:
    """A coded refusal of the factory is the answer: print it and exit 2."""
    try:
        main()
    except (ValueError, IntakeRefused, SfxPersistenceError) as refusal:
        print(f"REFUSED {refusal}", file=sys.stderr)
        raise SystemExit(2) from refusal
    except OSError as error:
        print(f"CANNOT_ACCESS {error}", file=sys.stderr)
        raise SystemExit(3) from error

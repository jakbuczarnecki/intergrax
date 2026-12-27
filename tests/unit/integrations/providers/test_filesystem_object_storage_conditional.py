# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Atomic create of the filesystem object storage (``ConditionalObjectStorage``)."""

from __future__ import annotations

import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from intergrax.collaborative_work.content_storage import (
    GetArtifactContentRequest,
    ObjectStorageArtifactContentStore,
    StoreArtifactContentRequest,
)
from intergrax.integrations._shared.catalog_object_storage import CatalogObjectStorage
from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.object_storage import ConditionalObjectStorage
from intergrax.integrations.providers.object_storage.azure_blob.integration import AzureBlobObjectStorageIntegration
from intergrax.integrations.providers.object_storage.filesystem.bundle import create_filesystem_object_storage
from intergrax.integrations.providers.object_storage.gcs.integration import GcsObjectStorageIntegration
from intergrax.integrations.providers.object_storage.minio.integration import MinioObjectStorageIntegration
from intergrax.integrations.providers.object_storage.s3.integration import S3ObjectStorageIntegration

pytestmark = pytest.mark.unit

_PROCESS_WRITER = """
import sys
from intergrax.integrations.providers.object_storage.filesystem.bundle import create_filesystem_object_storage

store = create_filesystem_object_storage(root_dir=sys.argv[1])
print(store.put_if_absent("k.bin", sys.argv[2].encode(), metadata={"by": sys.argv[2]}))
"""


def _files(root: Path) -> list[str]:
    return sorted(path.name for path in root.rglob("*") if path.is_file() and path.name != ".put_if_absent.lock")


def test_provider_claims_atomic_create(tmp_path: Path) -> None:
    assert isinstance(create_filesystem_object_storage(root_dir=str(tmp_path)), ConditionalObjectStorage)


@pytest.mark.parametrize(
    "storage_class",
    [
        CatalogObjectStorage,
        AzureBlobObjectStorageIntegration,
        GcsObjectStorageIntegration,
        MinioObjectStorageIntegration,
        S3ObjectStorageIntegration,
    ],
)
def test_other_providers_do_not_claim_it(storage_class: type) -> None:
    assert not issubclass(storage_class, ConditionalObjectStorage)


def test_create_then_conflict_keeps_body_and_metadata(tmp_path: Path) -> None:
    store = create_filesystem_object_storage(root_dir=str(tmp_path))
    assert store.put_if_absent("a/b.bin", b"first", content_type="text/plain", metadata={"by": "first"}) is True
    assert store.put_if_absent("a/b.bin", b"second", content_type="text/csv", metadata={"by": "second"}) is False
    stored = store.get("a/b.bin")
    assert stored is not None
    assert (stored.body, stored.content_type, stored.metadata) == (b"first", "text/plain", {"by": "first"})
    assert _files(tmp_path) == ["b.bin", "b.bin.meta.json"]


def test_object_written_by_put_is_not_replaced(tmp_path: Path) -> None:
    store = create_filesystem_object_storage(root_dir=str(tmp_path))
    store.put("a.txt", b"put", metadata={"by": "put"})
    assert store.put_if_absent("a.txt", b"later", metadata={"by": "later"}) is False
    stored = store.get("a.txt")
    assert stored is not None and stored.body == b"put" and stored.metadata == {"by": "put"}


def test_metadata_left_by_an_interrupted_create_is_replaced(tmp_path: Path) -> None:
    (tmp_path / "a.txt.meta.json").write_text('{"metadata": {"by": "crashed"}}', encoding="utf-8")
    store = create_filesystem_object_storage(root_dir=str(tmp_path))
    assert store.get("a.txt") is None
    assert store.put_if_absent("a.txt", b"body", metadata={"by": "next"}) is True
    stored = store.get("a.txt")
    assert stored is not None and stored.metadata == {"by": "next"}


def test_concurrent_threads_have_one_winner(tmp_path: Path) -> None:
    store = create_filesystem_object_storage(root_dir=str(tmp_path))
    writers = range(16)

    def _write(writer: int) -> bool:
        return store.put_if_absent("k.bin", str(writer).encode() * 4096, metadata={"by": str(writer)})

    with ThreadPoolExecutor(max_workers=len(writers)) as pool:
        results = list(pool.map(_write, writers))

    assert results.count(True) == 1
    winner = results.index(True)
    stored = store.get("k.bin")
    assert stored is not None
    assert stored.body == str(winner).encode() * 4096
    assert stored.metadata == {"by": str(winner)}
    assert _files(tmp_path) == ["k.bin", "k.bin.meta.json"]


def test_concurrent_processes_have_one_winner(tmp_path: Path) -> None:
    processes = [
        subprocess.Popen(
            [sys.executable, "-c", _PROCESS_WRITER, str(tmp_path), str(writer)],
            stdout=subprocess.PIPE,
            text=True,
        )
        for writer in range(4)
    ]
    results = [process.communicate(timeout=120)[0].strip() for process in processes]

    assert sorted(results) == ["False", "False", "False", "True"]
    winner = str(results.index("True"))
    stored = create_filesystem_object_storage(root_dir=str(tmp_path)).get("k.bin")
    assert stored is not None and stored.body == winner.encode() and stored.metadata == {"by": winner}


def test_failed_publish_leaves_nothing_visible(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _no_hard_links(source: object, target: object) -> None:
        raise OSError("hard links are not supported")

    store = create_filesystem_object_storage(root_dir=str(tmp_path))
    monkeypatch.setattr("os.link", _no_hard_links)
    with pytest.raises(OSError, match="hard links"):
        store.put_if_absent("a.txt", b"body")
    assert store.get("a.txt") is None
    assert [name for name in _files(tmp_path) if name != "a.txt.meta.json"] == []


def test_missing_key_reads_as_none(tmp_path: Path) -> None:
    assert create_filesystem_object_storage(root_dir=str(tmp_path)).get("nope") is None


@pytest.mark.parametrize("key", ["", "../escape", "a/../../escape", "C:/escape"])
def test_bad_key_is_refused(tmp_path: Path, key: str) -> None:
    store = create_filesystem_object_storage(root_dir=str(tmp_path / "root"))
    with pytest.raises(ValueError):
        store.put_if_absent(key, b"body")
    assert _files(tmp_path) == []


def test_injected_client_without_the_capability_is_a_configuration_error(tmp_path: Path) -> None:
    calls: list[str] = []

    class _PutOnlyClient:
        def put_object(self, **kwargs: object) -> None:
            calls.append("put_object")

    store = create_filesystem_object_storage(root_dir=str(tmp_path), client=_PutOnlyClient())
    with pytest.raises(IntegrationConfigurationError):
        store.put_if_absent("a.txt", b"body")
    assert calls == []


def test_artifact_content_round_trip(tmp_path: Path) -> None:
    content = ObjectStorageArtifactContentStore(create_filesystem_object_storage(root_dir=str(tmp_path)))
    request = StoreArtifactContentRequest(tenant_id="t1", workspace_id="w1", body=b"report", media_type="text/plain")
    ref = content.put(request)
    assert content.put(request) == ref
    stored = content.get(GetArtifactContentRequest(tenant_id="t1", workspace_id="w1", content_ref=ref))
    assert stored is not None and stored.body == b"report"

"""Unit tests for proof data package installer, cache, and transport."""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest
from intergrax.proof_data import (
    DataPackageCache,
    DataPackageInstaller,
    DataPackageInstallRequest,
    HttpDataPackageTransport,
    LocalFileDataPackageTransport,
    dump_proof_data_package_descriptor,
    load_proof_data_package_descriptor,
)
from intergrax.proof_data.descriptor import (
    DataPackageFileDescriptor,
    ProofDataPackageDescriptor,
    PublicationStatus,
)
from tests.unit.intergrax.proof_data.test_http_transport import (
    _full_response,
    _install_stream_mock,
    _range_response,
)

_PACKAGE_FILES = {
    "provenance.json": b'{"source": "installer-test"}\n',
    "dataset/selected_offers.parquet": b"selected-offers\n",
}


@pytest.fixture
def package_root(tmp_path: Path) -> Path:
    """A package written byte for byte, so checksums never depend on checkout line endings."""
    root = tmp_path / "package"
    files = []
    for relative_path, content in _PACKAGE_FILES.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        files.append(
            DataPackageFileDescriptor(
                relative_path=relative_path,
                size_bytes=len(content),
                sha256=hashlib.sha256(content).hexdigest(),
                role="DATA",
            )
        )
    descriptor = ProofDataPackageDescriptor(
        package_id="installer-test",
        package_version="1",
        description="installer test package",
        files=tuple(files),
        redistribution_status=PublicationStatus.INTERNAL_BUILD,
    )
    dump_proof_data_package_descriptor(descriptor, root / "package.json")
    return root


def test_local_mirror_install(tmp_path: Path, package_root: Path) -> None:
    descriptor = load_proof_data_package_descriptor(package_root / "package.json")
    cache = DataPackageCache(tmp_path / "cache")
    install_root = tmp_path / "install"
    transport = LocalFileDataPackageTransport()
    installer = DataPackageInstaller()
    report = installer.install(
        DataPackageInstallRequest(
            descriptor=descriptor,
            install_root=install_root,
            cache=cache,
            transport=transport,
            base_uri=package_root.as_uri() + "/",
        )
    )
    assert report.files_total == len(descriptor.files)
    assert report.verification_passed is True
    assert (install_root / "dataset" / "selected_offers.parquet").is_file()


def test_cache_hit_on_second_install(tmp_path: Path, package_root: Path) -> None:
    descriptor = load_proof_data_package_descriptor(package_root / "package.json")
    cache = DataPackageCache(tmp_path / "cache")
    transport = LocalFileDataPackageTransport()
    installer = DataPackageInstaller()
    first = installer.install(
        DataPackageInstallRequest(
            descriptor=descriptor,
            install_root=tmp_path / "install1",
            cache=cache,
            transport=transport,
            base_uri=package_root.as_uri() + "/",
        )
    )
    second = installer.install(
        DataPackageInstallRequest(
            descriptor=descriptor,
            install_root=tmp_path / "install2",
            cache=cache,
            transport=transport,
            base_uri=package_root.as_uri() + "/",
        )
    )
    assert first.files_downloaded >= 1
    assert second.files_downloaded == 0
    assert second.files_reused_from_cache >= 1


def test_checksum_mismatch_fails_closed(tmp_path: Path, package_root: Path) -> None:
    descriptor = load_proof_data_package_descriptor(package_root / "package.json")
    cache = DataPackageCache(tmp_path / "cache")
    bad_file = descriptor.files[0]
    cache_path = cache.object_path(bad_file.sha256)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(b"corrupt")
    lookup = cache.lookup(bad_file.sha256, expected_size_bytes=bad_file.size_bytes)
    assert lookup.hit is False
    assert not cache_path.is_file()


class _RangeFileHandler(BaseHTTPRequestHandler):
    root: Path

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        rel = parsed.path.lstrip("/")
        file_path = self.root / rel
        if not file_path.is_file():
            self.send_response(404)
            self.end_headers()
            return
        data = file_path.read_bytes()
        if self.headers.get("Range", "").startswith("bytes="):
            start = int(self.headers["Range"].split("=")[1].split("-")[0])
            chunk = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
        else:
            chunk = data
            self.send_response(200)
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def log_message(self, format: str, *args: object) -> None:
        return


def test_http_range_resume(tmp_path: Path, package_root: Path) -> None:
    descriptor = load_proof_data_package_descriptor(package_root / "package.json")
    target = descriptor.files[0]
    handler = type("_PackageHandler", (_RangeFileHandler,), {"root": package_root})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_uri = f"http://127.0.0.1:{server.server_address[1]}/"
    cache = DataPackageCache(tmp_path / "cache")
    transport = HttpDataPackageTransport(max_retries=1)
    partial = cache.partial_path(target.sha256)
    partial.parent.mkdir(parents=True, exist_ok=True)
    source_path = package_root / target.relative_path
    data = source_path.read_bytes()
    partial.write_bytes(data[:5])
    transport.download_file(
        base_uri + target.relative_path,
        partial,
        resume_from_byte=5,
    )
    digest = hashlib.sha256(partial.read_bytes()).hexdigest()
    assert digest == target.sha256
    server.shutdown()


def test_installer_bytes_downloaded_excludes_discarded_partial_bytes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    file_a = b"a" * 3_000
    file_b = b"b" * 4_000
    sha_a = hashlib.sha256(file_a).hexdigest()
    sha_b = hashlib.sha256(file_b).hexdigest()
    descriptor = ProofDataPackageDescriptor(
        package_id="test-metrics",
        package_version="1",
        description="metrics aggregation fixture",
        files=(
            DataPackageFileDescriptor(
                relative_path="a.bin",
                size_bytes=len(file_a),
                sha256=sha_a,
                role="DATA",
            ),
            DataPackageFileDescriptor(
                relative_path="b.bin",
                size_bytes=len(file_b),
                sha256=sha_b,
                role="DATA",
            ),
        ),
        redistribution_status=PublicationStatus.INTERNAL_BUILD,
    )
    cache = DataPackageCache(tmp_path / "cache")
    partial_a = cache.partial_path(sha_a)
    partial_a.parent.mkdir(parents=True, exist_ok=True)
    partial_a.write_bytes(file_a[:1_000])

    _install_stream_mock(
        monkeypatch,
        [
            lambda headers: _range_response(file_a, headers),
            lambda headers: _full_response(
                file_b,
                write_bytes=500,
                fail_after_chunk=True,
            ),
            lambda headers: _full_response(file_b),
        ],
    )
    transport = HttpDataPackageTransport(max_retries=3, retry_backoff_seconds=0)
    installer = DataPackageInstaller()
    report = installer.install(
        DataPackageInstallRequest(
            descriptor=descriptor,
            install_root=tmp_path / "install",
            cache=cache,
            transport=transport,
            base_uri="http://example.test/",
        )
    )

    assert report.files_downloaded == 2
    assert report.bytes_downloaded == 2_000 + 4_000
    assert (tmp_path / "install" / "a.bin").read_bytes() == file_a
    assert (tmp_path / "install" / "b.bin").read_bytes() == file_b

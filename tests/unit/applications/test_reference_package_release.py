# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from applications.local_workspace_application.manifest import (
    LOCAL_WORKSPACE_APPLICATION_MANIFEST,
)
from applications.research_application.manifest import RESEARCH_APPLICATION_MANIFEST
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)
from intergrax.applications._shared.reference_package_release import (
    REFERENCE_PACKAGE_SOURCES,
    ReferencePackageReleaseError,
    build_reference_package,
    release_reference_packages,
)

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _write_keys(directory: Path) -> tuple[Path, Path]:
    key = Ed25519PrivateKey.generate()
    private_file = directory / "publisher.pem"
    private_file.write_bytes(key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()))
    public_file = directory / "publisher.pub"
    public_file.write_text(
        base64.b64encode(key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)).decode("ascii"),
        encoding="ascii",
    )
    return private_file, public_file


def _release(tmp_path: Path, private_file: Path, public_file: Path) -> Path:
    repo_root = tmp_path / "repo"
    source = repo_root / "agents" / "research"
    source.mkdir(parents=True, exist_ok=True)
    (source / "pyproject.toml").write_bytes(b"[project]\nversion = '1.0.0'\n")
    return release_reference_packages(
        application="research",
        repo_root=repo_root,
        output_dir=tmp_path / "out",
        private_key_file=private_file,
        public_key_file=public_file,
        publisher_id="test-publisher",
        key_id="test-key",
    )


@pytest.mark.parametrize(
    ("application", "manifest"),
    [("lkw", LOCAL_WORKSPACE_APPLICATION_MANIFEST), ("research", RESEARCH_APPLICATION_MANIFEST)],
)
def test_package_table_covers_the_host_roster(application: str, manifest) -> None:
    expected = {binding.contract_id for binding in manifest.agents}
    assert {logical for logical, _ in REFERENCE_PACKAGE_SOURCES[application]} == expected


def test_build_is_reproducible_across_line_endings(tmp_path: Path) -> None:
    digests = []
    for name, newline in (("lf", b"\n"), ("crlf", b"\r\n")):
        source = tmp_path / name / "agents" / "demo"
        source.mkdir(parents=True)
        (source / "pyproject.toml").write_bytes(b'[project]\nversion = "1.0.0"\n')
        (source / "demo_agent.py").write_bytes(b"VALUE = 1" + newline)
        digests.append(build_reference_package(tmp_path / name, "demo", "demo").identity.package_digest)
    assert digests[0] == digests[1]

    (tmp_path / "lf" / "agents" / "demo" / "demo_agent.py").write_bytes(b"VALUE = 2\n")
    changed = build_reference_package(tmp_path / "lf", "demo", "demo")
    assert changed.identity.package_digest != digests[0]


def test_release_writes_signed_manifest_without_key_material(tmp_path: Path) -> None:
    private_file, public_file = _write_keys(tmp_path)

    manifest = _release(tmp_path, private_file, public_file)

    text = manifest.read_text(encoding="utf-8")
    assert "PRIVATE KEY" not in text
    packages = json.loads(text)["packages"]
    assert [entry["logical_agent_id"] for entry in packages] == ["research", "research-summary"]
    for entry in packages:
        assert (manifest.parent / entry["artifact_file"]).is_file()
        assert entry["attestation"]["publisher_id"] == "test-publisher"


def test_release_refuses_a_mismatched_public_key(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    private_file, _ = _write_keys(first)
    _, other_public = _write_keys(second)

    with pytest.raises(ReferencePackageReleaseError, match="does not match"):
        _release(tmp_path, private_file, other_public)


def test_release_refuses_a_key_inside_the_repository(tmp_path: Path) -> None:
    (tmp_path / "repo").mkdir()
    private_file, public_file = _write_keys(tmp_path / "repo")

    with pytest.raises(ReferencePackageReleaseError, match="outside the repository"):
        _release(tmp_path, private_file, public_file)

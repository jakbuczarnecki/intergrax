# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Deterministic build and Ed25519 signing of the reference agent packages (W-09 / EX-D1-02).

Builds and signs only; ``reference_package_install`` writes the installation records.
The publisher private key is read from an Operator file outside the repository.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import tomllib
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
    load_pem_private_key,
)

from intergrax.agent_distribution.ed25519_package_attestation_verifier import (
    Ed25519PackageAttestationVerifier,
)
from intergrax.agent_distribution.identity import AgentPackageIdentity
from intergrax.agent_distribution.package_attestation import (
    AgentPackageAttestationAlgorithm,
    AgentPackageAttestationStatement,
    AgentPackageAttestationVerificationRequest,
)
from intergrax.agent_distribution.trust import AgentTrustAttestationMaterial
from intergrax.core.distribution import normalize_distribution_package_name

# (logical agent id of a reference roster entry, source directory under agents/)
REFERENCE_PACKAGE_SOURCES: dict[str, tuple[tuple[str, str], ...]] = {
    "lkw": (
        ("local_indexer", "local_indexer"),
        ("local_search", "local_search"),
        ("local_synthesizer", "local_synthesizer"),
        ("tool_selection_qualifier", "tool_selection_qualifier"),
        ("web_search_qualifier", "web_search_qualifier"),
        ("model_routing_qualifier", "model_routing_qualifier"),
    ),
    "research": (
        ("research", "research"),
        ("research-summary", "research"),
    ),
    "legal": (("legal", "legal"),),
}

_PACKAGED_SUFFIXES = frozenset({".py", ".toml", ".md", ".json", ".yaml", ".yml", ".txt", ".typed"})
_EXCLUDED_DIRS = frozenset({"__pycache__", "tests", "build", "dist"})
_ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


class ReferencePackageReleaseError(ValueError):
    """Build or signing input is unusable."""


@dataclass(frozen=True, slots=True)
class BuiltReferencePackage:
    logical_agent_id: str
    identity: AgentPackageIdentity
    artifact: bytes


def _packaged_files(source: Path) -> list[tuple[str, Path]]:
    files: list[tuple[str, Path]] = []
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        if any(part in _EXCLUDED_DIRS or part.startswith(".") for part in relative.parts):
            continue
        if path.is_file() and path.suffix in _PACKAGED_SUFFIXES:
            files.append((relative.as_posix(), path))
    return sorted(files)


def build_reference_package(repo_root: Path, logical_agent_id: str, source_dir: str) -> BuiltReferencePackage:
    """Build a byte-reproducible artifact (stored zip, fixed metadata, LF line endings)."""
    source = repo_root / "agents" / source_dir
    manifest = source / "pyproject.toml"
    if not manifest.is_file():
        raise ReferencePackageReleaseError(f"agent source has no pyproject.toml: {source}")
    version = str(tomllib.loads(manifest.read_text(encoding="utf-8"))["project"]["version"])

    distribution_package_id = normalize_distribution_package_name(f"pkg-{logical_agent_id}")
    entries: list[tuple[str, bytes]] = [("PACKAGE-ID", f"{distribution_package_id}\n".encode("ascii"))]
    entries.extend(
        (f"{source_dir}/{name}", path.read_bytes().replace(b"\r\n", b"\n")) for name, path in _packaged_files(source)
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_STORED) as archive:
        # PACKAGE-ID keeps two packages built from one source directory distinct artifacts.
        for name, content in entries:
            info = zipfile.ZipInfo(name, date_time=_ZIP_EPOCH)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, content)
    artifact = buffer.getvalue()

    identity = AgentPackageIdentity(
        distribution_package_id=distribution_package_id,
        package_version=version,
        package_digest=f"sha256:{hashlib.sha256(artifact).hexdigest()}",
    )
    return BuiltReferencePackage(logical_agent_id=logical_agent_id, identity=identity, artifact=artifact)


def build_reference_host_packages(application: str, repo_root: Path) -> dict[str, BuiltReferencePackage]:
    """Build (unsigned) every package of one reference host, keyed by logical agent id."""
    return {
        logical_agent_id: build_reference_package(repo_root, logical_agent_id, source_dir)
        for logical_agent_id, source_dir in REFERENCE_PACKAGE_SOURCES[application]
    }


def reference_installation_id(application_environment_id: str, identity: AgentPackageIdentity) -> str:
    """Installation id shared by the reference roster and the installer; changes with the bytes."""
    return f"ref-inst:{application_environment_id}:{identity.distribution_package_id}:{identity.package_digest[7:23]}"


def load_publisher_private_key(key_file: Path, *, repo_root: Path) -> Ed25519PrivateKey:
    """Load an unencrypted PEM Ed25519 key. Errors name the path only, never key content."""
    resolved = key_file.resolve()
    if resolved.is_relative_to(repo_root.resolve()):
        raise ReferencePackageReleaseError("publisher private key file must be outside the repository")
    if not resolved.is_file():
        raise ReferencePackageReleaseError(f"publisher private key file not found: {resolved}")
    try:
        key = load_pem_private_key(resolved.read_bytes(), password=None)
    except (ValueError, TypeError):
        raise ReferencePackageReleaseError(
            f"publisher private key file is not an unencrypted PEM key: {resolved}"
        ) from None
    if not isinstance(key, Ed25519PrivateKey):
        raise ReferencePackageReleaseError("publisher private key must be Ed25519")
    return key


def sign_reference_package(
    package: BuiltReferencePackage,
    *,
    private_key: Ed25519PrivateKey,
    publisher_id: str,
    key_id: str,
    public_key_bytes: bytes,
) -> AgentTrustAttestationMaterial:
    """Sign the attestation statement and verify it against the configured public key."""
    derived = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    if derived != public_key_bytes:
        raise ReferencePackageReleaseError("configured public key does not match the private key")
    statement = AgentPackageAttestationStatement.from_package_identity(
        package_identity=package.identity,
        publisher_id=publisher_id,
        key_id=key_id,
    )
    material = AgentTrustAttestationMaterial(
        attestation_id=f"att-{package.identity.distribution_package_id}-{package.identity.package_digest[7:23]}",
        key_id=key_id,
        algorithm=AgentPackageAttestationAlgorithm.ED25519.value,
        publisher_id=publisher_id,
        signature_b64=base64.b64encode(private_key.sign(statement.canonical_bytes())).decode("ascii"),
    )
    Ed25519PackageAttestationVerifier().verify_qualification_evidence(
        AgentPackageAttestationVerificationRequest(
            package_identity=package.identity,
            publisher_id=material.publisher_id,
            attestation_id=material.attestation_id,
            key_id=material.key_id,
            algorithm=AgentPackageAttestationAlgorithm.ED25519,
            signature_b64=material.signature_b64,
            public_key_bytes=public_key_bytes,
        )
    )
    return material


def release_reference_packages(
    *,
    application: str,
    repo_root: Path,
    output_dir: Path,
    private_key_file: Path,
    public_key_file: Path,
    publisher_id: str,
    key_id: str,
) -> Path:
    """Build and sign every package of one reference host; return the release manifest path."""
    private_key = load_publisher_private_key(private_key_file, repo_root=repo_root)
    try:
        public_key_bytes = base64.b64decode(public_key_file.read_text(encoding="ascii").strip(), validate=True)
    except (OSError, ValueError):
        raise ReferencePackageReleaseError("public key file must hold the base64 raw Ed25519 key") from None

    output_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, object]] = []
    for logical_agent_id, source_dir in REFERENCE_PACKAGE_SOURCES[application]:
        package = build_reference_package(repo_root, logical_agent_id, source_dir)
        material = sign_reference_package(
            package,
            private_key=private_key,
            publisher_id=publisher_id,
            key_id=key_id,
            public_key_bytes=public_key_bytes,
        )
        name = f"{package.identity.distribution_package_id}-{package.identity.package_version}.zip"
        (output_dir / name).write_bytes(package.artifact)
        entries.append(
            {
                "logical_agent_id": logical_agent_id,
                "artifact_file": name,
                "package_identity": package.identity.model_dump(mode="json"),
                "attestation": material.model_dump(mode="json"),
            }
        )
    manifest = output_dir / f"{application}-release.json"
    manifest.write_text(
        json.dumps({"application": application, "packages": entries}, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build and sign reference agent packages.")
    parser.add_argument("--application", required=True, choices=sorted(REFERENCE_PACKAGE_SOURCES))
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--private-key-file", required=True, type=Path)
    parser.add_argument("--public-key-file", required=True, type=Path)
    parser.add_argument("--publisher-id", required=True)
    parser.add_argument("--key-id", required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args(argv)
    manifest = release_reference_packages(
        application=args.application,
        repo_root=args.repo_root,
        output_dir=args.output_dir,
        private_key_file=args.private_key_file,
        public_key_file=args.public_key_file,
        publisher_id=args.publisher_id,
        key_id=args.key_id,
    )
    print(manifest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

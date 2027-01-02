# © Artur Czarnecki. All rights reserved.

"""Runtime composition of one admitted package, through the builder the host hands in.

Tier-2 cannot import ``intergrax.applications``, so the Tier-3 composition root implements
``ScenarioRuntimeBuilder`` over the platform ``build_scenario_production_runtime``.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from intergrax.integrations.contracts.document_store import DocumentStore

from ..contracts import PackageIdentity
from ..engineering import WorkspaceRefused, generated_tree_digest
from ..execution.admission import require_no_compiled_code
from ..execution.errors import ExecutionRefused
from ..persistence import SfxScope
from .errors import DeploymentRefused


class PackageRoots(Protocol):
    """Where the delivered application tree of a version lies, or ``None`` when it is not there."""

    def root(self, scope: SfxScope, package: PackageIdentity) -> Path | None: ...


class ScenarioRuntime(Protocol):
    @property
    def tenant_id(self) -> str: ...

    def close(self) -> None: ...


class ScenarioRuntimeBuilder(Protocol):
    def build(self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore) -> ScenarioRuntime:
        """A runtime made from the files under ``root`` and from nothing else, writing under ``storage``."""
        ...


@dataclass(frozen=True, slots=True)
class ComposedScenario:
    package: PackageIdentity
    runtime: ScenarioRuntime


def deployment_storage(storage_root: Path, scope: SfxScope, deployment_id: str, package_checksum: str) -> Path:
    """Where one composed deployment writes for itself."""
    # Identifiers may hold path characters, so the directory is named by a digest of them.
    name = "\x1f".join((scope.tenant_id, scope.workspace_id, deployment_id, package_checksum))
    return storage_root / hashlib.sha256(name.encode("utf-8")).hexdigest()[:24]


class ScenarioComposer:
    def __init__(
        self,
        *,
        packages: PackageRoots,
        builder: ScenarioRuntimeBuilder,
        storage_root: Path,
        document_store: Callable[[str], DocumentStore],
    ) -> None:
        self._packages = packages
        self._builder = builder
        self._storage_root = storage_root
        self._document_store = document_store

    def verified_root(self, scope: SfxScope, package: PackageIdentity) -> Path:
        """The tree whose application digest is the checksum of ``package``."""
        root = self._packages.root(scope, package)
        where = f"package {package.package_id} {package.package_version}"
        if root is None or not root.is_dir():
            raise DeploymentRefused("sfx.deployment.package_missing", f"{where} is not there; deliver it first")
        try:
            digest = generated_tree_digest(root)
            require_no_compiled_code(root)
        except (WorkspaceRefused, ExecutionRefused) as exc:
            raise DeploymentRefused("sfx.deployment.package_tree", f"{where}: {exc}") from exc
        if digest != package.package_checksum:
            raise DeploymentRefused(
                "sfx.deployment.digest_mismatch",
                f"{where}: the tree has digest {digest}, not {package.package_checksum}; deliver that version",
            )
        return root

    def compose(self, scope: SfxScope, package: PackageIdentity, *, deployment_id: str) -> ComposedScenario:
        """Only callers that passed the admission gate use this."""
        root = self.verified_root(scope, package)
        storage = deployment_storage(self._storage_root, scope, deployment_id, package.package_checksum)
        storage.mkdir(parents=True, exist_ok=True)
        runtime = self._builder.build(
            root, tenant_id=scope.tenant_id, storage=storage, document_store=self._document_store(scope.tenant_id)
        )
        if generated_tree_digest(root) != package.package_checksum:
            runtime.close()
            raise DeploymentRefused("sfx.deployment.digest_mismatch", "the tree changed while it was composed")
        return ComposedScenario(package, runtime)

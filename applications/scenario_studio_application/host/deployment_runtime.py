# © Artur Czarnecki. All rights reserved.

"""``deployment.ScenarioRuntimeBuilder`` over the platform ``build_scenario_production_runtime``.

The factory hands in a tree it has already verified against the admitted digest; the loader of the
host reads manifest, registry and environment from that tree. Nothing here is wired into the
running host: the production composition stays closed (OD-P-05).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from intergrax.applications._shared.scenario_runtime_baseline import ScenarioRuntimeComposition
from intergrax.applications._shared.scenario_runtime_profiles import build_scenario_production_runtime
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.manifest import ApplicationManifest
from intergrax.integrations.contracts.document_store import DocumentStore
from intergrax.runtime.registry.agent_registry import AgentRegistry


@dataclass(frozen=True, slots=True)
class LoadedScenario:
    manifest: ApplicationManifest
    registry: AgentRegistry
    environment: ApplicationEnvironmentProfile


class ScenarioLoader(Protocol):
    """Builds manifest, registry and environment from the files under ``root`` and from nothing else."""

    def load(self, root: Path) -> LoadedScenario: ...


@dataclass(frozen=True, slots=True)
class PlatformScenarioRuntimeBuilder:
    loader: ScenarioLoader

    def build(
        self, root: Path, *, tenant_id: str, storage: Path, document_store: DocumentStore
    ) -> ScenarioRuntimeComposition:
        loaded = self.loader.load(root)
        return build_scenario_production_runtime(
            environment=loaded.environment,
            manifest=loaded.manifest,
            registry=loaded.registry,
            tenant_id=tenant_id,
            runtime_events_db_path=storage / "runtime_events.db",
            trace_db_path=storage / "trace.db",
            document_store=document_store,
        )

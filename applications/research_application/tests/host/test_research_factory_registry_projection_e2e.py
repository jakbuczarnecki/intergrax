# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from functools import partial
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from intergrax.applications._shared.registry_projection import MaterializedRegistryProjection
from intergrax.applications._shared.roster_agent_contract_authority import StrictAgentContractAuthorityError

from research_application.host import main as research_main
from research_application.host.reference_lifecycle_input import build_research_reference_lifecycle_input
from research_application.manifest import RESEARCH_APPLICATION_MANIFEST
from research_application.tests.research_strict_host_support import (
    install_research_strict_environment,
    serve_research_reference_production,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]


def test_research_factory_serves_revision_bound_projected_registry(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(
        research_main,
        "build_research_reference_lifecycle_input",
        partial(
            build_research_reference_lifecycle_input,
            runtime_revision_id="rev-research-e2e",
        ),
    )
    projections: list[MaterializedRegistryProjection] = []
    bootstrap = research_main.bootstrap_production_registry_projection

    def _recording_bootstrap(**kwargs: object) -> MaterializedRegistryProjection:
        projections.append(bootstrap(**kwargs))
        return projections[-1]

    monkeypatch.setattr(research_main, "bootstrap_production_registry_projection", _recording_bootstrap)
    statuses: list[int] = []

    def _check(app: FastAPI) -> None:
        with TestClient(app) as client:
            statuses.append(client.get("/health").status_code)

    serve_research_reference_production(monkeypatch, _check)

    assert statuses == [200]
    (projection,) = projections
    manifest_stems = {_binding_stem(binding) for binding in RESEARCH_APPLICATION_MANIFEST.enabled_agents()}
    assert set(projection.agent_registry.list_agent_ids()) == manifest_stems
    contract = projection.agent_registry.get_contract("research")
    assert any(skill.skill_id == "research.literature_scan" for skill in contract.skills)
    assert {"rag.retrieve", "websearch.query"} <= set(contract.allowed_tools)
    assert projection.evidence.runtime_revision_id == "rev-research-e2e"


def _binding_stem(binding) -> str:
    if binding.contract_id is not None:
        return binding.contract_id
    import_path = binding.import_path or ""
    stem = import_path.rsplit(".", 1)[-1]
    if stem.endswith("Agent") and len(stem) > 5:
        return stem[:-5].lower()
    return stem.lower()


def test_research_strict_factory_rejects_roster_narrower_than_manifest(
    configured_research_llm: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    install_research_strict_environment(monkeypatch, tmp_path)
    monkeypatch.setattr(
        research_main,
        "build_research_reference_lifecycle_input",
        partial(build_research_reference_lifecycle_input, enabled_contract_ids=("research",)),
    )
    served: list[FastAPI] = []

    with pytest.raises(StrictAgentContractAuthorityError, match="research-summary"):
        serve_research_reference_production(monkeypatch, served.append)

    assert served == []

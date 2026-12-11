# © Artur Czarnecki. All rights reserved.

"""Scaffold authoring contract authority for STRICT product packages (T-IGX-179-A, KR-24)."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.package_wiring import collect_application_dependencies
from intergrax.applications._shared.roster_agent_contract_authority import (
    StrictAgentContractAuthorityError,
)
from intergrax.applications.scaffold_support.package_emit import (
    build_scaffold_manifest_and_env,
    scaffold_authoring_contract_authority,
)
from intergrax.scaffold.agent_catalog import ScaffoldAgentSpec
from intergrax.scaffold.application_names import ScaffoldApplicationNames

_ECHO = ScaffoldAgentSpec("echo", "echo.echo_agent", "EchoAgent", "echo", ("echo.basic",))


def _manifest_and_env(specs: list[ScaffoldAgentSpec], profile: str = "product"):
    names = ScaffoldApplicationNames.resolve("authority_probe", port=8299)
    return build_scaffold_manifest_and_env(names, specs, profile)


def test_product_scaffold_without_authority_stays_strict() -> None:
    manifest, environment = _manifest_and_env([_ECHO])
    with pytest.raises(StrictAgentContractAuthorityError):
        collect_application_dependencies(manifest, environment)


def test_authority_resolves_declared_scaffold_contract() -> None:
    manifest, environment = _manifest_and_env([_ECHO])
    authority = scaffold_authoring_contract_authority(manifest, environment, [_ECHO])
    assert set(authority.contracts_by_id) == {"echo"}
    dependencies = collect_application_dependencies(manifest, environment, contract_authority=authority)
    assert any(dep.ref == "echo" for dep in dependencies)


def test_authority_rejects_contract_id_mismatch() -> None:
    wrong = ScaffoldAgentSpec("echo", "echo.echo_agent", "EchoAgent", "not-echo")
    manifest, environment = _manifest_and_env([wrong])
    with pytest.raises(StrictAgentContractAuthorityError, match="declares contract"):
        scaffold_authoring_contract_authority(manifest, environment, [wrong])


def test_authority_rejects_binding_not_in_specs() -> None:
    manifest, environment = _manifest_and_env([_ECHO])
    other = ScaffoldAgentSpec("research", "research.research_agent", "ResearchAgent", "research")
    with pytest.raises(StrictAgentContractAuthorityError, match="not declared"):
        scaffold_authoring_contract_authority(manifest, environment, [other])


def test_authority_refuses_lab_profile() -> None:
    manifest, environment = _manifest_and_env([_ECHO], profile="lab")
    with pytest.raises(StrictAgentContractAuthorityError, match="STRICT product only"):
        scaffold_authoring_contract_authority(manifest, environment, [_ECHO])

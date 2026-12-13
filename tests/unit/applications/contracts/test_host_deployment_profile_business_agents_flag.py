# © Artur Czarnecki. All rights reserved.

"""``HostDeploymentProfile`` declares no ``business_agents_deploy_enabled`` field; the typed reader owns the key."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
from intergrax.applications.contracts.business_agent_deployment import (
    BUSINESS_AGENTS_DEPLOY_KEY,
    BusinessAgentDeployment,
)
from intergrax.applications.contracts.environment_profile import HostDeploymentProfile

pytestmark = pytest.mark.unit

REPO_ROOT = Path(__file__).resolve().parents[4]
SOURCE_ROOTS = ("intergrax", "agents", "applications")
ATTRIBUTE = "business_agents_deploy_enabled"

#: The only product-source reads of the attribute: (file, receiver name). The receiver is a
#: ``BusinessAgentDeployment`` instance, never a ``HostDeploymentProfile``.
ALLOWED_READS = {
    ("intergrax/applications/_shared/business_agent_deploy_wiring.py", "deployment"),
}


def _attribute_reads() -> set[tuple[str, str]]:
    reads: set[tuple[str, str]] = set()
    for root in SOURCE_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            if "tests" in path.relative_to(REPO_ROOT).parts:
                continue
            try:
                tree = ast.parse(path.read_text(encoding="utf-8"))
            except (SyntaxError, UnicodeDecodeError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and node.attr == ATTRIBUTE and isinstance(node.ctx, ast.Load):
                    receiver = ast.unparse(node.value)
                    reads.add((path.relative_to(REPO_ROOT).as_posix(), receiver))
    return reads


def test_host_deployment_profile_has_no_typed_business_agents_field() -> None:
    profile = HostDeploymentProfile()

    assert ATTRIBUTE not in HostDeploymentProfile.model_fields
    assert not hasattr(profile, ATTRIBUTE)
    with pytest.raises(AttributeError):
        _ = profile.business_agents_deploy_enabled  # type: ignore[attr-defined]


def test_no_source_file_reads_the_attribute_from_a_host_deployment_profile() -> None:
    reads = _attribute_reads()

    assert reads <= ALLOWED_READS, f"unexpected direct reads of {ATTRIBUTE}: {sorted(reads - ALLOWED_READS)}"


def test_replacement_path_reads_the_key_from_the_flat_extra() -> None:
    assert BUSINESS_AGENTS_DEPLOY_KEY == ATTRIBUTE
    assert BusinessAgentDeployment.from_host_deployment(HostDeploymentProfile()).business_agents_deploy_enabled is False

    enabled = HostDeploymentProfile.model_validate({ATTRIBUTE: True})

    assert enabled.model_extra == {ATTRIBUTE: True}
    assert BusinessAgentDeployment.from_host_deployment(enabled).business_agents_deploy_enabled is True
    assert BusinessAgentDeployment(business_agents_deploy_enabled=True).to_host_deployment().model_extra == {
        ATTRIBUTE: True
    }

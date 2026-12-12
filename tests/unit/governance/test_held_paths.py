# © Artur Czarnecki. All rights reserved.

"""The one V6.3 held-path definition (MEP-AF2 Appendix V6.3, ticket T-IGX-115-A)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from scripts.governance import held_paths
from scripts.governance.iiac_activation_gate import MATERIAL_GOVERNANCE_PATHS

REPO = Path(__file__).resolve().parents[3]

EXPECTED_PREFIXES = ("intergrax/", "agents/", "applications/", "scripts/", ".github/")
EXPECTED_IIAC_FILES = (
    "docs/project/maintainers/qualification/INTEGRAX_INTERNAL_INDEPENDENT_AGENT_CERTIFICATION_PROTOCOL.md",
    "scripts/governance/verify_iiac_policy_activation.py",
    "scripts/governance/iiac_activation_gate.py",
    "scripts/governance/iiac_common.py",
    "scripts/governance/verify_iiac_audit_manifest.py",
    "scripts/governance/verify_iiac_role_separation.py",
    "scripts/governance/iiac_verifier_common.py",
    "scripts/governance/verify_iiac_manifest_corpus.py",
    "scripts/governance/verify_iiac_manifest_artifacts.py",
    "scripts/governance/iiac_known_draft_manifests.v1.json",
)
EXPECTED_FILES = ("pyproject.toml", "uv.lock", *EXPECTED_IIAC_FILES)


def test_prefixes_equal_plan_list() -> None:
    assert sorted(held_paths.HELD_PREFIXES) == sorted(EXPECTED_PREFIXES)


def test_files_equal_plan_list() -> None:
    assert sorted(held_paths.HELD_FILES) == sorted(EXPECTED_FILES)


def test_iiac_entries_cover_material_governance_paths() -> None:
    assert MATERIAL_GOVERNANCE_PATHS <= set(held_paths.HELD_FILES)


def test_every_listed_file_is_tracked() -> None:
    done = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", *EXPECTED_FILES],
        cwd=REPO,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("prefix", EXPECTED_PREFIXES)
def test_paths_under_each_prefix_are_held(prefix: str) -> None:
    assert held_paths.is_held(f"{prefix}nested/module.py")


@pytest.mark.parametrize("path", EXPECTED_FILES)
def test_each_listed_file_is_held(path: str) -> None:
    assert held_paths.is_held(path)


@pytest.mark.parametrize(
    "path",
    [
        "docs/project/architecture/RUNTIME.md",
        "tests/unit/governance/test_held_paths.py",
        "governance/tickets/T-IGX-115-A.md",
        "intergrax_docs/x",
        "docs/intergrax/x.py",
        "pyproject.toml.bak",
        "nested/pyproject.toml",
        "scripts",
    ],
)
def test_unheld_paths_are_not_held(path: str) -> None:
    assert not held_paths.is_held(path)

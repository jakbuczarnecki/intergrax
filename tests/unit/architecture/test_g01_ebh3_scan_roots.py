# © Artur Czarnecki. All rights reserved.

"""PT-G01 — EBH-3 scan extension to the roots the EBH-3 gate does not walk (EQOA-A5-001, NT-G01-02).

The EBH-3 gate scans ``intergrax``, ``agents`` and ``applications``. Every other tracked Python file
is scanned here for ``intergrax.integrations._shared`` imports, so a new top-level root is covered
without an edit. The importers that exist today form a closed census: it may shrink, not grow.
"""

from __future__ import annotations

import ast
import subprocess
from collections.abc import Iterable
from pathlib import Path

import pytest
from tests.unit.architecture.test_ebh_3_dependency_ownership_gate import (
    _EBH3_R1_SCAN_ROOTS,
    _EBH3_R1_UNCOVERED_ROOTS,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_REPO_ROOT = Path(__file__).resolve().parents[3]
_PRIVATE_PREFIX = "intergrax.integrations._shared"
# Recorded dispositions of roots neither gate scans.
_UNSCANNED_ROOTS: dict[str, str] = {
    "tests": "test code, not a production composition site",
    "docs": "documentation and evidence artifacts, never imported by the platform",
}

# Existing importers outside the EBH-3 roots (non-product tooling, test support and proofs).
_IMPORTER_CENSUS: frozenset[str] = frozenset(
    {
        "platform_proofs/scenarios/ai_incident_investigation/integration/production_validation.py",
        "platform_proofs/scenarios/verified_product_identification/storage_bootstrap/adapters/pgvector/configuration.py",
        "platform_proofs/scenarios/verified_product_identification/storage_bootstrap/adapters/pgvector/connection.py",
        "proof_infrastructure/governed_hybrid_knowledge_proof/flagship_docker_scenario.py",
        "proof_infrastructure/governed_hybrid_knowledge_proof/indexed_bootstrap.py",
        "proof_infrastructure/governed_hybrid_knowledge_proof/security_docker_scenario.py",
        "scripts/maintenance/check_harness_observability_wiring.py",
        "scripts/maintenance/check_health_dashboard_contracts.py",
        "scripts/maintenance/check_integration_saas_honesty.py",
        "scripts/maintenance/cutover_provider_runtime_integrations.py",
        "testing_support/agent_distribution/dg001_canonical_multi_agent_diagnostic_harness.py",
        "testing_support/barrier_conditional_document_store.py",
        "testing_support/canonical_agent_lifecycle_composition.py",
        "testing_support/cross_process_spine/durable_document_store.py",
        "testing_support/delegating_failing_conditional_document_store.py",
        "testing_support/host_fixture_wiring.py",
        "testing_support/me16_mixed_harness_execution.py",
        "testing_support/obs_universal_spine/diagnostic_execution_stack.py",
        "testing_support/runtime/diagnostics/problem_persistence_test_support.py",
        "testing_support/runtime/execution/lineage/lineage_test_helpers.py",
        "testing_support/uca6c_process_restart_durable_document_store.py",
    },
)
# Files that cannot be parsed today; they must not even mention the private package.
_UNPARSEABLE_CENSUS: frozenset[str] = frozenset(
    {
        "scripts/docs/sync_pext_plan_status.py",
        "scripts/docs/validate_langchain_inventory.py",
        "scripts/maintenance/check_harness_reliability_wiring.py",
    },
)


def _is_private(module: str) -> bool:
    return module == _PRIVATE_PREFIX or module.startswith(f"{_PRIVATE_PREFIX}.")


def _imported_modules(tree: ast.AST) -> Iterable[str]:
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            yield node.module
            yield from (f"{node.module}.{alias.name}" for alias in node.names)


def _extension_scope(rel_paths: Iterable[str]) -> list[str]:
    excluded = set(_EBH3_R1_SCAN_ROOTS) | set(_UNSCANNED_ROOTS)
    return sorted(rel for rel in rel_paths if rel.split("/", 1)[0] not in excluded)


def _scan(repo_root: Path, rel_paths: Iterable[str]) -> tuple[set[str], dict[str, str]]:
    """Return importers of the private package and the unparseable files with their text."""
    importers: set[str] = set()
    unparseable: dict[str, str] = {}
    for rel in _extension_scope(rel_paths):
        text = (repo_root / rel).read_text(encoding="utf-8-sig", errors="replace")
        try:
            tree = ast.parse(text, filename=rel)
        except (SyntaxError, ValueError):
            unparseable[rel] = text
            continue
        if any(_is_private(module) for module in _imported_modules(tree)):
            importers.add(rel)
    return importers, unparseable


def _violations(repo_root: Path, rel_paths: Iterable[str]) -> list[str]:
    importers, unparseable = _scan(repo_root, rel_paths)
    found = [f"{rel}: new import of {_PRIVATE_PREFIX}" for rel in importers - _IMPORTER_CENSUS]
    found += [f"{rel}: cannot be parsed" for rel in set(unparseable) - _UNPARSEABLE_CENSUS]
    found += [
        f"{rel}: unparseable and names {_PRIVATE_PREFIX}"
        for rel, text in unparseable.items()
        if _PRIVATE_PREFIX in text
    ]
    return sorted(found)


def _tracked_python_files() -> list[str]:
    completed = subprocess.run(
        ["git", "ls-files", "-z", "--", "*.py"],
        cwd=_REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    return [rel for rel in completed.stdout.split("\0") if rel and (_REPO_ROOT / rel).is_file()]


def test_no_new_private_import_outside_ebh3_roots() -> None:
    assert _violations(_REPO_ROOT, _tracked_python_files()) == []


def test_census_has_no_stale_entry() -> None:
    importers, unparseable = _scan(_REPO_ROOT, _tracked_python_files())

    assert sorted(_IMPORTER_CENSUS - importers) == []
    assert sorted(_UNPARSEABLE_CENSUS - set(unparseable)) == []


def test_previously_uncovered_roots_are_in_the_extension_scope() -> None:
    scope_roots = {rel.split("/", 1)[0] for rel in _extension_scope(_tracked_python_files())}

    assert set(_EBH3_R1_UNCOVERED_ROOTS) <= scope_roots


@pytest.mark.parametrize("root", [*_EBH3_R1_UNCOVERED_ROOTS, "zz_new_root"])
def test_seeded_private_import_is_reported(tmp_path: Path, root: str) -> None:
    rel = f"{root}/zz_seeded.py"
    (tmp_path / root).mkdir()
    (tmp_path / rel).write_text(
        "from intergrax.integrations._shared import in_memory_document_store\n", encoding="utf-8"
    )

    assert _violations(tmp_path, [rel]) == [f"{rel}: new import of {_PRIVATE_PREFIX}"]


def test_seeded_unparseable_file_is_reported(tmp_path: Path) -> None:
    rel = "scripts/zz_broken.py"
    (tmp_path / "scripts").mkdir()
    (tmp_path / rel).write_text(f"def broken(:\n# {_PRIVATE_PREFIX}\n", encoding="utf-8")

    assert _violations(tmp_path, [rel]) == [
        f"{rel}: cannot be parsed",
        f"{rel}: unparseable and names {_PRIVATE_PREFIX}",
    ]

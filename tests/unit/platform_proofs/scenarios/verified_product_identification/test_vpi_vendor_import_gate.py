"""Permanent VPI production vendor-import architecture gate."""

from __future__ import annotations

import ast
from collections.abc import Callable
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

_REPO_ROOT = Path(__file__).resolve().parents[5]
_VPI_ROOT = _REPO_ROOT / "platform_proofs/scenarios/verified_product_identification"

_PRODUCTION_PATHS = (
    _VPI_ROOT / "application",
    _VPI_ROOT / "storage_bootstrap",
    _VPI_ROOT / "integrations",
    _VPI_ROOT / "composition",
    _VPI_ROOT / "ingest",
    _VPI_ROOT / "scripts" / "storage" / "operator_lifecycle" / "bootstrap.py",
)

_FORBIDDEN_VENDOR_ROOTS = frozenset(
    {
        "qdrant_client",
        "psycopg",
        "asyncpg",
        "openai",
        "sentence_transformers",
        "ollama",
        "weaviate",
        "chromadb",
        "pgvector",
        "torch",
        "vllm",
        "llama_cpp",
    }
)

_FORBIDDEN_VECTOR_PROVIDER_PREFIX = "intergrax.integrations.providers.vector_store.qdrant"

_PROVIDER_IMPORT_ALLOWED_PREFIXES = (
    f"{_VPI_ROOT / 'composition'}".replace("\\", "/"),
    f"{_VPI_ROOT / 'integrations/catalog_store/postgresql'}".replace("\\", "/"),
)


_VPI_REL = _VPI_ROOT.relative_to(_REPO_ROOT).as_posix()
_QDRANT = _FORBIDDEN_VECTOR_PROVIDER_PREFIX
_ADAPTERS = f"{_VPI_REL}/storage_bootstrap/adapters"
_SEARCH_STORE = f"{_VPI_REL}/integrations/search_store"

# VPI_PLUGIN_BOUNDARY_DESIGN.md section 5: vendor code is confined to these two directories.
_VENDOR_CODE_DIRECTORIES = (f"{_VPI_REL}/integrations/", f"{_ADAPTERS}/")

# Reviewed (repo path, imported module) entries. The found set must equal the register.
_REVIEWED_SDK_IMPORTS = frozenset(
    {
        (f"{_ADAPTERS}/pgvector/connection.py", "pgvector.psycopg"),
        (f"{_ADAPTERS}/pgvector/schema.py", "psycopg.sql"),
        (f"{_ADAPTERS}/pgvector/stored_row.py", "pgvector"),
        (f"{_ADAPTERS}/postgresql/schema.py", "psycopg.sql"),
        (f"{_ADAPTERS}/qdrant/adapter.py", "qdrant_client.http.models"),
    }
)
_REVIEWED_QDRANT_PROVIDER_IMPORTS = frozenset(
    {
        (f"{_ADAPTERS}/qdrant/adapter.py", f"{_QDRANT}.data_plane"),
        (f"{_ADAPTERS}/qdrant/adapter.py", f"{_QDRANT}.index_administration"),
        (f"{_ADAPTERS}/qdrant/adapter.py", f"{_QDRANT}.opens"),
        (f"{_ADAPTERS}/qdrant/adapter.py", f"{_QDRANT}.point_ids"),
        (f"{_ADAPTERS}/qdrant/configuration.py", f"{_QDRANT}.config"),
        (f"{_SEARCH_STORE}/qdrant_index_identity_resolver.py", f"{_QDRANT}.config"),
        (f"{_SEARCH_STORE}/qdrant_index_identity_resolver.py", f"{_QDRANT}.opens"),
        (f"{_SEARCH_STORE}/qdrant_vector_candidate_search_adapter.py", f"{_QDRANT}.config"),
        (f"{_SEARCH_STORE}/qdrant_vector_candidate_search_adapter.py", f"{_QDRANT}.opens"),
        (f"{_SEARCH_STORE}/vector_index_expectations.py", f"{_QDRANT}.config"),
    }
)


def _iter_production_python_files() -> list[Path]:
    files: list[Path] = []
    for path in _PRODUCTION_PATHS:
        if path.is_file():
            files.append(path)
            continue
        if not path.exists():
            continue
        files.extend(sorted(path.rglob("*.py")))
    return files


def _imported_modules(module_path: Path) -> set[str]:
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name)
        if isinstance(node, ast.ImportFrom) and node.module is not None:
            modules.add(node.module)
    return modules


def _provider_import_allowed(module_path: Path) -> bool:
    normalized = module_path.as_posix()
    return any(normalized.startswith(prefix) for prefix in _PROVIDER_IMPORT_ALLOWED_PREFIXES)


def _sdk_imports(module_paths: list[Path], repo_root: Path) -> set[tuple[str, str]]:
    return {
        (module_path.relative_to(repo_root).as_posix(), imported)
        for module_path in module_paths
        for imported in _imported_modules(module_path)
        if imported.split(".", 1)[0].casefold() in _FORBIDDEN_VENDOR_ROOTS
    }


def _qdrant_provider_imports(module_paths: list[Path], repo_root: Path) -> set[tuple[str, str]]:
    return {
        (module_path.relative_to(repo_root).as_posix(), imported)
        for module_path in module_paths
        if not _provider_import_allowed(module_path)
        for imported in _imported_modules(module_path)
        if imported.startswith(_FORBIDDEN_VECTOR_PROVIDER_PREFIX)
    }


def _register_mismatch(
    found: set[tuple[str, str]],
    register: frozenset[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (imports missing from the register, register entries no longer found)."""
    return sorted(found - register), sorted(register - found)


def test_vpi_production_vendor_sdk_imports_equal_the_reviewed_register() -> None:
    found = _sdk_imports(_iter_production_python_files(), _REPO_ROOT)
    assert _register_mismatch(found, _REVIEWED_SDK_IMPORTS) == ([], [])


def test_vpi_production_qdrant_provider_imports_equal_the_reviewed_register() -> None:
    found = _qdrant_provider_imports(_iter_production_python_files(), _REPO_ROOT)
    assert _register_mismatch(found, _REVIEWED_QDRANT_PROVIDER_IMPORTS) == ([], [])


@pytest.mark.parametrize(
    "register",
    [_REVIEWED_SDK_IMPORTS, _REVIEWED_QDRANT_PROVIDER_IMPORTS],
    ids=["sdk", "qdrant_provider"],
)
def test_reviewed_register_stays_inside_the_vendor_code_directories(
    register: frozenset[tuple[str, str]],
) -> None:
    outside = sorted(path for path, _ in register if not path.startswith(_VENDOR_CODE_DIRECTORIES))
    assert outside == []


@pytest.mark.parametrize(
    ("scan", "register", "rel_path", "imported"),
    [
        (_sdk_imports, _REVIEWED_SDK_IMPORTS, f"{_VPI_REL}/application/leak.py", "psycopg"),
        (_sdk_imports, _REVIEWED_SDK_IMPORTS, f"{_ADAPTERS}/qdrant/other.py", "qdrant_client"),
        (
            _qdrant_provider_imports,
            _REVIEWED_QDRANT_PROVIDER_IMPORTS,
            f"{_ADAPTERS}/qdrant/configuration.py",
            f"{_QDRANT}.point_ids",
        ),
    ],
    ids=["sdk_in_application", "sdk_in_unregistered_adapter", "new_module_in_registered_file"],
)
def test_unregistered_vendor_import_is_reported(
    tmp_path: Path,
    scan: Callable[[list[Path], Path], set[tuple[str, str]]],
    register: frozenset[tuple[str, str]],
    rel_path: str,
    imported: str,
) -> None:
    module_path = tmp_path / rel_path
    module_path.parent.mkdir(parents=True)
    module_path.write_text(f"import {imported}\n", encoding="utf-8")

    found = set(register) | scan([module_path], tmp_path)

    assert _register_mismatch(found, register) == ([(rel_path, imported)], [])


def test_composition_may_import_public_qdrant_plugin_api_only() -> None:
    composition_path = _VPI_ROOT / "composition" / "bootstrap_runtime.py"
    modules = _imported_modules(composition_path)
    qdrant_imports = sorted(module for module in modules if module.startswith(_FORBIDDEN_VECTOR_PROVIDER_PREFIX))
    assert qdrant_imports == [
        "intergrax.integrations.providers.vector_store.qdrant.config",
        "intergrax.integrations.providers.vector_store.qdrant.opens",
    ]


def test_platform_search_adapter_has_no_qdrant_provider_import() -> None:
    adapter_path = _VPI_ROOT / "integrations/search_store/platform_bootstrap_adapter.py"
    source = adapter_path.read_text(encoding="utf-8")
    assert "qdrant_client" not in source
    assert "QdrantClient" not in source
    assert "PointStruct" not in source
    assert "integrations.providers.vector_store.qdrant" not in source

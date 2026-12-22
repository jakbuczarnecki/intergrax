# © Artur Czarnecki. All rights reserved.

"""Product catalog declaration used by the ``apps``, ``envs`` and doctor commands."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from intergrax.applications._shared import product_manifest_registry
from intergrax.applications.cli.product_catalog import (
    PRODUCT_CATALOG_FILENAME,
    ProductCatalogNotRegisteredError,
    register_product_catalog,
)

pytestmark = pytest.mark.unit

_REPO = Path(__file__).resolve().parents[3]


@pytest.fixture
def empty_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(product_manifest_registry, "_REGISTERED", {})
    monkeypatch.setattr(sys, "path", list(sys.path))


def test_registration_module_comes_from_the_root_declaration(tmp_path: Path, empty_registry: None) -> None:
    (tmp_path / "applications").mkdir()
    (tmp_path / "applications" / "tmp_root_catalog.py").write_text(
        "from intergrax.applications._shared.product_manifest_registry import register_product_manifest\n"
        'register_product_manifest("tmp_product", object())\n',
        encoding="utf-8",
    )
    (tmp_path / PRODUCT_CATALOG_FILENAME).write_text('{"registration_module": "tmp_root_catalog"}', encoding="utf-8")

    register_product_catalog(tmp_path)

    assert [product_id for product_id, _ in product_manifest_registry.iter_product_manifests()] == ["tmp_product"]


def test_declaration_cannot_name_a_module_outside_the_repository_applications(
    tmp_path: Path, empty_registry: None
) -> None:
    (tmp_path / PRODUCT_CATALOG_FILENAME).write_text('{"registration_module": "this"}', encoding="utf-8")

    with pytest.raises(ProductCatalogNotRegisteredError, match="outside the allowlist"):
        register_product_catalog(tmp_path)


@pytest.mark.parametrize("declaration", [None, "not json", "{}", '{"registration_module": ""}'])
def test_missing_or_invalid_declaration_is_refused(
    tmp_path: Path, empty_registry: None, declaration: str | None
) -> None:
    if declaration is not None:
        (tmp_path / PRODUCT_CATALOG_FILENAME).write_text(declaration, encoding="utf-8")

    with pytest.raises(ProductCatalogNotRegisteredError, match="no product catalog is registered"):
        register_product_catalog(tmp_path)


@pytest.mark.parametrize(
    "command",
    [
        ["apps", "--root", "{root}", "list"],
        ["envs", "--root", "{root}", "list"],
        ["doctor", "health-app", "--app", "legal"],
        ["doctor", "diff-app", "--app", "legal", "--left", "1", "--right", "2"],
    ],
)
def test_command_without_declaration_says_no_catalog_is_registered(tmp_path: Path, command: list[str]) -> None:
    # The doctor commands have no --root of their own, so they run inside the empty root.
    completed = subprocess.run(
        [sys.executable, "-m", "intergrax.cli.main", *(part.format(root=tmp_path) for part in command)],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 2, completed.stderr or completed.stdout
    assert "no product catalog is registered" in completed.stdout

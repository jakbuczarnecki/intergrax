# © Artur Czarnecki. All rights reserved.

"""Proof of which product checkout a run imported. Fail closed: no proof, no run."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from benchmarks.intelligence_x.harness.profile import (
    REPOSITORY_ROOT,
    Environment,
    RunRefused,
    collect_environment,
    git_output,
)

PRODUCT_PACKAGES = ("intergrax", "agents", "applications", "testing_support")


def _locations(module: ModuleType) -> tuple[str, ...]:
    """The file of a module, or the directories of a namespace package."""
    file = module.__dict__.get("__file__")
    return (file,) if file else tuple(module.__dict__.get("__path__", ()))


def require_imported_from(root: Path) -> None:
    """Every loaded product module belongs to ``root``."""
    if "intergrax" not in sys.modules:
        raise RunRefused("intergrax is not imported")
    for name, module in tuple(sys.modules.items()):
        package = name.partition(".")[0]
        if package not in PRODUCT_PACKAGES:
            continue
        home = root.resolve() / package
        for location in _locations(module):
            if not Path(location).resolve().is_relative_to(home):
                raise RunRefused(
                    f"{name} was imported from {location}, not from {root}; another product checkout is named"
                    " with --product-root through benchmarks.intelligence_x.product_run"
                )


@dataclass(frozen=True, slots=True)
class ProductCheckout:
    """The environment of a run whose product is not the harness checkout."""

    root: Path
    environment: Environment

    def verify(self) -> None:
        """Still the same clean checkout, and still the only source of the product."""
        require_imported_from(self.root)
        if collect_environment(self.root).code_sha != self.environment.code_sha:
            raise RunRefused("the product checkout moved during the run")


def open_product(root: Path, harness_root: Path = REPOSITORY_ROOT) -> ProductCheckout:
    root = root.resolve()
    if not root.is_dir() or Path(git_output("rev-parse", "--show-toplevel", repository=root)).resolve() != root:
        raise RunRefused("--product-root must be the top directory of a git checkout")
    require_imported_from(root)
    product = collect_environment(root)
    harness = collect_environment(harness_root)
    # ``code_sha`` stays the identity of what is measured; the harness is recorded beside it.
    return ProductCheckout(root, product.model_copy(update={"harness_sha": harness.code_sha}))

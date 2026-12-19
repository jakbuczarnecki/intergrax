#!/usr/bin/env python3
"""Runtime-neutral File Exchange publication admission (SDD Core / T13).

Owns trusted-range product admission: eligible task binding, independent verifier
evidence, exact candidate/tree identity. Runtime adapters (Cursor, Codex, pre-push)
must call only this module (or the trusted ``check_file_exchange`` subprocess whose
semantics are frozen at the range base). They must not redefine acceptance or recovery.

Enforcement is local to hooks on the publishing host. Operator server-side git
transport without hooks is outside this module (D0-3).
"""

from __future__ import annotations

import importlib.util
import subprocess
import tempfile
from pathlib import Path


def _load_file_exchange_contract():
    try:
        from scripts.governance import file_exchange_contract as mod

        return mod
    except ModuleNotFoundError:
        here = Path(__file__).resolve().parent
        path = here / "file_exchange_contract.py"
        spec = importlib.util.spec_from_file_location("file_exchange_contract", path)
        if spec is None or spec.loader is None:
            raise ImportError("file_exchange_contract unavailable")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod


fxc = _load_file_exchange_contract()
_GIT = fxc.git

LACKS_ENFORCEMENT = "Range base lacks File Exchange prepublication enforcement"


def extract_trusted_checker(repo: Path, base: str, tmp: Path) -> Path | None:
    """Materialize ``check_file_exchange`` + contract from ``base`` when T13 is present."""
    base = fxc.sha(base)
    names = ("check_file_exchange.py", "file_exchange_contract.py")
    texts: list[str] = []
    for name in names:
        try:
            texts.append(_GIT(repo, "show", f"{base}:scripts/governance/{name}"))
        except subprocess.CalledProcessError:
            return None
    if not texts or '"--from"' not in texts[0] or 'add_parser("range")' not in texts[0]:
        return None
    if "product_prepublication_error" not in texts[0]:
        return None
    for name, body in zip(names, texts, strict=True):
        (tmp / name).write_text(body, encoding="utf-8", newline="\n")
    return tmp / names[0]


def _load_checker_module(checker: Path):
    spec = importlib.util.spec_from_file_location("igx_fx_trusted_admission", checker)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fallback_prepublish_error(repo: Path, base: str, tip: str, host_root: Path) -> str | None:
    checker = host_root / "scripts" / "governance" / "check_file_exchange.py"
    if not checker.is_file():
        return LACKS_ENFORCEMENT
    module = _load_checker_module(checker)
    if module is None or not hasattr(module, "product_prepublication_error"):
        return LACKS_ENFORCEMENT
    return module.product_prepublication_error(repo, base, tip)


def trusted_product_publication_admission_error(
    repo: Path, base: str, tip: str, *, host_root: Path | None = None
) -> str | None:
    """Return an error when bound product admission fails; ``None`` when allowed."""
    with tempfile.TemporaryDirectory(prefix="igx-fx-admission-") as raw:
        tmp = Path(raw)
        checker = extract_trusted_checker(repo, base, tmp)
        if checker is not None:
            module = _load_checker_module(checker)
            if module is not None and hasattr(module, "product_prepublication_error"):
                return module.product_prepublication_error(repo, base, tip)
    if host_root is not None:
        return _fallback_prepublish_error(repo, base, tip, host_root)
    return LACKS_ENFORCEMENT


def load_admission_module(repo_root: Path):
    """Load this module from ``repo_root`` for adapter use without package imports."""
    path = repo_root / "scripts" / "governance" / "file_exchange_publication_admission.py"
    spec = importlib.util.spec_from_file_location("igx_file_exchange_publication_admission", path)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

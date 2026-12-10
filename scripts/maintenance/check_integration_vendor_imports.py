#!/usr/bin/env python3
# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Verify vendor SDK imports stay inside approved boundary modules (integrations, rag, agents)."""

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
INTERGRAX = ROOT / "intergrax"
SDK_SCAN_ROOTS = ("intergrax", "agents", "applications")

# LLM vendor SDKs (ECS-S3-02, EQOA-A4-018): importable only in the sanctioned provider
# modules below; dotted names match the module and its submodules.
LLM_VENDOR_SDKS = ("ollama", "anthropic", "google.genai", "mistralai", "cohere")

LLM_SDK_ALLOWED_PREFIXES = ("intergrax/llm_adapters/providers/",)
LLM_SDK_ALLOWED_FILES = ("intergrax/integrations/providers/rerank_provider/cohere_rerank/opens.py",)

VENDOR_MODULES = frozenset(
    {
        "chromadb",
        "cohere",
        "openpyxl",
        "whisper",
        "yt_dlp",
        "pinecone",
        "qdrant_client",
        "redis",
        "boto3",
        "googleapiclient",
        "weaviate",
        "pymilvus",
        "sentry_sdk",
    }
)

# Vendor SDK imports are allowed only in named provider-internal boundary modules
# under ``integrations/providers/**`` (not arbitrary filenames in the provider tree).
INTEGRATION_PROVIDER_VENDOR_BOUNDARY_NAMES = frozenset(
    {
        "opens.py",
        "schema.py",
        "rag_store.py",
        "index_administration.py",
        "web_client.py",
        "client.py",
        "client_factory.py",
    }
)

INTEGRATION_PROVIDER_VENDOR_BOUNDARY_SUFFIXES = (
    "/_shared/p3/factories.py",
    "/_shared/p3/clients.py",
)

RAG_ALLOWED_SUFFIXES = (
    "/opens.py",
    "/rag_store.py",
    "/client.py",
)


def _is_allowed(path: Path, *, scope: str) -> bool:
    posix = path.as_posix()
    if scope == "integrations":
        if "/integrations/providers/" not in posix:
            return True
        if path.name in INTEGRATION_PROVIDER_VENDOR_BOUNDARY_NAMES:
            return True
        return any(posix.endswith(suffix) for suffix in INTEGRATION_PROVIDER_VENDOR_BOUNDARY_SUFFIXES)
    if scope == "rag":
        if "/rag/" not in posix:
            return True
        return any(posix.endswith(suffix) for suffix in RAG_ALLOWED_SUFFIXES)
    if scope == "agents":
        return "/agents/" not in posix
    return True


class UnparseableSource(Exception):
    """A scanned file cannot be read or parsed; the gate treats it as a violation (fail-closed)."""

    def __init__(self, error: Exception) -> None:
        super().__init__(f"{type(error).__name__}: {error}")
        self.error_class = type(error).__name__


def _parse(path: Path) -> ast.AST:
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except (SyntaxError, ValueError, UnicodeDecodeError, OSError) as exc:
        raise UnparseableSource(exc) from exc


def _collect_imports(path: Path) -> list[tuple[str, str]]:
    tree = _parse(path)
    hits: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in VENDOR_MODULES:
                    hits.append((root, alias.name))
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in VENDOR_MODULES:
                hits.append((root, node.module))
    return hits


def _sdk_of(module: str) -> str | None:
    for sdk in LLM_VENDOR_SDKS:
        if module == sdk or module.startswith(sdk + "."):
            return sdk
    return None


def _collect_sdk_imports(path: Path) -> list[tuple[str, str]]:
    """Return (sdk, imported name) pairs for the five LLM vendor SDKs."""
    tree = _parse(path)
    hits: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module] + [f"{node.module}.{alias.name}" for alias in node.names]
        else:
            continue
        for name in names:
            sdk = _sdk_of(name)
            if sdk is not None:
                hits.append((sdk, name))
                break
    return hits


def _is_sdk_sanctioned(path: Path, *, root: Path) -> bool:
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return False
    return rel.startswith(LLM_SDK_ALLOWED_PREFIXES) or rel in LLM_SDK_ALLOWED_FILES


def scan_llm_sdk_boundary(root: Path = ROOT) -> list[str]:
    violations: list[str] = []
    for top in SDK_SCAN_ROOTS:
        base = root / top
        if not base.is_dir():
            continue
        for path in base.rglob("*.py"):
            if _is_sdk_sanctioned(path, root=root):
                continue
            rel = path.relative_to(root).as_posix()
            try:
                hits = _collect_sdk_imports(path)
            except UnparseableSource as exc:
                violations.append(f"[llm-sdk] {rel}: unparseable source ({exc})")
                continue
            for sdk, name in hits:
                violations.append(f"[llm-sdk] {rel}: import {name} (vendor {sdk})")
    return violations


def _scan_scope(scope: str) -> list[str]:
    violations: list[str] = []
    for path in INTERGRAX.rglob("*.py"):
        if _is_allowed(path, scope=scope):
            continue
        rel = path.relative_to(ROOT)
        try:
            hits = _collect_imports(path)
        except UnparseableSource as exc:
            violations.append(f"[{scope}] {rel}: unparseable source ({exc})")
            continue
        for root, mod in hits:
            violations.append(f"[{scope}] {rel}: import {mod} (vendor {root})")
    return violations


def main() -> int:
    violations: list[str] = []
    for scope in ("integrations", "rag", "agents"):
        violations.extend(_scan_scope(scope))
    violations.extend(scan_llm_sdk_boundary(ROOT))
    if violations:
        print("Vendor import boundary violations:")
        for line in sorted(set(violations)):
            print(f"  - {line}")
        return 1
    print("OK: no vendor imports outside approved boundary modules.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

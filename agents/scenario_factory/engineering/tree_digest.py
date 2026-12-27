# © Artur Czarnecki. All rights reserved.

"""CF-8 ``generated_tree_digest`` of a generated package (SFX_CANONICALIZATION.md, TV-13)."""

from __future__ import annotations

from pathlib import Path

from intergrax.contracts.validation import compute_sha256_content_digest

from agents.scenario_factory.canonical import canonical_digest

from .errors import WorkspaceRefused

_INTERPRETER_CACHE = "__pycache__"


def tree_files(root: Path) -> dict[str, Path]:
    """Files below ``root`` keyed by relative POSIX path; interpreter caches are not generated output."""
    if not root.is_dir():
        raise WorkspaceRefused("the generated tree is not a directory")
    files: dict[str, Path] = {}
    for path in root.rglob("*"):
        relative = path.relative_to(root)
        if _INTERPRETER_CACHE in relative.parts:
            continue
        if path.is_symlink() or path.is_junction():
            raise WorkspaceRefused(f"links are not allowed in a generated tree: {relative.as_posix()}")
        if path.is_file():
            files[relative.as_posix()] = path
    return files


def generated_tree_digest(root: Path) -> str:
    """CF-8 digest of the sorted ``[relative_posix_path, file_digest]`` pairs of the file bytes."""
    files = tree_files(root)
    return canonical_digest([[name, compute_sha256_content_digest(files[name].read_bytes())] for name in sorted(files)])

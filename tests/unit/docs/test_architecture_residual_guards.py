# © Artur Czarnecki. All rights reserved.

"""AFS-W2-02 residual guards over every architecture and capability document.

Three classes are guarded for the whole tree (satellites included): relative Markdown links resolve,
backtick-quoted `.py` repository paths exist, and no line has an odd number of backticks outside fenced code.
A path may be written as a suffix of its real location (`cli/run.py`) and must match a tracked file;
wildcard and elided (`...`) citations are rejected.
Paths that the text itself presents as removed, historical or third-party are listed in
`ACCEPTED_ABSENT` with the reason.
"""

from __future__ import annotations

import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest
from tests.unit.docs.public_link_integrity import (
    REPO_ROOT,
    extract_local_refs,
    is_local_ref,
    resolve_local_target,
)

pytestmark = pytest.mark.unit

DOC_ROOTS = (
    REPO_ROOT / "docs" / "project" / "architecture",
    REPO_ROOT / "docs" / "project" / "capabilities",
)

# path -> reason.
_RETIRED = "retired module named in a design-history record"
_PLAN = "file named in the token optimization record; not present"
# Each entry is a path the document names although the file is absent from the tree.
ACCEPTED_ABSENT: dict[str, str] = {
    "intergrax/contracts/decision.py": "listed as REMOVED (MP-4R1) in the legacy inventory",
    "intergrax/contracts/approval.py": "listed as REMOVED (MP-4R2) in the legacy inventory",
    "scripts/check_langgraph_not_required.py": "quoted as the stale reference an earlier gate run exposed",
    "transformers/integrations/tensor_parallel.py": "third-party package path in an installation-gate log",
    "transformers/utils/import_utils.py": "third-party package path in an installation-gate log",
    "agents/*/steps/pipeline.py": "listed as Removed in the migration table",
    "intergrax/runtime/architecture/obs_diag_x3_ast_gates.py": "DP-13 ruling recorded at 2ab57e36d; module has moved",
    "applications/lab_application/docker/runtime-context/intergrax/supervisor/supervisor_to_state_graph.py": _RETIRED,  # noqa: E501
    "applications/lab_application/docker/runtime-context/intergrax/websearch/integration/langgraph_nodes.py": _RETIRED,  # noqa: E501
    "applications/local_workspace_application/docker/runtime-context/intergrax/supervisor/supervisor_to_state_graph.py": _RETIRED,  # noqa: E501
    "applications/local_workspace_application/docker/runtime-context/intergrax/websearch/integration/langgraph_nodes.py": _RETIRED,  # noqa: E501
    "applications/_shared/nexus_factory.py": _RETIRED,
    "intergrax/contracts/migrations/agent_run_v1_to_v2.py": _RETIRED,
    "intergrax/runtime/critic/contracts.py": _RETIRED,
    "intergrax/runtime/critic/critic_orchestrator.py": _RETIRED,
    "intergrax/runtime/critic/trace.py": _RETIRED,
    "intergrax/runtime/nexus/planning/step_executor.py": _RETIRED,
    "runtime/nexus/planning/step_executor.py": _RETIRED,
    "intergrax/runtime/token_optimization/optimizer.py": _PLAN,
    "scripts/check_compression_receipts.py": _PLAN,
    "scripts/check_memory_compression_receipts.py": _PLAN,
    "scripts/check_output_policy_wiring.py": _PLAN,
    "scripts/check_token_optimization_contracts.py": _PLAN,
}

_SKIP_DIRS = frozenset({".git", ".venv", ".tmp", ".claude", "_wt", "node_modules", "__pycache__", ".mypy_cache"})
_INLINE_CODE = re.compile(r"`([^`\n]+)`")
_PY_PATH = re.compile(r"(?<![\w.*/-])(?:[\w.*-]+/)+[\w.*-]+\.py(?!\w)")


def _doc_files() -> list[Path]:
    return sorted(path for root in DOC_ROOTS for path in root.rglob("*.md"))


def _label(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


@lru_cache(maxsize=1)
def _python_files() -> tuple[str, ...]:
    """Tracked `.py` files only; untracked or ignored files must not satisfy a citation."""
    out = subprocess.run(["git", "ls-files", "*.py"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout
    return tuple(line for line in out.splitlines() if line)


def _exists(path: str) -> bool:
    return exists_in(path, _python_files())


def exists_in(path: str, files: tuple[str, ...]) -> bool:
    """A citation is a tracked file, or a suffix of one; wildcards and elisions are not accepted."""
    if "*" in path or "..." in path:
        return False
    return any(f == path or f.endswith("/" + path) for f in files)


def _text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def test_architecture_documents_are_found() -> None:
    labels = {_label(p) for p in _doc_files()}

    assert "docs/project/architecture/TOOLS.md" in labels
    assert any("/satellites/" in label for label in labels)


def test_relative_links_resolve_in_every_architecture_and_capability_document() -> None:
    broken: list[str] = []
    for doc in _doc_files():
        for ref in sorted({r for r in extract_local_refs(_text(doc)) if is_local_ref(r)}):
            target = resolve_local_target(doc.parent, ref)
            if target is not None and not target.exists():
                broken.append(f"{_label(doc)} -> {ref}")

    assert not broken, f"{len(broken)} broken relative links: {broken[:20]}"


def test_cited_python_paths_exist_in_every_architecture_and_capability_document() -> None:
    missing: list[str] = []
    for doc in _doc_files():
        cited = {p for span in _INLINE_CODE.findall(_text(doc)) for p in _PY_PATH.findall(span)}
        missing.extend(f"{_label(doc)} -> {p}" for p in sorted(cited) if p not in ACCEPTED_ABSENT and not _exists(p))

    assert not missing, f"{len(missing)} cited files do not exist: {missing[:20]}"


def test_accepted_absent_entries_are_still_needed() -> None:
    cited: set[str] = set()
    for doc in _doc_files():
        cited.update(p for span in _INLINE_CODE.findall(_text(doc)) for p in _PY_PATH.findall(span))

    stale = sorted(p for p in ACCEPTED_ABSENT if p not in cited or _exists(p))

    assert not stale, f"Remove stale accepted-absent entries: {stale}"


def test_citation_rule_rejects_untracked_and_wildcard_paths() -> None:
    tracked = ("intergrax/runtime/nexus/uaep/uaep_executor.py",)

    assert exists_in("runtime/nexus/uaep/uaep_executor.py", tracked)
    assert not exists_in("intergrax/agents/uaep.py", tracked)
    assert not exists_in("intergrax/runtime/nexus/uaep/uaep_*.py", tracked)
    assert not exists_in("intergrax/.../uaep_executor.py", tracked)


def _odd_backtick_lines(text: str) -> list[int]:
    odd: list[int] = []
    fenced = False
    for number, line in enumerate(text.splitlines(), start=1):
        if line.lstrip().startswith("```"):
            fenced = not fenced
            continue
        if not fenced and line.count("`") % 2:
            odd.append(number)
    return odd


def test_no_odd_backtick_lines_in_architecture_and_capability_documents() -> None:
    bad = [f"{_label(doc)}:{n}" for doc in _doc_files() for n in _odd_backtick_lines(_text(doc))]

    assert not bad, f"{len(bad)} lines with an unbalanced backtick: {bad[:20]}"


def test_odd_backtick_check_flags_a_stray_backtick_and_skips_fences() -> None:
    text = "ok `a` and `b`\nbad `a` (`b` modules`\n```\nfenced `odd\n```\n"

    assert _odd_backtick_lines(text) == [2]

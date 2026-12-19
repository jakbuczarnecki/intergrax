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
from fnmatch import fnmatch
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

_REMOVED = "named in the text as removed or retired"
_GENERATED = "generated build copy (see LANGGRAPH_LEGACY_RETIREMENT_REVIEW.md); not tracked"
_THIRD_PARTY = "third-party package path in a gate log"
_PLAN = "named in the token optimization plan; the document states it is not present"
_ARCH = "docs/project/architecture/"
_CAP = "docs/project/capabilities/architecture/"
_RT = "applications/{}/docker/runtime-context/intergrax/"
_COPIES = tuple(
    _RT.format(app) + leaf
    for app in ("lab_application", "local_workspace_application")
    for leaf in ("supervisor/supervisor_to_state_graph.py", "websearch/integration/langgraph_nodes.py")
)

# (document, path) -> reason. Each entry is a path that one document names although no tracked file matches.
ACCEPTED_ABSENT: dict[tuple[str, str], str] = {
    (_ARCH + "AGENT_CONTRACTS_AND_ASSEMBLY.md", "agents/*/steps/pipeline.py"): _REMOVED,
    (_ARCH + "DECISION_APPROVAL_GOVERNANCE.md", "intergrax/contracts/decision.py"): _REMOVED,
    (_ARCH + "DECISION_APPROVAL_GOVERNANCE.md", "intergrax/contracts/approval.py"): _REMOVED,
    (_CAP + "MULTIPLAYER_AI.md", "intergrax/contracts/approval.py"): _REMOVED,
    (_ARCH + "satellites/CRITIC_VERIFICATION_extended_depth.md", "intergrax/runtime/critic/contracts.py"): _REMOVED,
    (
        _ARCH + "satellites/CRITIC_VERIFICATION_extended_depth.md",
        "intergrax/runtime/critic/critic_orchestrator.py",
    ): _REMOVED,
    (_ARCH + "satellites/OBSERVABILITY_extended_depth.md", "intergrax/runtime/critic/trace.py"): _REMOVED,
    (
        _ARCH + "satellites/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md",
        "runtime/nexus/planning/step_executor.py",
    ): _REMOVED,
    (_ARCH + "PLATFORM_FOUNDATION.md", "intergrax/runtime/architecture/obs_diag_x3_ast_gates.py"): (
        "DP-13 ruling recorded at 2ab57e36d; module has moved"
    ),
    (_CAP + "satellites/LANGCHAIN_INDEPENDENCE_FINAL_SYSTEM_GATE.md", "scripts/check_langgraph_not_required.py"): (
        "quoted as the stale reference an earlier gate run exposed"
    ),
    (
        _CAP + "satellites/LANGCHAIN_COMPATIBILITY_INSTALLATION_GATE.md",
        "transformers/integrations/tensor_parallel.py",
    ): (_THIRD_PARTY),
    (
        _CAP + "satellites/LANGCHAIN_COMPATIBILITY_STABILITY_FORENSICS.md",
        "transformers/integrations/tensor_parallel.py",
    ): (_THIRD_PARTY),
    (_CAP + "satellites/LANGCHAIN_COMPATIBILITY_STABILITY_FORENSICS.md", "transformers/utils/import_utils.py"): (
        _THIRD_PARTY
    ),
    (_CAP + "TOKEN_OPTIMIZATION.md", "intergrax/runtime/token_optimization/optimizer.py"): (
        "the row states the slice is not present"
    ),
}
for _doc in ("satellites/LANGCHAIN_INDEPENDENCE_CLOSEOUT.md", "satellites/LANGGRAPH_LEGACY_RETIREMENT_REVIEW.md"):
    for _copy in _COPIES:
        ACCEPTED_ABSENT[(_CAP + _doc, _copy)] = _GENERATED
for _script in (
    "check_compression_receipts",
    "check_memory_compression_receipts",
    "check_output_policy_wiring",
    "check_token_optimization_contracts",
):
    ACCEPTED_ABSENT[("docs/project/capabilities/plan/TOKEN_OPTIMIZATION.md", f"scripts/{_script}.py")] = _PLAN

# Directory-level and placeholder citations: (glob over tracked files) must match at least one file.
GLOB_CITATIONS: tuple[str, ...] = (
    "applications/*/host/factory.py",
    "applications/*/manifest.py",
    "applications/*/mcp/server.py",
    "integrations/providers/*/opens.py",
    "providers/speech_provider/*/manifest.py",
    "intergrax/applications/_shared/*_wiring.py",
    "intergrax/applications/_shared/memory_*_wiring.py",
    "intergrax/memory/contracts/*.py",
    "intergrax/agents/authoring/patterns/*.py",
    "intergrax/runtime/nexus/tracing/*.py",
    "intergrax/contracts/enterprise_reliability/reconciliation*.py",
    "intergrax/runtime/enterprise_reliability/reconciliation_*.py",
    "scripts/proof/ds_e2e_*.py",
    "scripts/qualification/evol_x_*.py",
)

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
        missing.extend(
            f"{_label(doc)} -> {p}" for p in sorted(cited) if (_label(doc), p) not in ACCEPTED_ABSENT and not _exists(p)
        )

    assert not missing, f"{len(missing)} cited files do not exist: {missing[:20]}"


def test_accepted_absent_entries_are_still_needed() -> None:
    stale: list[tuple[str, str]] = []
    for doc, path in ACCEPTED_ABSENT:
        cited = {p for span in _INLINE_CODE.findall(_text(REPO_ROOT / doc)) for p in _PY_PATH.findall(span)}
        if path not in cited or _exists(path):
            stale.append((doc, path))

    assert not stale, f"Remove stale accepted-absent entries: {stale}"


def test_glob_and_placeholder_citations_match_tracked_files() -> None:
    files = _python_files()
    unmatched = [g for g in GLOB_CITATIONS if not any(fnmatch(f, g) or fnmatch(f, "*/" + g) for f in files)]

    assert not unmatched, f"Glob citations without a tracked match: {unmatched}"


def test_placeholder_citations_are_listed() -> None:
    placeholder = re.compile(r"(?<![\w.*/-])(?:[\w.*-]+/)*<[\w-]+>(?:/[\w.*-]+)*\.py")
    found: set[str] = set()
    for doc in _doc_files():
        for span in _INLINE_CODE.findall(_text(doc)):
            found.update(m.group(0) for m in placeholder.finditer(span))
    normalised = {re.sub(r"<[\w-]+>", "*", f) for f in found}

    assert normalised <= set(GLOB_CITATIONS), f"Add to GLOB_CITATIONS: {sorted(normalised - set(GLOB_CITATIONS))}"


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

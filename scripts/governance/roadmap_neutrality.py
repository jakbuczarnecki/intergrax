"""Roadmap Neutrality Gate: the Execution Environment (EE) must not depend on any roadmap.

The EE says HOW; the Operator-assigned task and its cited sources say WHAT. This gate detects
semantic and structural dependencies of EE surfaces on delivery-layer content. It never lists
today's roadmap names: it matches shapes (delivery-layer tree paths, roadmap-artifact tokens,
decision/requirement/wave/program identifiers, task-scoped instructions, domain tables) and, for
code surfaces, string literals equal to an existing ``coordination/<dir>`` directory name.

Plain ticket IDs used as provenance and the canonical trailer ticket are allowed. A markdown file
under ``agent-env/{skills,rules,agents}/`` (or their generated adapters) whose YAML front matter declares
``toolkit: <name>`` is a declared product toolkit: only the path detector is waived and it must be
explicit-only. Anywhere else ``toolkit:`` is ignored.

Files hash-pinned in ``governance/TRUSTED_POLICY_PIN.yaml`` are scanned too; while the file still equals its
pinned hash, findings are non-failing ``operator-owned`` notices (only the Operator can change such a file).

CLI: ``python -m scripts.governance.roadmap_neutrality [--root PATH]`` (exit 1 on failing findings;
operator-owned notices are printed and do not fail).
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

# Delivery-layer (B) trees per docs/project/technical/devos/ARCHITECTURE.md; EE surfaces must not
# name concrete paths below them (placeholders such as <slug> are allowed).
DELIVERY_TREES = (
    "docs/project/maintainers/qualification",
    "docs/project/maintainers/plans",
    "docs/project/capabilities/plan",
    "governance/tickets/plans",
    "docs/product",
)
# Coordination files that are EE templates/instructions, not domains.
_COORD_NON_DOMAIN = r"(?![A-Z_]+\.md)"
_TEXT_SUFFIXES = {".md", ".mdc", ".json", ".toml", ".yaml", ".yml", ".txt", ".py", ".sh", ".ps1"}
_ARTIFACT_WORDS = "|".join(
    ("ROADMAP", "MASTER[_-]PLAN", "CLOSURE[_-]MATRIX", "REQUIREMENT[_-]TRACE", "COMPLETION[_-]PLAN")
)
# A code line may carry this marker (with a reason) when it names a delivery-layer path as a mechanism.
_ALLOW = "neutrality-allow:"
# The gate and its test necessarily contain the detector tokens; excluded by path, never by string splitting.
_SELF_EXCLUDED = frozenset(
    {"scripts/governance/roadmap_neutrality.py", "tests/unit/governance/test_roadmap_neutrality.py"}
)
# Versioned File Exchange protocol identifiers (REPORT template 1.5 section heading, validated by existing
# tooling and present in published reports). An exact, closed list; any other occurrence is still a finding.
_PROTOCOL_TOKENS = ("## 4. ROADMAP PROGRESS & Remaining Work",)
_FRONT = re.compile(r"\A---\r?\n(.*?)\r?\n---", re.S)
_TOOLKIT = re.compile(r"^toolkit:[ \t]*(\S.*)$", re.M)
_DOMAIN_TABLE = "|".join(("Domain", "Roadmap", "Campaign", "Program"))

_PATH = re.compile(r"(?:" + "|".join(re.escape(t) for t in DELIVERY_TREES) + r")/(?![<{*$])[\w./-]*")
# Relative spellings of the same trees (``../maintainers/plans/...``, ``../../maintainers/qualification/``).
_REL_PATH = re.compile(
    r"(?:\.\./)+(?:maintainers/qualification|maintainers/plans|capabilities/plan|tickets/plans|product)/"
    r"(?![<{*$])[\w./-]*"
)
_COORD_PATH = re.compile(r"\bcoordination/" + _COORD_NON_DOMAIN + r"([a-z0-9][a-z0-9-]*)/(?![<{*$])")
_DETECTORS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("artifact", re.compile(r"\b[A-Z0-9_-]*(?:" + _ARTIFACT_WORDS + r")[A-Z0-9_-]*(?:\.md)?\b")),
    ("decision", re.compile(r"\bOD-[A-Z0-9]+(?:[- ][A-Z0-9]+)*\b")),
    ("requirement-id", re.compile(r"\b[A-Z]{2,6}-[A-Z]{2,5}-\d{2,}[A-Z]?\b")),
    ("wave-id", re.compile(r"\b[A-Z]{2,5}(?:-V\d+)?-W\d+\b")),
    ("program-code", re.compile(r"\b[A-Z]{2,}(?:-[A-Z]{2,})*-X\b|\bFRZ-")),
    (
        "task-scoped",
        re.compile(r"T-IGX-\d{3}-[A-Z]\)?\s+only|\bonly\s+(?:for\s+)?T-IGX-\d{3}|T-IGX-\d{3}-[A-Z] D\d-\d"),
    ),
    ("domain-table", re.compile(r"^\|\s*(?:" + _DOMAIN_TABLE + r")\s*\|", re.M)),
)


@dataclass(frozen=True)
class Finding:
    file: str
    line: int
    detector: str
    excerpt: str
    operator_owned: bool = False

    def render(self) -> str:
        tag = " [operator-owned]" if self.operator_owned else ""
        return f"roadmap-neutrality:{tag} {self.file}:{self.line} {self.detector}: {self.excerpt}"


def _pins(root: Path) -> dict[str, str]:
    """Path -> pinned SHA-256 from the Operator-owned trusted policy pin (empty when absent)."""
    pin = root / "governance" / "TRUSTED_POLICY_PIN.yaml"
    if not pin.is_file():
        return {}
    text = pin.read_text(encoding="utf-8", errors="replace")
    return dict(re.findall(r"^  ([\w./-]+): ([0-9a-f]{64})\s*$", text, re.M))


def _matches_pin(root: Path, rel: str, pinned: str) -> bool:
    """True when the file still equals its pin: SHA-256 of the git HEAD blob (the pin definition, see
    verify_trusted_policy_pin.file_sha256) and of the working-tree bytes (LF-normalised), so an uncommitted
    edit never counts as operator-owned."""
    path = root / rel
    try:
        text_bytes = path.read_bytes().replace(b"\r\n", b"\n")
    except OSError:
        return False
    if pinned not in (hashlib.sha256(text_bytes).hexdigest(), hashlib.sha256(path.read_bytes()).hexdigest()):
        return False
    try:
        blob = subprocess.check_output(["git", "rev-parse", f"HEAD:{rel}"], cwd=root, stderr=subprocess.DEVNULL).strip()
        data = subprocess.check_output(["git", "cat-file", "blob", blob], cwd=root, stderr=subprocess.DEVNULL)
    except (subprocess.CalledProcessError, OSError):
        data = text_bytes  # not a tracked file (or no git): LF-normalised working bytes
    return hashlib.sha256(data).hexdigest() == pinned


def surfaces(root: Path) -> list[Path]:
    """EE surfaces scanned by the gate (agent instructions, adapters, hooks, EE scripts, devos docs)."""
    out: set[Path] = set()
    for name in ("AGENTS.md", "CLAUDE.md", "AGENTS.override.md", "agent-env/README.md"):
        out.add(root / name)
    globs = (
        "agent-env/rules/*.md",
        "agent-env/skills/**/*",
        "agent-env/agents/*.md",
        ".claude/**/*",
        ".cursor/**/*",
        ".codex/**/*",
        "coordination/*.md",
        "docs/project/technical/devos/**/*.md",
        "scripts/hooks/*.py",
        "scripts/cursor/*.py",
        "scripts/governance/file_exchange_*.py",
        "scripts/governance/check_file_exchange.py",
        "scripts/governance/sync_agent_env.py",
        "governance/agent-control-plane/**/*",
        "scripts/ci/**/*",
    )
    for pattern in globs:
        out.update(root.glob(pattern))
    keep = []
    for path in out:
        if not path.is_file() or path.suffix.lower() not in _TEXT_SUFFIXES:
            continue
        rel = path.relative_to(root).as_posix()
        if rel.startswith((".cursor/publication/", ".claude/worktrees/")) or "__pycache__" in rel:
            continue
        if rel in _SELF_EXCLUDED:
            continue
        if rel.endswith("settings.local.json"):
            continue
        keep.append(path)
    return sorted(keep)


def _domains(root: Path) -> list[str]:
    base = root / "coordination"
    if not base.is_dir():
        return []
    return sorted(d.name for d in base.iterdir() if d.is_dir() and re.fullmatch(r"[a-z0-9][a-z0-9-]*", d.name))


def _domain_regex(slug: str, code: bool) -> re.Pattern[str]:
    """Code: the slug as a whole string literal. Prose/config: only unmistakable domain mentions, so a
    one-word slug used as an English word is not a finding. A multi-word slug also matches
    case-insensitively with ``-``, ``_`` or space separators (``ARCH_FREEZE``, ``Arch Freeze``)."""
    words = slug.split("-")
    if len(words) > 1:
        var = r"[-_ ]".join(re.escape(w) for w in words)
        if code:
            return re.compile(r"""(["'])""" + var + r"\1", re.I)
        return re.compile(r"(?<![A-Za-z0-9])" + var + r"(?![A-Za-z0-9])|`" + var + "`|/" + var + "|" + var + "/", re.I)
    s = re.escape(slug)
    if code:
        return re.compile(r"""(["'])""" + s + r"\1")
    return re.compile("|".join(["`" + s + "`", "/" + s + r"(?![\w-])", r"(?<![\w-])" + s + "/"]))


def _line(text: str, pos: int) -> int:
    return text.count("\n", 0, pos) + 1


def _toolkit_problem(rel: str, front: str) -> str | None:
    if rel.startswith("agent-env/skills/") and not re.search(r"^disable-model-invocation:[ \t]*true\b", front, re.M):
        return "toolkit skill must set disable-model-invocation: true"
    if rel.startswith("agent-env/rules/") and not re.search(r"^loading:[ \t]*explicit\b", front, re.M):
        return "toolkit rule must set loading: explicit"
    if rel.startswith("agent-env/agents/") and Path(rel).name.startswith("igx-"):
        return "toolkit agent must not be prefixed igx-"
    return None


_TOOLKIT_ROOTS = ("agent-env/skills/", "agent-env/rules/", "agent-env/agents/")
_TOOLKIT_ADAPTERS = (".claude/", ".cursor/", ".codex/")


def _toolkit_allowed(rel: str) -> bool:
    """``toolkit:`` is honoured only in the toolkit SSOT trees and their generated adapters."""
    return rel.startswith(_TOOLKIT_ROOTS) or rel.startswith(_TOOLKIT_ADAPTERS)


def scan_file(root: Path, path: Path, domains: list[str] | None = None) -> list[Finding]:
    rel = path.relative_to(root).as_posix()
    text = path.read_text(encoding="utf-8", errors="replace")
    findings: list[Finding] = []
    if rel.startswith("coordination/"):
        for token in _PROTOCOL_TOKENS:
            text = text.replace(token, " " * len(token))
    toolkit = False
    if path.suffix == ".md" and _toolkit_allowed(rel):
        front = _FRONT.match(text)
        if front and _TOOLKIT.search(front[1]):
            toolkit = True
            problem = _toolkit_problem(rel, front[1])
            if problem:
                findings.append(Finding(rel, 1, "toolkit-explicit-only", problem))
    spans: list[tuple[str, re.Pattern[str]]] = (
        [] if toolkit else [("path", _PATH), ("path", _REL_PATH), ("path", _COORD_PATH)]
    )
    spans.extend(_DETECTORS)
    seen: set[tuple[int, str]] = set()
    for name, rx in spans:
        for m in rx.finditer(text):
            line = _line(text, m.start())
            if (line, name) not in seen:
                seen.add((line, name))
                findings.append(Finding(rel, line, name, m.group(0).strip()[:80]))
    for slug in domains if domains is not None else _domains(root):
        for m in _domain_regex(slug, path.suffix == ".py").finditer(text):
            line = _line(text, m.start())
            if (line, "domain-literal") not in seen:
                seen.add((line, "domain-literal"))
                findings.append(Finding(rel, line, "domain-literal", m.group(0)[:80]))
    if path.suffix == ".py":
        lines = text.splitlines()
        findings = [f for f in findings if f.line > len(lines) or _ALLOW not in lines[f.line - 1]]
    return findings


def scan_all(root: Path) -> tuple[list[Finding], list[Finding]]:
    """(failing findings, operator-owned notices). A pinned file whose hash still matches its pin yields notices."""
    root = Path(root)
    domains = _domains(root)
    pins = _pins(root)
    failing: list[Finding] = []
    notices: list[Finding] = []
    for path in surfaces(root):
        found = scan_file(root, path, domains)
        rel = path.relative_to(root).as_posix()
        if found and rel in pins and _matches_pin(root, rel, pins[rel]):
            notices.extend(replace(f, operator_owned=True) for f in found)
        else:
            failing.extend(found)
    return failing, notices


def scan(root: Path) -> list[Finding]:
    """Failing findings only."""
    return scan_all(root)[0]


def notices(root: Path) -> list[Finding]:
    """Non-failing operator-owned notices."""
    return scan_all(root)[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args(argv)
    findings, owned = scan_all(args.root)
    for f in owned:
        print(f.render())
    for f in findings:
        print(f.render())
    print(f"roadmap-neutrality: {len(findings)} finding(s), {len(owned)} operator-owned notice(s)")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())

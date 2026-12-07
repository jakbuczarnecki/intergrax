"""Standing mandate M-000 (T-IGX-012-A): standard product work without an individual mandate.

M-000 must stay a narrow, roadmap-independent authorization: it parses under the shared contract, admits only
agent-mergeable product paths, never reaches an elevated or protected tier, never reaches a requirement document of
another mandate, and resolves for a chat-task ticket through the unchanged ``mandate.check_trusted``.
"""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
import yaml
from scripts.governance import mandate as md

REPO = Path(__file__).resolve().parents[3]
M000 = "governance/mandates/M-000.yaml"
POLICY = REPO / "governance/merge_policy/protected_paths.yaml"
TODAY = date(2026, 12, 8)


def _m000_text() -> str:
    return (REPO / M000).read_text(encoding="utf-8").replace("\r\n", "\n")


def _m000() -> md.Mandate:
    mandate, errors = md.parse_mandate(_m000_text(), "M-000")
    assert mandate is not None, errors
    return mandate


def _sample(pattern: str) -> str:
    """A concrete repo path matched by a tier entry (prefix or glob)."""
    path = pattern.replace("**/", "a/").replace("*", "x").replace("?", "x")
    return path + "x.py" if path.endswith("/") else path


def _tier(name: str) -> list[str]:
    return list(yaml.safe_load(POLICY.read_text(encoding="utf-8"))[name])


def test_m000_parses_and_permits_the_full_cycle() -> None:
    mandate = _m000()
    assert mandate.operations == md.OPERATIONS
    assert all(md.SHA40_RE.match(version) for _, version in mandate.requirements)


@pytest.mark.parametrize("tier", ["protected_paths", "never_agent_mergeable", "mandate_mergeable"])
def test_m000_never_reaches_an_elevated_or_protected_path(tier: str) -> None:
    mandate = _m000()
    inside = [p for p in _tier(tier) if md.path_in_mandate(mandate, _sample(p))]
    assert not inside, f"M-000 reaches {tier}: {inside}"


def test_m000_allowed_paths_are_agent_mergeable_product_tiers() -> None:
    mergeable = _tier("agent_mergeable")
    assert set(_m000().allowed_paths) <= set(mergeable)


def test_m000_never_reaches_another_mandates_requirement_documents() -> None:
    mandate = _m000()
    # The mandates in force when M-000 was written; a later mandate states its own exclusions.
    for path in (REPO / f"governance/mandates/{m}.yaml" for m in ("M-001", "M-002", "M-003")):
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        reached = [r["path"] for r in doc["requirements"] if md.path_in_mandate(mandate, r["path"])]
        assert not reached, f"M-000 reaches requirement documents of {path.stem}: {reached}"


@pytest.mark.parametrize(
    "path",
    [
        "docs/project/maintainers/plans/AGENT_RUNTIME_ROADMAP.md",
        "docs/project/overview/ROADMAP.md",
        "docs/project/maintainers/qualification/ENTERPRISE_CAMPAIGN_ROADMAP.md",
        "docs/project/technical/devos/README.md",
        "tests/unit/governance/test_x.py",
        "tests/conftest.py",
        "scripts/qualification/x.py",
        "agent-env/rules/intergrax-core.md",
        "pyproject.toml",
        "governance/mandates/M-004.yaml",
    ],
)
def test_m000_excludes_roadmaps_governance_and_dependencies(path: str) -> None:
    assert not md.path_in_mandate(_m000(), path)


def _trusted(files: dict[str, str]) -> md.TrustedRef:
    return md.TrustedRef("BASE", lambda _rev, path: files.get(path), lambda _a, _d: True)


def _chat_ticket(*write_set: str) -> str:
    items = "\n".join(f"- `{p}`" for p in write_set)
    return (
        "# T-IGX-999-A | chat task\n\n"
        f"Mandate: {M000}\n"
        "Implementer session: local_11111111-1111-4111-8111-111111111111\n\n"
        "## Scope\n\nOperator request (English rendering): fix the defect described in the session.\n\n"
        f"## Write set\n\n{items}\n\n## Lifecycle state\n\nquality_gate\n\n## Review\n"
    )


def _base() -> dict[str, str]:
    return {M000: _m000_text(), "AGENTS.md": "# stub\n", "agent-env/rules/intergrax-core.md": "# core\n"}


@pytest.mark.parametrize(
    "write_set",
    [
        ("intergrax/runtime/x.py", "tests/unit/runtime/test_x.py"),  # feature
        ("applications/sample/app.py",),  # defect fix outside any roadmap
        ("agents/a/x.py", "agents/a/y.py", "docs/project/capabilities/x.md"),  # refactor + docs
    ],
)
def test_chat_task_ticket_under_m000_is_authorized_for_guarded_merge(write_set: tuple[str, ...]) -> None:
    ticket = _chat_ticket(*write_set, "governance/tickets/T-IGX-999-A.md")
    mandate, errors = md.check_trusted(_trusted(_base()), ticket, TODAY, "guarded_merge")
    assert mandate is not None and mandate.id == "M-000", errors


@pytest.mark.parametrize(
    "path",
    ["tests/unit/governance/test_x.py", "docs/project/overview/ROADMAP.md", "scripts/hooks/igx_stop_guard.py"],
)
def test_out_of_scope_chat_task_is_refused(path: str) -> None:
    mandate, errors = md.check_trusted(_trusted(_base()), _chat_ticket(path), TODAY, "guarded_merge")
    assert mandate is None and any("outside mandate M-000" in e for e in errors)


def test_m000_counts_only_at_the_trusted_ref() -> None:
    base = _base()
    del base[M000]
    mandate, errors = md.check_trusted(_trusted(base), _chat_ticket("intergrax/x.py"), TODAY, "guarded_merge")
    assert mandate is None and any("not on the trusted ref" in e for e in errors)

"""NT-RW-GATES-PROMO-DENY: only a matching Operator record on origin development authorizes.

Each test drives the gate against a real throw-away git remote and clone.
"""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]

REPO_ROOT = Path(__file__).resolve().parents[3]
GATE_SCRIPT = REPO_ROOT / "scripts" / "gates" / "check_mvp_promotion_gates.py"
RECORD = "governance/promotions/P-1.md"
DIGEST = "sha256:" + "a" * 64


def _gate() -> ModuleType:
    spec = importlib.util.spec_from_file_location("rw_gates_mvp_gate", GATE_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


GATE = _gate()
SUBJECT = GATE.PromotionSubject("agent:research", "1.0.0", DIGEST, "staging", "production")


def _record(approved: str = "Operator @ 2026-12-07", extra_subject_line: str = "") -> str:
    lines = "".join(f"{key}: {value}\n" for key, value in SUBJECT.record_fields().items())
    return f"# P-1\n\n## Promotion subject\n\n{lines}{extra_subject_line}\n## Approved\n\nApproved: {approved}\n"


def _git(cwd: Path, *args: str) -> None:
    identity = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false")
    subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True)


def _write(root: Path, text: str, relative: str = RECORD) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _commit(root: Path, text: str, relative: str = RECORD) -> None:
    _write(root, text, relative)
    _git(root, "add", "--all")
    _git(root, "commit", "--quiet", "--no-verify", "-m", "record")


@pytest.fixture
def remote(tmp_path: Path) -> Path:
    path = tmp_path / "remote"
    path.mkdir()
    _git(path, "init", "--quiet", "--initial-branch=development")
    _commit(path, "seed\n", "README.md")
    return path


def _clone(remote: Path) -> Path:
    path = remote.parent / "clone"
    _git(remote.parent, "clone", "--quiet", str(remote), str(path))
    return path


def _check(clone: Path, subject=SUBJECT, record: str | None = RECORD) -> tuple[bool, str]:
    return GATE.promotion_authorization(subject, record, clone)


def test_matching_operator_record_on_origin_development_authorizes(remote: Path) -> None:
    _commit(remote, _record())
    ok, detail = _check(_clone(remote))
    assert ok is True, detail


def test_record_merged_after_the_clone_is_fetched(remote: Path) -> None:
    clone = _clone(remote)
    _commit(remote, _record())
    assert _check(clone)[0] is True


@pytest.mark.parametrize(
    ("change", "field"),
    [
        ({"agent_id": "agent:other"}, "Agent"),
        ({"agent_version": "1.0.1"}, "Version"),
        ({"revision_digest": "sha256:" + "b" * 64}, "Revision digest"),
        ({"source_stage": "dev", "target_stage": "staging"}, "Source stage"),
    ],
)
def test_another_subject_is_refused(remote: Path, change: dict[str, str], field: str) -> None:
    _commit(remote, _record())
    ok, detail = _check(_clone(remote), replace(SUBJECT, **change))
    assert ok is False
    assert detail.endswith(f"promotion subject: {field}")


def test_record_for_another_target_stage_is_refused(remote: Path) -> None:
    _commit(remote, _record().replace("Target stage: production", "Target stage: staging"))
    ok, detail = _check(_clone(remote))
    assert ok is False
    assert detail.endswith("Target stage")


@pytest.mark.parametrize(
    "change",
    [
        {"source_stage": "dev", "target_stage": "production"},
        {"target_stage": "moon"},
        {"revision_digest": "latest"},
        {"agent_id": ""},
    ],
)
def test_invalid_subject_is_refused(remote: Path, change: dict[str, str]) -> None:
    _commit(remote, _record())
    assert _check(_clone(remote), replace(SUBJECT, **change))[0] is False


def test_working_tree_record_is_refused(remote: Path) -> None:
    clone = _clone(remote)
    _write(clone, _record())
    ok, detail = _check(clone)
    assert ok is False
    assert "not readable from origin" in detail


def test_record_on_the_pr_branch_is_refused_even_when_pushed(remote: Path) -> None:
    clone = _clone(remote)
    _git(clone, "switch", "--quiet", "-c", "feature")
    _commit(clone, _record())
    _git(clone, "push", "--quiet", "origin", "feature")
    assert _check(clone)[0] is False


def test_locally_forged_origin_development_ref_is_refused(remote: Path) -> None:
    clone = _clone(remote)
    _commit(clone, _record())
    _git(clone, "update-ref", "refs/remotes/origin/development", "HEAD")
    assert _check(clone)[0] is False


def test_record_revoked_on_development_is_refused_despite_a_stale_clone(remote: Path) -> None:
    _commit(remote, _record())
    clone = _clone(remote)
    _git(remote, "rm", "--quiet", RECORD)
    _git(remote, "commit", "--quiet", "--no-verify", "-m", "revoke")
    assert _check(clone)[0] is False


def test_unreachable_origin_is_refused(remote: Path) -> None:
    _commit(remote, _record())
    clone = _clone(remote)
    _git(clone, "remote", "set-url", "origin", str(remote.parent / "gone"))
    assert _check(clone)[0] is False


@pytest.mark.parametrize(
    "approved",
    ["pending", "agent:research @ 2026-12-07", "operator-delegate @ 2026-12-07", "Operator"],
)
def test_self_or_non_operator_approval_is_refused(remote: Path, approved: str) -> None:
    _commit(remote, _record(approved))
    ok, detail = _check(_clone(remote))
    assert ok is False
    assert "Approved: Operator @ <ISO date>" in detail


LINE = "Approved: Operator @ 2026-12-07"


def _record_with_tail(tail: str) -> str:
    return _record()[: _record().index("## Approved")] + tail


@pytest.mark.parametrize(
    "tail",
    [
        f"## Approved\n\n(pending)\n\n## Notes\n\n{LINE}\n",
        f"## Notes\n\n{LINE}\n",
        f"{LINE}\n",
        f"## Approved\n\n(pending)\n\n# Appendix\n\n{LINE}\n",
        f"## Approved\n\n### Example\n\n{LINE}\n",
        f"## Approved\n\n```\n{LINE}\n```\n",
        f"## Approved\n\n~~~text\n{LINE}\n~~~\n",
        f"## Approved\n\n    {LINE}\n",
        f"## Approved\n\n> {LINE}\n",
        f"## Approved\n\n> Example of an approval:\n{LINE}\n",
        f"## Approved\n\n<!--\n{LINE}\n-->\n",
        f"## Approved\n\nNot approved yet; the line will read:\n{LINE}\n",
        f"> ## Approved\n>\n> {LINE}\n",
        "## Approved\n\nApproved: Operator @ pending\n",
        f"## Approved\n\n{LINE} (not yet effective)\n",
    ],
)
def test_approval_that_is_not_the_operator_approval_line_is_refused(remote: Path, tail: str) -> None:
    _commit(remote, _record_with_tail(tail))
    assert _check(_clone(remote))[0] is False


@pytest.mark.parametrize(("opening", "closing"), [("```\n", "```\n"), ("<!--\n", "-->\n"), ("<pre>\n", "</pre>\n")])
def test_record_quoted_as_an_example_is_refused(remote: Path, opening: str, closing: str) -> None:
    _commit(remote, f"# Example\n\n{opening}{_record()}{closing}")
    assert _check(_clone(remote))[0] is False


def test_timestamped_approval_followed_by_another_section_authorizes(remote: Path) -> None:
    _commit(remote, _record("Operator @ 2026-12-07T16:30:00+01:00") + "\n## Notes\n\nok\n")
    ok, detail = _check(_clone(remote))
    assert ok is True, detail


def test_ambiguous_subject_is_refused(remote: Path) -> None:
    _commit(remote, _record(extra_subject_line="Agent: agent:other\n"))
    assert _check(_clone(remote))[0] is False


@pytest.mark.parametrize(
    "path",
    [None, "governance/tickets/T-IGX-999-A.md", "governance/promotions/../tickets/T-IGX-999-A.md"],
)
def test_unrelated_ticket_or_foreign_path_is_refused(remote: Path, path: str | None) -> None:
    _commit(remote, _record(), "governance/tickets/T-IGX-999-A.md")
    assert _check(_clone(remote), record=path)[0] is False


def test_missing_subject_is_refused(remote: Path) -> None:
    _commit(remote, _record())
    assert _check(_clone(remote), subject=None)[0] is False


@pytest.mark.parametrize(("version", "code"), [("1.0.0", 0), ("2.0.0", 1)])
def test_cli_require_authorization_fails_closed(
    remote: Path, monkeypatch: pytest.MonkeyPatch, version: str, code: int
) -> None:
    _commit(remote, _record())
    clone = _clone(remote)
    real = GATE.promotion_authorization
    monkeypatch.setattr(GATE, "promotion_authorization", lambda subject, record, _root: real(subject, record, clone))
    argv = ["gate", "--require-authorization", "--authorization-record", RECORD]
    argv += ["--agent-id", "agent:research", "--agent-version", version, "--revision-digest", DIGEST]
    argv += ["--source-stage", "staging", "--target-stage", "production"]
    monkeypatch.setattr(sys, "argv", argv)
    assert GATE.main() == code

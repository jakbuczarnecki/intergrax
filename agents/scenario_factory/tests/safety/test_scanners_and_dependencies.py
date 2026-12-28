# © Artur Czarnecki. All rights reserved.

"""SFS-W2-05 [SFX-P9-03]: seeded findings, dependency allowlist and pip-audit."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

from agents.scenario_factory.safety import (
    SCAFFOLD_ALLOWLIST,
    DependencyAllowance,
    SubprocessToolRunner,
    ToolOutput,
    VulnerabilityAllowance,
)
from agents.scenario_factory.safety.dependencies import dependency_findings
from agents.scenario_factory.safety.sast import ruff_findings, semgrep_findings
from agents.scenario_factory.safety.snapshot import TreeSnapshot

from .support import DOMAIN_MODULE, FakeScanners, reference_files, snapshot

_FIXTURES = Path(__file__).parent / "fixtures"
_SEEDED = (_FIXTURES / "seeded_sast.py.txt").read_bytes()
_VULNERABLE = (_FIXTURES / "seeded_vulnerable_distribution.fixture").read_text(encoding="utf-8").strip()
_REASON = "seeded distribution of the dependency gate tests"


def _seeded_tree(tmp_path: Path) -> TreeSnapshot:
    return snapshot(tmp_path, reference_files() | {"agents/matcher/seeded.py": _SEEDED})


def test_ruff_detects_seeded_findings_despite_noqa(tmp_path: Path) -> None:
    files = reference_files() | {"agents/matcher/seeded.py": _SEEDED.replace(b"shell=True)", b"shell=True)  # noqa")}
    findings, _ = ruff_findings(snapshot(tmp_path, files), SubprocessToolRunner(), SCAFFOLD_ALLOWLIST.sast)
    assert {"S602", "S307", "S324", "S301"} <= {finding.code.rsplit(".", 1)[-1] for finding in findings}


def test_the_test_assert_allowance_does_not_cover_product_code(tmp_path: Path) -> None:
    files = reference_files()
    files[DOMAIN_MODULE] += b"\nassert DOMAIN_STEP_ID\n"
    findings, _ = ruff_findings(snapshot(tmp_path, files), SubprocessToolRunner(), SCAFFOLD_ALLOWLIST.sast)
    assert [(finding.code, finding.path) for finding in findings] == [("sfx.safety.sast.ruff.S101", DOMAIN_MODULE)]


@pytest.mark.skipif(shutil.which("semgrep") is None, reason="semgrep is not installed; the gate rejects without it")
def test_real_semgrep_detects_seeded_findings(tmp_path: Path) -> None:
    findings, _ = semgrep_findings(_seeded_tree(tmp_path), SubprocessToolRunner(), ())
    assert {"sfx-subprocess-shell", "sfx-dynamic-code", "sfx-unsafe-deserialization", "sfx-weak-hash"} <= {
        finding.code.rsplit(".", 1)[-1] for finding in findings
    }


def test_semgrep_findings_are_reported(tmp_path: Path) -> None:
    tree = snapshot(tmp_path, {"agents/matcher/seeded.py": _SEEDED})
    path = str(tree.root / "agents/matcher/seeded.py")
    result = {"check_id": "tmp.sfx-dynamic-code", "path": path, "start": {"line": 8}, "extra": {"message": "eval"}}
    report = {"results": [result], "errors": [], "paths": {"scanned": [path]}}
    findings, _ = semgrep_findings(tree, FakeScanners(semgrep=ToolOutput(1, json.dumps(report))), ())
    assert [finding.code for finding in findings] == ["sfx.safety.sast.semgrep.sfx-dynamic-code"]


@pytest.mark.parametrize(
    ("path", "content", "expected"),
    [
        ("applications/a/requirements.txt", "left-pad==1.0.0\n", "not_allowlisted"),
        ("applications/a/requirements.txt", "fastapi>=0\n", "unpinned_or_indirect"),
        ("applications/a/requirements.txt", "--index-url https://example.invalid\n", "unpinned_or_indirect"),
        ("applications/a/requirements.txt", "fastapi==0.0.1\n", "version"),
        ("applications/a/pyproject.toml", '[project]\ndependencies = ["Intergrax-ai"]\n', "source"),
        ("applications/a/pyproject.toml", '[tool.uv.sources]\nfastapi = { git = "x" }\n', "source"),
        ("applications/a/pyproject.toml", '[build-system]\nrequires = ["evil"]\n', "build_system"),
        ("applications/a/pyproject.toml", "[project\n", "unreadable_manifest"),
        ("applications/a/package.json", "{}", "unsupported_ecosystem"),
        ("applications/a/uv.lock", "", "unsupported_manifest"),
        ("applications/a/b.py", "import yaml\n", "import_not_allowlisted"),
        ("applications/a/b.py", "import testing_support\n", "import_not_allowlisted"),
    ],
)
def test_dependency_outside_the_allowlist_is_rejected(tmp_path: Path, path: str, content: str, expected: str) -> None:
    tree = snapshot(tmp_path, reference_files() | {path: content.encode()})
    findings, _ = dependency_findings(tree, FakeScanners(), SCAFFOLD_ALLOWLIST)
    assert expected in {finding.code.rsplit(".", 1)[-1] for finding in findings}


def test_seeded_vulnerability_is_detected_and_only_an_exact_allowance_covers_it(tmp_path: Path) -> None:
    name, version = _VULNERABLE.split("==")
    seeded = DependencyAllowance(distribution=name, version=version, import_names=(name,), reason=_REASON)
    allowlist = SCAFFOLD_ALLOWLIST.model_copy(update={"dependencies": (*SCAFFOLD_ALLOWLIST.dependencies, seeded)})
    tree = snapshot(tmp_path, {"agents/matcher/requirements.txt": _VULNERABLE.encode()})
    row = {"name": name, "version": version, "vulns": [{"id": "PYSEC-2019-217"}]}
    scanners = FakeScanners(pip_audit=ToolOutput(1, json.dumps({"dependencies": [row], "fixes": []})))
    findings, _ = dependency_findings(tree, scanners, allowlist)
    assert [finding.code for finding in findings] == ["sfx.safety.dependency.vulnerable"]
    allowance = VulnerabilityAllowance(
        vulnerability_id="PYSEC-2019-217", distribution=name, version=version, reason=_REASON
    )
    findings, notes = dependency_findings(
        tree, scanners, allowlist.model_copy(update={"vulnerabilities": (allowance,)})
    )
    assert findings == []
    assert any("PYSEC-2019-217" in note for note in notes)


@pytest.mark.network
@pytest.mark.skipif(shutil.which("pip-audit") is None, reason="pip-audit is not installed; the gate rejects without it")
def test_real_pip_audit_detects_the_seeded_distribution(tmp_path: Path) -> None:
    name, version = _VULNERABLE.split("==")
    seeded = DependencyAllowance(distribution=name, version=version, import_names=(name,), reason=_REASON)
    allowlist = SCAFFOLD_ALLOWLIST.model_copy(update={"dependencies": (seeded,)})
    tree = snapshot(tmp_path, {"agents/matcher/requirements.txt": _VULNERABLE.encode()})
    findings, _ = dependency_findings(tree, SubprocessToolRunner(), allowlist)
    assert any(finding.code.endswith(".vulnerable") for finding in findings)


def test_a_stderr_message_in_another_code_page_does_not_disturb_the_report(tmp_path: Path) -> None:
    script = "import sys; sys.stderr.buffer.write(b'Odmowa dost\\xeapu'); sys.stderr.flush(); print('{}')"
    output = SubprocessToolRunner().run([sys.executable, "-c", script], cwd=tmp_path, timeout=60)
    assert output == ToolOutput(returncode=0, stdout="{}\n")


def test_a_scanner_subprocess_gets_no_credential_of_the_host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("SFX_HOST_CREDENTIAL", "not-for-the-scanner")
    script = "import os; print(sorted(k for k in os.environ if k.startswith('SFX_')), 'PATH' in os.environ)"

    output = SubprocessToolRunner().run([sys.executable, "-c", script], cwd=tmp_path, timeout=60)

    assert output.stdout.strip() == "[] True"

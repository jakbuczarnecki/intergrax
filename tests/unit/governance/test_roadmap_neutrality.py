# © Artur Czarnecki. All rights reserved.
"""Roadmap Neutrality Gate: structural detection, roadmap independence of the EE and File Exchange."""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from scripts.governance import check_file_exchange as cfx  # noqa: E402
from scripts.governance import file_exchange_accept as acc  # noqa: E402
from scripts.governance import file_exchange_contract as fxc  # noqa: E402
from scripts.governance import roadmap_neutrality as gate  # noqa: E402

SKILL_OK = "---\nname: x\n---\nGeneric procedure: read the task, its mandate requirements and cited sources.\n"


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _ee_repo(root: Path) -> Path:
    _write(
        root,
        "AGENTS.md",
        "# Agents\nRead the assigned task. Ticket T-IGX-012-A is the trailer; (T-IGX-177-A) provenance.\n",
    )
    _write(root, "agent-env/rules/core.md", "# Rule\nUse the paths the task names.\n")
    _write(root, "agent-env/skills/s/SKILL.md", SKILL_OK)
    _write(root, "coordination/README.md", "# Coordination\nPaths use coordination/<domain>/NNNN-slug/SPEC.md.\n")
    return root


def _ee_hashes(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in gate.surfaces(root)}


def _detectors(root: Path) -> set[str]:
    return {f.detector for f in gate.scan(root)}


def test_real_repo_is_neutral() -> None:
    assert [f.render() for f in gate.scan(ROOT)] == []


def test_gate_module_and_its_test_are_excluded_by_path() -> None:
    scanned = {p.relative_to(ROOT).as_posix() for p in gate.surfaces(ROOT)}
    assert "scripts/governance/roadmap_neutrality.py" not in scanned
    assert "tests/unit/governance/test_roadmap_neutrality.py" not in scanned


def test_unknown_new_roadmap_needs_no_ee_change(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    before = _ee_hashes(root)
    slug = "zq-new-program"
    _write(root, f"coordination/{slug}/0001-first/SPEC.md", "# SPEC\n")
    _write(root, "governance/mandates/M-900.md", "requirements:\n  - docs/product/zq/REQ.md@v1\n")
    _write(root, "docs/project/maintainers/plans/ZQ_NEW.md", "# plan\n")
    assert gate.scan(root) == []
    assert fxc.domains(root) == (slug,)
    path = f"coordination/{slug}/0001-first/SPEC.md"
    assert fxc.SPEC_PATH.fullmatch(path)
    assert cfx.spec_task_id(path) == "ZNP-0001"
    assert _ee_hashes(root) == before


def test_renamed_and_moved_roadmap_keeps_ee_green(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/old-slug/0002-t/SPEC.md", "# SPEC\n")
    _write(root, "docs/product/old/DOC.md", "doc\n")
    before = _ee_hashes(root)
    (root / "coordination/old-slug").rename(root / "coordination/new-slug")
    (root / "docs/product/old").rename(root / "docs/product/moved")
    assert gate.scan(root) == []
    assert fxc.domains(root) == ("new-slug",)
    assert fxc.SPEC_PATH.fullmatch("coordination/new-slug/0002-t/SPEC.md")
    assert _ee_hashes(root) == before


def test_task_without_roadmap_passes(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "governance/tickets/T-IGX-900-A.md", "Ref: governance/tickets/T-IGX-900-A.md\n")
    assert gate.scan(root) == []
    assert fxc.domains(root) == ()


@pytest.mark.parametrize(
    ("rel", "text", "detector"),
    [
        ("agent-env/rules/r.md", "See docs/project/maintainers/qualification/X_REPORT.md\n", "path"),
        ("agent-env/rules/r.md", "Read coordination/some-domain/0001-a/SPEC.md\n", "path"),
        ("agent-env/skills/s/SKILL.md", "Decision OD-FOO-01 applies.\n", "decision"),
        (".cursor/rules/a.mdc", "Wave EC-V3-W01 only.\n", "wave-id"),
        (".claude/agents/a.md", "Requirement ABC-DEF-06 holds.\n", "requirement-id"),
        ("AGENTS.md", "Program FOO-BAR-X is active.\n", "program-code"),
        ("AGENTS.md", "Read ZED_ROADMAP.md first.\n", "artifact"),
        ("docs/project/technical/devos/D.md", "| Domain | Source |\n|---|---|\n| a | b |\n", "domain-table"),
        ("agent-env/rules/r.md", "Rule for T-IGX-099-A only.\n", "task-scoped"),
        ("agent-env/rules/r.md", "Use T-IGX-100-A D0-3 here.\n", "task-scoped"),
        ("scripts/hooks/h.py", 'MAP = {"alpha-dom": 1, "beta-dom": 2}\n', "domain-literal"),
        ("agent-env/skills/t/SKILL.md", "---\ntoolkit: tk\n---\nbody\n", "toolkit-explicit-only"),
    ],
)
def test_each_detector_fires(tmp_path: Path, rel: str, text: str, detector: str) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/alpha-dom/0001-a/SPEC.md", "x\n")
    _write(root, "coordination/beta-dom/0001-a/SPEC.md", "x\n")
    _write(root, rel, text)
    assert detector in _detectors(root)


def test_toolkit_explicit_only_waives_paths_only(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    ok = "---\ntoolkit: tk\ndisable-model-invocation: true\n---\nUses docs/product/schemas/a.json\n"
    _write(root, "agent-env/skills/t/SKILL.md", ok)
    assert gate.scan(root) == []
    _write(root, "agent-env/skills/t/SKILL.md", ok + "Wave AF-W4 here.\n")
    assert _detectors(root) == {"wave-id"}
    _write(root, "agent-env/rules/t.md", "---\ntoolkit: tk\nloading: explicit\n---\nx\n")
    _write(root, "agent-env/agents/igx-t.md", "---\ntoolkit: tk\n---\nx\n")
    assert "toolkit-explicit-only" in _detectors(root)


def test_placeholders_and_wildcards_allowed(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    text = (
        "docs/product/<slug>/x.md, coordination/<domain>/NNNN/SPEC.md, OD-* wildcard, governance/tickets/plans/<n>.md\n"
    )
    _write(root, "agent-env/rules/p.md", text)
    assert gate.scan(root) == []


def test_sync_check_reports_neutrality_finding(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location("sync_agent_env_nt", ROOT / "scripts/governance/sync_agent_env.py")
    assert spec and spec.loader
    sync = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sync)
    finding = gate.Finding("agent-env/rules/r.md", 3, "path", "docs/product/x.md")
    monkeypatch.setattr(gate, "scan_all", lambda _root: ([finding], []))
    assert sync.neutrality_problems() == ["roadmap-neutrality: agent-env/rules/r.md:3 path: docs/product/x.md"]


def test_domain_prefix_is_deterministic_and_generic() -> None:
    assert cfx.domain_prefix("alpha-beta-gamma") == "ABG"
    assert cfx.domain_prefix("solo") == "SS"


def test_protocol_heading_waiver_is_exact_and_coordination_only(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    heading = "## 4. ROADMAP PROGRESS & Remaining Work\n"
    _write(root, "coordination/REPORT_TEMPLATE.md", heading)
    assert gate.scan(root) == []
    _write(root, "coordination/REPORT_TEMPLATE.md", "Read ROADMAP PROGRESS first.\n")
    assert "artifact" in _detectors(root)
    _write(root, "coordination/REPORT_TEMPLATE.md", "x\n")
    _write(root, "agent-env/rules/r.md", heading)
    assert "artifact" in _detectors(root)


@pytest.mark.parametrize(
    ("rel", "text", "detector"),
    [
        ("agent-env/rules/r.md", "Prose names the alpha-dom domain here.\n", "domain-literal"),
        ("agent-env/rules/r.md", "Prose names `alpha-dom` here.\n", "domain-literal"),
        ("agent-env/rules/r.md", "Prose names `solo` here.\n", "domain-literal"),
        ("agent-env/rules/r.md", "Prose names solo/ here.\n", "domain-literal"),
        ("governance/agent-control-plane/x.yaml", "jobs: [alpha-dom-verifier]\n", "domain-literal"),
        (".cursor/rules/a.mdc", "Read docs/project/maintainers/qualification/ first.\n", "path"),
        ("agent-env/rules/r.md", "See ../../maintainers/qualification/X.md\n", "path"),
        ("agent-env/rules/r.md", "See ../maintainers/plans/X.md\n", "path"),
        ("agent-env/rules/r.md", "Open governance/tickets/plans/\n", "path"),
        ("AGENTS.md", "Read ZED-MASTER-PLAN.md first.\n", "artifact"),
        ("AGENTS.md", "Read the CLOSURE-MATRIX now.\n", "artifact"),
        ("AGENTS.md", "Read REQUIREMENT-TRACE here.\n", "artifact"),
        ("AGENTS.md", "Read COMPLETION-PLAN here.\n", "artifact"),
        ("governance/agent-control-plane/x.yaml", "note: OD-FOO A\n", "decision"),
        ("scripts/ci/x.py", "PATH = 'docs/project/maintainers/plans/x.md'\n", "path"),
    ],
)
def test_domain_literals_relative_paths_and_hyphen_artifacts_fire(
    tmp_path: Path, rel: str, text: str, detector: str
) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/alpha-dom/0001-a/SPEC.md", "x\n")
    _write(root, "coordination/solo/0001-a/SPEC.md", "x\n")
    _write(root, rel, text)
    assert detector in _detectors(root)


def test_one_word_slug_as_english_word_is_not_a_finding(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/solo/0001-a/SPEC.md", "x\n")
    _write(root, "agent-env/rules/r.md", "A solo implementer works alone; solo work is allowed.\n")
    _write(root, "AGENTS.md", "Read the task. The solo-minded reader stays inside the task.\n")
    assert gate.scan(root) == []


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _pin(root: Path, rel: str, digest: str) -> None:
    _write(root, "governance/TRUSTED_POLICY_PIN.yaml", f"pins:\n  {rel}: {digest}\n")


def test_pinned_file_with_matching_hash_yields_notice_only(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    rel = "governance/agent-control-plane/p.yaml"
    path = _write(root, rel, "# OD-FOO A\n")
    assert "decision" in _detectors(root)
    _pin(root, rel, _digest(path))
    failing, owned = gate.scan_all(root)
    assert failing == [] and gate.scan(root) == []
    assert [f.detector for f in owned] == ["decision"] and owned[0].operator_owned
    assert "[operator-owned]" in owned[0].render()


def test_pinned_file_with_mismatching_hash_fails(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    rel = "governance/agent-control-plane/p.yaml"
    path = _write(root, rel, "# OD-FOO A\n")
    _pin(root, rel, _digest(path))
    _write(root, rel, "# OD-FOO A\n# edited\n")
    failing, owned = gate.scan_all(root)
    assert [f.detector for f in failing] == ["decision"] and owned == []


def test_fake_pin_entry_does_not_silence_a_file(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "governance/agent-control-plane/p.yaml", "# OD-FOO A\n")
    _pin(root, "governance/agent-control-plane/p.yaml", "a" * 64)
    assert "decision" in _detectors(root)
    assert gate.notices(root) == []


def test_cli_prints_notices_and_exits_zero(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = _ee_repo(tmp_path)
    rel = "governance/agent-control-plane/p.yaml"
    path = _write(root, rel, "# OD-FOO A\n")
    _pin(root, rel, _digest(path))
    assert gate.main(["--root", str(root)]) == 0
    out = capsys.readouterr().out
    assert "[operator-owned]" in out and "0 finding(s), 1 operator-owned" in out


def test_toolkit_waiver_only_in_toolkit_trees(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    body = "Uses docs/product/schemas/a.json\n"
    _write(root, "coordination/NOTE.md", "---\ntoolkit: tk\n---\n" + body)
    assert "path" in _detectors(root)
    _write(root, "coordination/NOTE.md", "x\n")
    _write(root, "docs/project/technical/devos/T.md", "---\ntoolkit: tk\n---\n" + body)
    assert "path" in _detectors(root)
    _write(root, "docs/project/technical/devos/T.md", "x\n")
    _write(root, ".claude/skills/t/SKILL.md", "---\ntoolkit: tk\ndisable-model-invocation: true\n---\n" + body)
    assert "path" not in _detectors(root)


@pytest.mark.parametrize(
    "text", ["Read ARCH_FREEZE here.", "Read Arch Freeze here.", "Read ARCH-FREEZE here.", "an arch freeze note"]
)
def test_multiword_slug_matches_case_and_separator_variants(tmp_path: Path, text: str) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/arch-freeze/0001-a/SPEC.md", "x\n")
    _write(root, "agent-env/rules/r.md", text + "\n")
    assert "domain-literal" in _detectors(root)
    _write(root, "agent-env/rules/r.md", "Architecture frozen; archfreeze is not a domain.\n")
    assert gate.scan(root) == []
    _write(root, "scripts/hooks/h.py", 'X = "ARCH_FREEZE"\n')
    assert "domain-literal" in _detectors(root)


def test_one_word_slug_does_not_get_loose_variants(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "coordination/solo/0001-a/SPEC.md", "x\n")
    _write(root, "agent-env/rules/r.md", "SOLO Solo solo work.\n")
    assert gate.scan(root) == []


def test_domain_prefix_fails_closed_on_invalid_prefix_and_collision(tmp_path: Path) -> None:
    for bad in ("a-b-c-d-e", "1-2", "-"):
        with pytest.raises(ValueError):
            cfx.domain_prefix(bad)
    for slug in ("alpha-beta", "ab"):
        (tmp_path / "coordination" / slug).mkdir(parents=True)
    assert cfx.validate_domain_prefixes(tmp_path) == {"alpha-beta": "AB", "ab": "AA"}
    (tmp_path / "coordination" / "apple-banana").mkdir()
    with pytest.raises(ValueError, match="same task-ID prefix"):
        cfx.validate_domain_prefixes(tmp_path)


def test_artifact_path_needs_existing_domain(tmp_path: Path) -> None:
    (tmp_path / "coordination" / "known").mkdir(parents=True)
    assert fxc.artifact_path_valid("coordination/known/0001-a/REPORT.md", tmp_path)
    assert not fxc.artifact_path_valid("coordination/ghost/0001-a/REPORT.md", tmp_path)
    with pytest.raises(ValueError, match="Invalid coordination report path"):
        acc.reconcile(tmp_path, "coordination/ghost/0001-a/REPORT.md", None, "development", ())


def test_scanned_surfaces_include_control_plane_and_ci_scripts(tmp_path: Path) -> None:
    root = _ee_repo(tmp_path)
    _write(root, "governance/agent-control-plane/p.yaml", "a: b\n")
    _write(root, "scripts/ci/c.py", "x = 1\n")
    scanned = {p.relative_to(root).as_posix() for p in gate.surfaces(root)}
    assert {"governance/agent-control-plane/p.yaml", "scripts/ci/c.py"} <= scanned

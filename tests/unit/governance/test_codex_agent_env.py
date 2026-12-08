# © Artur Czarnecki. All rights reserved.
"""Codex adapter coverage, authority boundaries, and native lifecycle payloads."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]


def load_guard():
    spec = importlib.util.spec_from_file_location("codex_guard_test", ROOT / ".codex/hooks/igx_codex_guard.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def guard(tmp_path, monkeypatch):
    module = load_guard()
    (tmp_path / ".git").mkdir()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    return module, tmp_path


def event(root, name, session="owner", **kwargs):
    return {"cwd": str(root), "hook_event_name": name, "session_id": session, **kwargs}


def activate(module, root, session="owner"):
    plan = root / "plan with spaces.md"
    plan.write_text("# Plan\n- [ ] first\n- [ ] second\n", encoding="utf-8")
    result = module.handle(
        event(
            root,
            "UserPromptSubmit",
            session,
            prompt='$intergrax-codex:codex-igx-run-plan "plan with spaces.md"',
        )
    )
    assert "activated" in result["hookSpecificOutput"]["additionalContext"]
    return plan


def test_all_canonical_workflows_have_codex_adapter_and_invocation_policy():
    expected = {}
    for source in (ROOT / "agent-env/skills").glob("*/SKILL.md"):
        meta = yaml.safe_load(source.read_text(encoding="utf-8").split("---", 2)[1])
        expected[source.parent.name] = (source, meta.get("disable-model-invocation") is True)
    for source in (ROOT / "agent-env/rules").glob("*.md"):
        meta = yaml.safe_load(source.read_text(encoding="utf-8").split("---", 2)[1])
        if meta["loading"] in ("auto", "explicit"):
            expected[source.stem] = (source, meta["loading"] == "explicit")
    folders = ROOT / ".codex/plugin/skills"
    assert {p.name for p in folders.iterdir()} == {f"codex-{name}" for name in expected}
    for name, (source, explicit) in expected.items():
        adapter = folders / f"codex-{name}"
        text = (adapter / "SKILL.md").read_text(encoding="utf-8")
        meta = yaml.safe_load(text.split("---", 2)[1])
        assert meta["name"] == f"codex-{name}"
        assert source.relative_to(ROOT).as_posix() in text
        policy = yaml.safe_load((adapter / "agents/openai.yaml").read_text(encoding="utf-8"))
        assert policy["policy"]["allow_implicit_invocation"] is not explicit


def test_codex_guidance_contains_root_stub_and_always_rules():
    text = (ROOT / "AGENTS.override.md").read_text(encoding="utf-8")
    assert (ROOT / "AGENTS.md").read_text(encoding="utf-8").strip() in text
    for phrase in ("No AI-tool signature", "One `uv run pytest`", "may_commit", "English only", "No polling"):
        assert phrase in text
    assert (ROOT / ".codex/AGENTS.md").read_text(encoding="utf-8").strip() in text
    assert len(text.encode()) < 32768


def test_native_profiles_preserve_registered_roles_without_foreign_model_or_sandbox():
    roles = yaml.safe_load((ROOT / "governance/agent-control-plane/role_registry.yaml").read_text(encoding="utf-8"))
    profiles = {p.stem: tomllib.loads(p.read_text(encoding="utf-8")) for p in (ROOT / ".codex/agents").glob("*.toml")}
    assert set(profiles) == load_guard().AGENTS
    for name, profile in profiles.items():
        assert profile["name"] == name
        assert roles["subagent_role_map"][name]["maps_to"] in profile["developer_instructions"]
        assert not {"model", "model_reasoning_effort", "sandbox_mode", "approval_policy", "isolation"} & profile.keys()
        assert not any(model in profile["developer_instructions"] for model in ("`opus`", "`sonnet`", "`haiku`"))
    for name in ("igx-researcher", "igx-reviewer"):
        assert profiles[name]["features"]["shell_tool"] is False
    assert "Never edit product" in profiles["ci-investigator"]["developer_instructions"]


def test_project_config_is_portable_and_disables_only_antigravity_collisions():
    config = tomllib.loads((ROOT / ".codex/config.toml").read_text(encoding="utf-8"))
    assert set(config) == {"agents", "features", "plugins", "skills"}
    assert config["agents"]["max_concurrent_threads_per_session"] == 6
    disabled = {entry["name"] for entry in config["skills"]["config"] if not entry["enabled"]}
    assert disabled == {path.parent.name for path in (ROOT / ".agents/skills").glob("*/SKILL.md")}
    catalog = json.loads((ROOT / ".agents/plugins/marketplace.json").read_text(encoding="utf-8"))
    plugin = catalog["plugins"][0]
    assert (ROOT / plugin["source"]["path"] / "plugin.json").is_file()
    assert config["plugins"][f"{plugin['name']}@{catalog['name']}"]["enabled"]


@pytest.mark.parametrize(
    "command",
    [
        "git push origin development",
        "git -C other push --force origin branch",
        "git reset --hard HEAD",
        "git commit --no-verify -m x",
        "$env:INTERGRAX_SKIP_GATE='1'",
        "git switch -c bad",
        "git checkout HEAD~1",
        "gh pr create --title x",
        "Get-Content .env",
        'Get-Content "D:\\other\\.env.production"',
    ],
)
def test_shell_guards_deny_forbidden_actions(guard, command):
    module, root = guard
    response = module.handle(event(root, "PreToolUse", tool_name="Bash", tool_input={"command": command}))
    assert response["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize(
    "command", ["git status --short", "rg -n symbol intergrax/runtime", "uv run pytest tests/unit/governance -q"]
)
def test_shell_allows_scoped_read_and_verification(guard, command):
    module, root = guard
    assert module.handle(event(root, "PreToolUse", tool_name="Bash", tool_input={"command": command})) == {}


@pytest.mark.parametrize("name", ["default", "worker", "general-purpose", "igx-integrator", "security-review"])
def test_generic_cursor_only_and_audit_children_are_denied(guard, name):
    module, root = guard
    response = module.handle(event(root, "PreToolUse", tool_name="spawn_agent", tool_input={"agent_type": name}))
    assert response["hookSpecificOutput"]["permissionDecision"] == "deny"


def _existing_coordination_slug() -> str:
    dirs = sorted(d.name for d in (ROOT / "coordination").iterdir() if d.is_dir() and d.name[:1].isalnum())
    assert dirs, "the repository must have at least one coordination domain"
    return dirs[0]


def test_coordinator_slug_accepts_only_an_existing_coordination_directory():
    module = load_guard()
    slug = _existing_coordination_slug()
    assert module.coordinator_slug(slug) == slug
    assert module.coordinator_slug("  " + slug.upper().replace("-", " ") + " ") == slug


@pytest.mark.parametrize(
    "name",
    [
        "no-such-domain-xyz",
        "",
        "../coordination",
        "..",
        ".",
        "a/b",
        "a\b",
        "x/../..",
        "Intergrax Intelligence",
    ],
)
def test_coordinator_slug_fails_closed_for_missing_domains_traversal_and_former_aliases(name):
    assert load_guard().coordinator_slug(name) is None


def test_coordinator_slug_refuses_separators_even_when_the_directory_exists():
    module = load_guard()
    slug = _existing_coordination_slug()
    for bad in (slug + "/", "/" + slug, slug + "/.."):
        assert module.coordinator_slug(bad) is None


def test_secret_read_and_patch_denials(guard):
    module, root = guard
    for name, args in (
        ("Read", {"file_path": ".env.local"}),
        ("apply_patch", {"command": "*** Begin Patch\n*** Update File: folder/.env\n@@\n+x\n*** End Patch"}),
    ):
        assert (
            module.handle(event(root, "PreToolUse", tool_name=name, tool_input=args))["hookSpecificOutput"][
                "permissionDecision"
            ]
            == "deny"
        )


def test_plan_ownership_progress_completion_and_foreign_state(guard):
    module, root = guard
    foreign = root / ".tmp/session/autonomy/active-plan"
    foreign.parent.mkdir(parents=True)
    foreign.write_text("another harness", encoding="utf-8")
    plan = activate(module, root)
    assert module.handle(event(root, "Stop", "other", last_assistant_message="done")) == {}
    first = module.handle(event(root, "Stop", turn_id="1", last_assistant_message="PLAN COMPLETE"))
    assert first["decision"] == "block"
    assert module.handle(event(root, "Stop", turn_id="1")) == first
    plan.write_text("- [x] first\n- [ ] second\n", encoding="utf-8")
    assert "second" in module.handle(event(root, "Stop", turn_id="2"))["reason"]
    plan.write_text("- [x] first\n- [x] second\n", encoding="utf-8")
    assert module.handle(event(root, "Stop", turn_id="3")) == {}
    assert not module.state_path(root, "owner").exists()
    assert foreign.read_text(encoding="utf-8") == "another harness"


def test_plan_escalation_interrupt_stop_and_stall_cap(guard):
    module, root = guard
    activate(module, root)
    assert module.handle(event(root, "Stop", last_assistant_message="ESCALATION: missing access")) == {}
    assert module.handle(event(root, "Stop", turn_id="1"))["decision"] == "block"
    assert module.handle(event(root, "Stop", turn_id="1", stop_hook_active=True))["decision"] == "block"
    assert "stalled" in module.handle(event(root, "Stop", turn_id="1", stop_hook_active=True))["systemMessage"]
    module.handle(event(root, "Interrupt"))
    assert module.handle(event(root, "Stop", turn_id="4")) == {}
    module.handle(event(root, "UserPromptSubmit", prompt="$codex-igx-run-plan stop"))
    assert not module.state_path(root, "owner").exists()


def test_plan_rejects_outside_worktree_and_kill_switch(guard, monkeypatch):
    module, root = guard
    response = module.handle(event(root, "UserPromptSubmit", prompt="$codex-igx-run-plan ../outside.md"))
    assert "not activated" in response["hookSpecificOutput"]["additionalContext"]
    assert not module.state_path(root, "owner").exists()
    monkeypatch.setenv("IGX_HOOKS", "off")
    assert module.handle(event(root, "PreToolUse", tool_name="Bash", tool_input={"command": "git push"})) == {}


def test_registered_hook_command_runs_from_nested_directory():
    hooks = json.loads((ROOT / ".codex/hooks.json").read_text(encoding="utf-8"))["hooks"]
    commands = {entry["hooks"][0]["command"] for entries in hooks.values() for entry in entries}
    assert len(commands) == 1
    command = next(iter(commands))
    # Run the exact Python program from the registered Windows-safe command.
    program = command.removeprefix('python -c "').removesuffix('"')
    result = subprocess.run(
        [sys.executable, "-c", program],
        cwd=ROOT / "tests/unit/governance",
        input=json.dumps(
            event(ROOT, "PreToolUse", tool_name="Bash", tool_input={"command": "git push origin development"})
        ),
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["hookSpecificOutput"]["permissionDecision"] == "deny"


@pytest.mark.parametrize("install_status", [0, 1])
def test_installer_preserves_user_config_after_success_or_failure(tmp_path, monkeypatch, install_status):
    spec = importlib.util.spec_from_file_location("codex_setup_test", ROOT / ".codex/setup.py")
    setup = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup)
    home = tmp_path / "user"
    home.mkdir()
    config = home / "config.toml"
    original = b'model = "existing-model"\n\n[plugins.existing]\nenabled = false\n'
    config.write_bytes(original)
    monkeypatch.setenv("CODEX_HOME", str(home))
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    monkeypatch.setattr(setup.shutil, "which", lambda _: "codex")
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        if len(calls) == 1:
            return subprocess.CompletedProcess(args, 0)
        config.write_bytes(original + f'\n[plugins."{setup.PLUGIN}"]\nenabled = true\n'.encode())
        return subprocess.CompletedProcess(args, install_status, stdout="{}", stderr="")

    monkeypatch.setattr(setup.subprocess, "run", run)
    assert setup.main() == install_status
    assert config.read_bytes() == original
    assert len(calls) == 2


def test_large_dump_guard_allows_a_bounded_powershell_read():
    module = load_guard()
    command = f'Get-Content "{ROOT / "uv.lock"}"'
    denied = module.handle(event(ROOT, "PreToolUse", tool_name="Bash", tool_input={"command": command}))
    assert denied["hookSpecificOutput"]["permissionDecision"] == "deny"
    assert (
        module.handle(
            event(
                ROOT,
                "PreToolUse",
                tool_name="Bash",
                tool_input={
                    "command": command + " -TotalCount 20",
                },
            )
        )
        == {}
    )


def _codex_v15_spec(baseline: str, tree: str, product: str, ticket: str) -> str:
    fixture = ROOT / "tests/unit/governance/fixtures/file_exchange/spec_v15_valid.md"
    text = fixture.read_text(encoding="utf-8")
    text = text.replace("{BASELINE}", baseline).replace("{TREE}", tree)
    text = text.replace("Publication mode: REPORT_ONLY", "Publication mode: DIRECT_DEVELOPMENT")
    text = text.replace("Product write paths: NONE", f"Product write paths: {product}")
    if "## 1. Identity & References" in text and ticket not in text:
        text = text.replace(
            "## 1. Identity & References",
            "## 1. Identity & References\n"
            f"- Ticket, approved plan digest, decisions and publication authority: {ticket}",
            1,
        )
    text = text.replace(
        "Mandatory gates: ticket-governance:pre; report-publication-governance:post",
        "Mandatory gates: independent-pass:pre; ticket-governance:pre; report-publication-governance:post",
    )
    return text


def _minimal_v15_partial_report(spec_commit: str, candidate: str, tree: str) -> str:
    raw = (ROOT / "tests/unit/governance/fixtures/file_exchange_accept/exec_REPORT.md").read_text(encoding="utf-8")
    gates = (
        '  "gates": {\n'
        '    "independent-pass": {"status": "PENDING"},\n'
        '    "ticket-governance": {"status": "PASS", "evidence": "igx_gov ticket exit 0"},\n'
        '    "report-publication-governance": {"status": "PENDING"}\n'
        "  }"
    )
    raw = raw.replace(
        '  "gates": {\n    "ticket-governance": {"status": "PASS", "evidence": "igx_gov ticket exit 0"},\n'
        '    "file-exchange-ci": {"status": "PENDING"}\n  }',
        gates,
    )
    return (
        raw.replace("{STATUS}", "PARTIAL")
        .replace("{SPEC_COMMIT}", spec_commit)
        .replace("{CAND}", candidate)
        .replace("{TREE}", tree)
    )


def _write_prepub_receipt(root: Path, spec_path: str, spec_commit: str, tip: str) -> None:
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{tip}^{{tree}}"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    witnesses = {
        "R01": {"status": "PASS", "command": "pytest -q", "exit_code": 0, "observed": "passed", "evidence": "log"},
        "R02": {"status": "PASS", "command": "pytest -q", "exit_code": 1, "observed": "passed", "evidence": "log"},
        "CP01": {"status": "PASS", "command": "pytest -q", "exit_code": 0, "observed": "passed", "evidence": "log"},
    }
    payload = {
        "spec_commit": spec_commit,
        "spec_path": spec_path,
        "candidate": tip,
        "tree": tree,
        "executor_session": "codex-executor",
        "verifier": {
            "session_id": "codex-verifier",
            "request_id": "req-1",
            "result": {
                "verdict": "PASS",
                "spec_commit": spec_commit,
                "candidate": tip,
                "tree": tree,
                "witnesses": witnesses,
            },
        },
    }
    dest = root / ".tmp" / "file_exchange" / "prepublication" / f"{spec_commit}.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload), encoding="utf-8")


def _trusted_fixture():
    spec = importlib.util.spec_from_file_location(
        "fx_trusted_fixture", Path(__file__).with_name("fx_trusted_fixture.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run_git(root, *args):
    return subprocess.check_output(["git", *args], cwd=root, text=True).strip()


@pytest.fixture
def exchange_repo(tmp_path, monkeypatch):
    module = load_guard()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    root = tmp_path / "repo"
    root.mkdir()
    _run_git(root, "init", "-q", "-b", "development")
    _run_git(root, "config", "user.name", "Test")
    _run_git(root, "config", "user.email", "test@example.invalid")
    _run_git(root, "config", "core.hooksPath", ".githooks")
    spec = "coordination/intelligence/0002-example/SPEC.md"
    ticket = "governance/tickets/T-IGX-076-A.md"
    product = "intergrax/example.py"
    ticket_path = root / ticket
    ticket_path.parent.mkdir(parents=True, exist_ok=True)
    ticket_path.write_text("Approved: operator\n", encoding="utf-8")
    product_path = root / product
    product_path.parent.mkdir(parents=True, exist_ok=True)
    product_path.write_text("x = 0\n", encoding="utf-8")
    (root / ".gitignore").write_text(".tmp/\n", encoding="utf-8")
    (root / ".githooks").mkdir(parents=True, exist_ok=True)
    (root / ".githooks/pre-push").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    _run_git(root, "add", ".")
    _run_git(root, "commit", "-qm", "bootstrap")
    activation = _run_git(root, "rev-parse", "HEAD")
    # Fixture-bound trusted checker frozen in history; no environment override selects the contract.
    baseline = _trusted_fixture().install_trusted_checker(root, activation)
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{baseline}^{{tree}}"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    spec_text = _codex_v15_spec(baseline, tree, product, ticket)
    spec_target = root / spec
    spec_target.parent.mkdir(parents=True, exist_ok=True)
    spec_target.write_text(spec_text, encoding="utf-8")
    _run_git(root, "add", spec)
    _run_git(root, "commit", "-qm", "spec")
    spec_commit = _run_git(root, "rev-parse", "HEAD")
    _run_git(root, "update-ref", "refs/remotes/origin/development", spec_commit)
    from scripts.governance import file_exchange_contract as fxc  # noqa: WPS433

    monkeypatch.setattr(fxc, "CONTRACT_1_5_ACTIVATION", activation)
    helper = module._publication_helper()
    monkeypatch.setattr(helper, "_validate_gates", lambda *_args: None)
    monkeypatch.setattr(module, "_publication_helper", lambda: helper)
    return module, root, spec, ticket, product, spec_commit


def _assign(module, root, prompt, session="owner"):
    return module.handle(event(root, "UserPromptSubmit", session, prompt=prompt))


def _push(module, root, command, session="owner", workdir=None, **extra):
    return module.handle(
        event(
            root,
            "PreToolUse",
            session,
            tool_name="exec_command",
            tool_input={"cmd": command, "workdir": str(workdir or root)},
            **extra,
        )
    )


def _commit_file(root, path, body, message="artifact"):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    _run_git(root, "add", path)
    _run_git(root, "commit", "-qm", message)


def test_codex_executor_role_is_scoped_and_session_owned(exchange_repo):
    module, root, spec, _, _, spec_commit = exchange_repo
    assert "Executor" in _assign(module, root, spec)["hookSpecificOutput"]["additionalContext"]
    assert module.assigned_role(event(root, "PreToolUse"), root)["spec"] == spec
    assert module.assigned_role(event(root, "PreToolUse", "other"), root) == {}
    _run_git(root, "worktree", "add", "-qb", "report/ii-0002", str(root.parent / "report"), spec_commit)
    report_wt = root.parent / "report"
    report = spec.replace("SPEC.md", "REPORT.md")
    cand = _run_git(report_wt, "rev-parse", "HEAD")
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{cand}^{{tree}}"], cwd=report_wt, text=True, encoding="utf-8"
    ).strip()
    _commit_file(report_wt, report, _minimal_v15_partial_report(spec_commit, cand, tree))
    assert _push(module, root, "git push origin HEAD:development", workdir=report_wt) == {}
    assert _push(module, root, "git push origin HEAD:development", "other", report_wt)
    assert _push(module, root, "git push origin HEAD:development", workdir=report_wt, subagent_id="child")
    assert _push(module, root, "git push --force origin HEAD:development", workdir=report_wt)
    _assign(module, root, "Discuss the architecture")
    assert _push(module, root, "git push origin HEAD:development", workdir=report_wt)


def test_codex_product_push_requires_exact_approved_range(exchange_repo):
    module, root, spec, ticket, product, spec_commit = exchange_repo
    _assign(module, root, spec)
    _commit_file(root, product, "x = 1\n", f"product\n\nRef: {ticket}")
    tip = _run_git(root, "rev-parse", "HEAD")
    _write_prepub_receipt(root, spec, spec_commit, tip)
    assert _push(module, root, "git push origin development") == {}
    assert _push(module, root, "git push origin HEAD:development")
    _commit_file(root, "foreign.txt", "foreign\n", f"foreign\n\nRef: {ticket}")
    assert _push(module, root, "git push origin development")


def test_codex_coordinator_can_publish_only_new_assigned_spec(exchange_repo):
    module, root, _, _, _, _ = exchange_repo
    prompt = (
        "Przyjmij rolę Architect / Coordinator\n"
        "coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md\n"
        "Przypisane roadmapy: ENTERPRISE CAMPAIGN"
    )
    assert "Coordinator" in _assign(module, root, prompt)["hookSpecificOutput"]["additionalContext"]
    head = _run_git(root, "rev-parse", "HEAD")
    tree = subprocess.check_output(
        ["git", "rev-parse", f"{head}^{{tree}}"], cwd=root, text=True, encoding="utf-8"
    ).strip()
    next_spec = _codex_v15_spec(head, tree, "NONE", "governance/tickets/T-IGX-076-A.md")
    _commit_file(
        root,
        "coordination/enterprise-campaign/0003-next/SPEC.md",
        next_spec,
    )
    assert _push(module, root, "git push origin HEAD:development") == {}
    assert _push(module, root, "git push origin development")
    _assign(module, root, "coordination/enterprise-campaign/0002-old/REPORT.md")
    assert module.assigned_role(event(root, "PreToolUse"), root)["role"] == "coordinator"
    _assign(module, root, "coordination/intelligence/0002-example/REPORT.md")
    assert _push(module, root, "git push origin HEAD:development")


@pytest.mark.parametrize("label", ["Assigned domains", "Assigned roadmaps", "Przypisane roadmapy", "Przypisane domeny"])
def test_codex_coordinator_accepts_both_assignment_labels(exchange_repo, label):
    module, root, _, _, _, _ = exchange_repo
    prompt = (
        "Take the Architect / Coordinator role\n"
        "coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md\n"
        f"{label}: enterprise-campaign"
    )
    assert "Coordinator" in _assign(module, root, prompt)["hookSpecificOutput"]["additionalContext"]
    assert module.assigned_role(event(root, "PreToolUse"), root)["role"] == "coordinator"


def test_codex_report_only_contract_does_not_grant_product_scope(exchange_repo):
    module, _, _, _, _, _ = exchange_repo
    assert module._product_scope("- Publication mode: REPORT_ONLY\n") == (set(), "")
    assert module._product_scope(
        "- Ticket, approved plan digest, decisions and publication authority: report-only\n"
    ) == (set(), "")
    with pytest.raises(ValueError):
        module._product_scope("- Publication mode: AUTHORIZED_INTEGRATION\n")

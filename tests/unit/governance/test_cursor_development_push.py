from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
MOD = ROOT / "scripts/hooks/cursor_development_push.py"
_GIT_IDENT = ["-c", "user.name=t", "-c", "user.email=t@t"]


def _load():
    spec = importlib.util.spec_from_file_location("cursor_development_push_test", MOD)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *args],
        cwd=repo,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )


def _bootstrap_ff_development(tmp_path: Path) -> tuple[Path, str, str]:
    """Bare remote + repo on development with one extra local commit (fast-forward push)."""
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "development"], cwd=repo, check=True)
    (repo / "scripts/governance/push_fixture_tracked.txt").parent.mkdir(parents=True, exist_ok=True)
    (repo / "scripts/governance/push_fixture_tracked.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", *_GIT_IDENT, "add", "scripts/governance/push_fixture_tracked.txt"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            *_GIT_IDENT,
            "commit",
            "-q",
            "-m",
            "base\n\nRef: governance/tickets/T-IGX-058-D.md",
        ],
        cwd=repo,
        check=True,
    )
    base_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=repo, check=True)
    subprocess.run(["git", "push", "-q", "origin", "development"], cwd=repo, check=True)
    subprocess.run(["git", "fetch", "origin", "development"], cwd=repo, check=True)
    (repo / "scripts/governance/push_fixture_tracked.txt").write_text("ahead\n", encoding="utf-8")
    subprocess.run(["git", *_GIT_IDENT, "add", "scripts/governance/push_fixture_tracked.txt"], cwd=repo, check=True)
    subprocess.run(
        [
            "git",
            *_GIT_IDENT,
            "commit",
            "-q",
            "-m",
            "ahead\n\nRef: governance/tickets/T-IGX-058-D.md",
        ],
        cwd=repo,
        check=True,
    )
    head_sha = _git(repo, "rev-parse", "HEAD").stdout.strip()
    return repo, base_sha, head_sha


def _snapshot_tree(repo: Path) -> dict[str, str | bytes]:
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    tracked = (
        (repo / "scripts/governance/push_fixture_tracked.txt").read_bytes()
        if (repo / "scripts/governance/push_fixture_tracked.txt").is_file()
        else b""
    )
    untracked = (
        (repo / "scripts/governance/push_fixture_untracked.txt").read_bytes()
        if (repo / "scripts/governance/push_fixture_untracked.txt").is_file()
        else b""
    )
    index = _git(repo, "write-tree").stdout.strip()
    return {"head": head, "tracked": tracked, "untracked": untracked, "index_tree": index}


def test_push_refspec_matrix() -> None:
    m = _load()
    assert m.push_target_is_allowed_development("origin development")
    assert not m.push_target_is_allowed_development("origin main")
    assert not m.push_target_is_allowed_development("upstream development")
    assert not m.push_target_is_allowed_development("origin development --force")


@pytest.mark.parametrize(
    "tail",
    [
        "origin development --no-verify",
        "--no-verify origin development",
        "-f origin development",
        "origin development refs/heads/development",
        "origin development --follow-tags",
        "origin development --recurse-submodules=on-demand",
        "Origin development",
        "origin DEVELOPMENT",
    ],
)
def test_rejects_unapproved_options_and_refspecs(tail: str) -> None:
    assert not _load().push_target_is_allowed_development(tail)


def test_preflight_uses_actual_checkout_and_project_uv(monkeypatch, tmp_path):
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    root = tmp_path / "repo"
    subdir = root / "nested"
    subdir.mkdir(parents=True)
    base, head = "a" * 40, "b" * 40
    calls = []

    def git(cwd, *args):
        calls.append((cwd, args))
        outputs = {
            ("rev-parse", "--show-toplevel"): str(root),
            ("symbolic-ref", "HEAD"): "refs/heads/development",
            ("rev-parse", "origin/development"): base,
            ("rev-parse", "HEAD"): head,
            ("merge-base", "--is-ancestor", base, head): "",
        }
        return subprocess.CompletedProcess(args, 0, outputs[args], "")

    gates = []

    def run_gate(cwd, uv, script, *args):
        gates.append((cwd, uv, script, args))
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m, "_run_git", git)
    monkeypatch.setattr(m, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(m, "_run_gate", run_gate)
    range_calls = []
    monkeypatch.setattr(m, "range_error", lambda *a, **_k: range_calls.append(a))  # fake SHAs
    assert m.validate_development_push(subdir) is None
    assert range_calls == [(root.resolve(), base, head, "PRODUCT")]
    assert calls[0] == (subdir, ("rev-parse", "--show-toplevel"))
    assert all(cwd == root for cwd, _ in calls[1:])
    assert ("status", "--porcelain") not in {a for _, a in calls}
    assert gates == [
        (root, "uv", "scripts/governance/validate_policy_registry.py", ()),
        (root, "uv", "scripts/governance/igx_gov/sdd.py", ("publication-check",)),
    ]


@pytest.mark.parametrize("gate", ["Policy registry validation"])
def test_gate_failure_preserves_real_diagnostics(monkeypatch, tmp_path, gate):
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    root = tmp_path
    base, head = "a" * 40, "b" * 40

    def git(_, *args):
        outputs = {
            ("rev-parse", "--show-toplevel"): str(root),
            ("symbolic-ref", "HEAD"): "refs/heads/development",
            ("rev-parse", "origin/development"): base,
            ("rev-parse", "HEAD"): head,
            ("merge-base", "--is-ancestor", base, head): "",
        }
        return subprocess.CompletedProcess(args, 0, outputs[args], "")

    def run_gate(_, _uv, script, *args):
        fail = "validate_policy_registry" in script
        return subprocess.CompletedProcess(args, int(fail), "specific detail" if fail else "", "")

    monkeypatch.setattr(m, "_run_git", git)
    monkeypatch.setattr(m, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(m, "_run_gate", run_gate)
    range_calls = []
    monkeypatch.setattr(m, "range_error", lambda *a, **_k: range_calls.append(a))  # fake SHAs
    error = m.validate_development_push(root)
    assert error == f"{gate} failed (exit 1): specific detail"
    assert range_calls == [(root.resolve(), base, head, "PRODUCT")]


def test_run_gate_uses_uv_without_sync(monkeypatch, tmp_path):
    m = _load()
    calls = []

    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(m.subprocess, "run", run)
    m._run_gate(tmp_path, "uv", "scripts/governance/validate_policy_registry.py")
    argv, kwargs = calls[0]
    assert argv[:6] == ["uv", "run", "--no-sync", "--project", str(tmp_path), "python"]
    assert kwargs["cwd"] == tmp_path
    assert kwargs["capture_output"] is True


@pytest.fixture
def ff_repo(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    monkeypatch.setattr(m, "_uv_executable", lambda: "uv")

    def run_gate(cwd, _uv, script, *args):
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m, "_run_gate", run_gate)
    repo, base, head = _bootstrap_ff_development(tmp_path)
    return m, repo, base, head


def _assert_unchanged(repo: Path, before: dict[str, str | bytes]) -> None:
    after = _snapshot_tree(repo)
    assert after == before


@pytest.mark.parametrize(
    "mutate",
    [
        "clean",
        "untracked",
        "modified_tracked",
        "staged_only",
        "mixed",
    ],
)
def test_dirty_working_tree_positive_cases(ff_repo, mutate: str) -> None:
    m, repo, _base, _head = ff_repo
    if mutate == "untracked":
        (repo / "scripts/governance/push_fixture_untracked.txt").parent.mkdir(parents=True, exist_ok=True)
        (repo / "scripts/governance/push_fixture_untracked.txt").write_text("noise\n", encoding="utf-8")
    elif mutate == "modified_tracked":
        (repo / "scripts/governance/push_fixture_tracked.txt").write_text("dirty working tree\n", encoding="utf-8")
    elif mutate == "staged_only":
        (repo / "scripts/governance/push_fixture_stage.txt").parent.mkdir(parents=True, exist_ok=True)
        (repo / "scripts/governance/push_fixture_stage.txt").write_text("staged\n", encoding="utf-8")
        subprocess.run(
            ["git", *_GIT_IDENT, "add", "scripts/governance/push_fixture_stage.txt"],
            cwd=repo,
            check=True,
        )
    elif mutate == "mixed":
        (repo / "scripts/governance/push_fixture_untracked.txt").parent.mkdir(parents=True, exist_ok=True)
        (repo / "scripts/governance/push_fixture_untracked.txt").write_text("u\n", encoding="utf-8")
        (repo / "scripts/governance/push_fixture_tracked.txt").write_text("mix\n", encoding="utf-8")
        (repo / "scripts/governance/push_fixture_stage.txt").parent.mkdir(parents=True, exist_ok=True)
        (repo / "scripts/governance/push_fixture_stage.txt").write_text("s\n", encoding="utf-8")
        subprocess.run(
            ["git", *_GIT_IDENT, "add", "scripts/governance/push_fixture_stage.txt"],
            cwd=repo,
            check=True,
        )
    before = _snapshot_tree(repo)
    assert m.validate_development_push(repo) is None
    _assert_unchanged(repo, before)


def test_dirty_tree_policy_registry_gate_still_denies(ff_repo, monkeypatch) -> None:
    m, repo, _base, _head = ff_repo
    (repo / "scripts/governance/push_fixture_tracked.txt").write_text("y\n", encoding="utf-8")
    before = _snapshot_tree(repo)

    def run_gate(_cwd, _uv, script, *args):
        if "validate_policy_registry" in script:
            return subprocess.CompletedProcess(args, 1, "", "policy failure")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(m, "_run_gate", run_gate)
    error = m.validate_development_push(repo)
    assert error is not None
    assert error.startswith("Policy registry validation failed")
    _assert_unchanged(repo, before)


def test_local_development_not_fast_forward_denies(tmp_path, monkeypatch) -> None:
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    monkeypatch.setattr(m, "_uv_executable", lambda: "uv")
    monkeypatch.setattr(
        m,
        "_run_gate",
        lambda *_a, **_k: subprocess.CompletedProcess((), 0, "", ""),
    )
    repo, _base, _head = _bootstrap_ff_development(tmp_path)
    (repo / "remote_only.txt").write_text("remote\n", encoding="utf-8")
    subprocess.run(["git", *_GIT_IDENT, "add", "remote_only.txt"], cwd=repo, check=True)
    subprocess.run(
        ["git", *_GIT_IDENT, "commit", "-q", "-m", "remote\n\nRef: governance/tickets/T-IGX-058-D.md"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "push", "-q", "origin", "development"], cwd=repo, check=True)
    subprocess.run(["git", "reset", "--hard", "HEAD~1"], cwd=repo, check=True)
    subprocess.run(["git", "fetch", "origin", "development"], cwd=repo, check=True)
    (repo / "dirty.txt").write_text("d\n", encoding="utf-8")
    before = _snapshot_tree(repo)
    error = m.validate_development_push(repo)
    assert error is not None
    assert "fast-forward" in error
    _assert_unchanged(repo, before)


def test_missing_origin_development_denies(tmp_path, monkeypatch) -> None:
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "development"], cwd=repo, check=True)
    (repo / "f.txt").write_text("f\n", encoding="utf-8")
    subprocess.run(["git", *_GIT_IDENT, "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(
        ["git", *_GIT_IDENT, "commit", "-q", "-m", "c\n\nRef: governance/tickets/T-IGX-058-D.md"],
        cwd=repo,
        check=True,
    )
    (repo / "noise.txt").write_text("n\n", encoding="utf-8")
    before = _snapshot_tree(repo)
    error = m.validate_development_push(repo)
    assert error is not None
    assert "origin/development" in error
    _assert_unchanged(repo, before)


def test_wrong_current_branch_denies(tmp_path, monkeypatch) -> None:
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    bare = tmp_path / "origin.git"
    subprocess.run(["git", "init", "--bare", "-q", str(bare)], check=True)
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "development"], cwd=repo, check=True)
    (repo / "f.txt").write_text("f\n", encoding="utf-8")
    subprocess.run(["git", *_GIT_IDENT, "add", "f.txt"], cwd=repo, check=True)
    subprocess.run(
        ["git", *_GIT_IDENT, "commit", "-q", "-m", "c\n\nRef: governance/tickets/T-IGX-058-D.md"],
        cwd=repo,
        check=True,
    )
    subprocess.run(["git", "remote", "add", "origin", str(bare)], cwd=repo, check=True)
    subprocess.run(["git", "push", "-q", "origin", "development"], cwd=repo, check=True)
    subprocess.run(["git", "checkout", "-q", "-b", "feature"], cwd=repo, check=True)
    (repo / "noise.txt").write_text("n\n", encoding="utf-8")
    before = _snapshot_tree(repo)
    error = m.validate_development_push(repo)
    assert error is not None
    assert "development" in error
    _assert_unchanged(repo, before)


def test_run_gate_inherits_uv_directory_on_windows_path(monkeypatch, tmp_path):
    m = _load()
    captured = []

    def run(argv, **kwargs):
        captured.append((argv, kwargs))
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(m.subprocess, "run", run)
    uv = str(tmp_path / "uv-tools" / "uv.exe")
    Path(uv).parent.mkdir(parents=True)
    Path(uv).write_text("", encoding="utf-8")
    m._run_gate(tmp_path, uv, "scripts/governance/validate_policy_registry.py")
    _argv, kwargs = captured[0]
    env = kwargs["env"]
    assert str(Path(uv).parent) in env["PATH"].split(os.pathsep)[0:2]
    assert os.environ.get("USERNAME", "") == "" or env.get("USERNAME") == os.environ.get("USERNAME")


def test_child_env_preserves_unrelated_variables(monkeypatch, tmp_path):
    m = _load()
    monkeypatch.setenv("IGX_TEST_MARKER", "keep-me")
    uv = str(tmp_path / "uv.exe")
    Path(uv).write_text("", encoding="utf-8")
    env = m._child_env_with_uv(uv)
    assert env.get("IGX_TEST_MARKER") == "keep-me"


def test_sdd_publication_gate_denies_failed_project_check(ff_repo, monkeypatch):
    m, repo, _base, _head = ff_repo
    before = _snapshot_tree(repo)

    def run_publication(_cwd, _uv):
        return subprocess.CompletedProcess((), 1, "", "stale witness")

    monkeypatch.setattr(m, "_run_sdd_publication_gate", run_publication)
    assert m.validate_development_push(repo) == "SDD publication preflight failed (exit 1): stale witness"
    _assert_unchanged(repo, before)


def test_run_sdd_publication_gate_non_enrolled_uses_project_script(monkeypatch, tmp_path):
    m = _load()
    calls = []

    def run_gate(cwd, uv, script, *args):
        calls.append((cwd, uv, script, args))
        return subprocess.CompletedProcess(args, 0, "", "")

    import scripts.governance.igx_gov.sdd as sdd_module

    monkeypatch.setattr(m, "_run_gate", run_gate)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: False)
    m._run_sdd_publication_gate(tmp_path, "uv")
    assert calls == [(tmp_path, "uv", "scripts/governance/igx_gov/sdd.py", ("publication-check",))]


def test_run_sdd_publication_gate_nested_uses_host_module(monkeypatch, tmp_path):
    m = _load()
    host = tmp_path / "host"
    execution = host / "nested" / "trial"
    execution.mkdir(parents=True)
    captured = []

    class _Handoff:
        delivery_method = "IGX-SDD v0.2"
        session_name = "session"
        ticket = "governance/tickets/T-IGX-989-A.md"
        delta_ref = "governance/tickets/plans/PLAN.md@" + "a" * 40 + "#X"

    import scripts.governance.igx_gov.sdd as sdd_module

    def fake_run(argv, **kwargs):
        captured.append((argv, kwargs))
        if "-c" in argv:
            trusted = host / "scripts" / "governance" / "igx_gov" / "sdd.py"
            return subprocess.CompletedProcess(argv, 0, str(trusted.resolve()), "")
        return subprocess.CompletedProcess(argv, 0, "", "")

    (host / "scripts" / "governance" / "igx_gov").mkdir(parents=True)
    (host / "scripts" / "governance" / "igx_gov" / "sdd.py").write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(m, "_hook_repository_root", lambda: host)
    monkeypatch.setattr(m.subprocess, "run", fake_run)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: True)
    monkeypatch.setattr(sdd_module, "enrolled_handoff", lambda _repo: _Handoff())
    monkeypatch.setattr(
        sdd_module,
        "read_cursor_binding",
        lambda _repo, _handoff: {
            "host_workspace_root": str(host),
            "execution_repository": str(execution),
        },
    )
    monkeypatch.setattr(sdd_module, "_execution_repository_authorized", lambda *_a, **_k: True)
    uv_path = str(tmp_path / "uv-tools" / "uv.exe")
    Path(uv_path).parent.mkdir(parents=True)
    Path(uv_path).write_text("", encoding="utf-8")
    m._run_sdd_publication_gate(execution, uv_path)
    assert len(captured) >= 2
    probe_argv, _probe_kwargs = captured[0]
    assert "-P" in probe_argv and "-c" in probe_argv
    argv, kwargs = captured[-1]
    assert argv[:10] == [
        uv_path,
        "run",
        "--no-sync",
        "--project",
        str(host),
        "python",
        "-P",
        "-m",
        "scripts.governance.igx_gov.sdd",
        "publication-check",
    ]
    assert kwargs["cwd"] == execution
    assert "PYTHONPATH" not in kwargs["env"]


def test_run_sdd_publication_gate_rejects_missing_binding(monkeypatch, tmp_path):
    m = _load()
    host = tmp_path / "host"
    execution = host / "nested"
    execution.mkdir(parents=True)

    import scripts.governance.igx_gov.sdd as sdd_module

    class _Handoff:
        pass

    monkeypatch.setattr(m, "_hook_repository_root", lambda: host)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: True)
    monkeypatch.setattr(sdd_module, "enrolled_handoff", lambda _repo: _Handoff())
    monkeypatch.setattr(sdd_module, "read_cursor_binding", lambda _repo, _handoff: None)
    result = m._run_sdd_publication_gate(execution, "uv")
    assert result.returncode == 1
    assert "missing or invalid host enrollment binding" in result.stderr


def test_run_sdd_publication_gate_rejects_unauthorized_host_routing(monkeypatch, tmp_path):
    m = _load()
    hook_host = tmp_path / "hook-host"
    other_host = tmp_path / "other-host"
    execution = hook_host / "trial"
    execution.mkdir(parents=True)

    import scripts.governance.igx_gov.sdd as sdd_module

    class _Handoff:
        pass

    monkeypatch.setattr(m, "_hook_repository_root", lambda: hook_host)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: True)
    monkeypatch.setattr(sdd_module, "enrolled_handoff", lambda _repo: _Handoff())
    monkeypatch.setattr(
        sdd_module,
        "read_cursor_binding",
        lambda _repo, _handoff: {
            "host_workspace_root": str(other_host),
            "execution_repository": str(execution),
        },
    )
    result = m._run_sdd_publication_gate(execution, "uv")
    assert result.returncode == 1
    assert "unauthorized host workspace routing" in result.stderr


def test_run_sdd_publication_gate_rejects_execution_binding_mismatch(monkeypatch, tmp_path):
    m = _load()
    host = tmp_path / "host"
    execution = host / "trial"
    execution.mkdir(parents=True)

    import scripts.governance.igx_gov.sdd as sdd_module

    class _Handoff:
        pass

    monkeypatch.setattr(m, "_hook_repository_root", lambda: host)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: True)
    monkeypatch.setattr(sdd_module, "enrolled_handoff", lambda _repo: _Handoff())
    monkeypatch.setattr(
        sdd_module,
        "read_cursor_binding",
        lambda _repo, _handoff: {
            "host_workspace_root": str(host),
            "execution_repository": str(host / "other"),
        },
    )
    result = m._run_sdd_publication_gate(execution, "uv")
    assert result.returncode == 1
    assert "execution repository binding mismatch" in result.stderr


def test_run_sdd_publication_gate_rejects_module_origin_mismatch(monkeypatch, tmp_path):
    m = _load()
    host = tmp_path / "host"
    execution = host / "nested" / "trial"
    execution.mkdir(parents=True)
    outsider = tmp_path / "outsider"
    outsider.mkdir()
    (outsider / "scripts" / "governance" / "igx_gov").mkdir(parents=True)
    (outsider / "scripts" / "governance" / "igx_gov" / "sdd.py").write_text("# shadow\n", encoding="utf-8")

    class _Handoff:
        delivery_method = "IGX-SDD v0.2"
        session_name = "session"
        ticket = "governance/tickets/T-IGX-099-A.md"
        delta_ref = "governance/tickets/plans/PLAN.md@" + "a" * 40 + "#X"

    import scripts.governance.igx_gov.sdd as sdd_module

    def fake_probe(argv, **kwargs):
        return subprocess.CompletedProcess(argv, 0, str(outsider / "scripts/governance/igx_gov/sdd.py"), "")

    (host / "scripts" / "governance" / "igx_gov").mkdir(parents=True)
    (host / "scripts" / "governance" / "igx_gov" / "sdd.py").write_text("# trusted\n", encoding="utf-8")
    monkeypatch.setattr(m, "_hook_repository_root", lambda: host)
    monkeypatch.setattr(m.subprocess, "run", fake_probe)
    monkeypatch.setattr(sdd_module, "is_sdd_enrolled", lambda _repo: True)
    monkeypatch.setattr(sdd_module, "enrolled_handoff", lambda _repo: _Handoff())
    monkeypatch.setattr(
        sdd_module,
        "read_cursor_binding",
        lambda _repo, _handoff: {
            "host_workspace_root": str(host),
            "execution_repository": str(execution),
        },
    )
    monkeypatch.setattr(sdd_module, "_execution_repository_authorized", lambda *_a, **_k: True)
    result = m._run_sdd_publication_gate(execution, "uv")
    assert result.returncode == 1
    assert "module origin mismatch" in result.stderr


@pytest.mark.parametrize(
    ("profile", "failed_step"),
    [
        ("fast", None),
        ("fast", 1),
        ("fast", 2),
        ("smoke", None),
        ("enterprise", None),
        ("full", None),
    ],
)
@pytest.mark.parametrize("profile", ["enterprise", "full"])
def test_heavy_profiles_are_refused_outside_operator_mode(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], profile: str
) -> None:
    from scripts.governance.igx_gov import ticket

    for name in ("CI", ticket.OPERATOR_HEAVY_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(ticket.subprocess, "run", lambda *a, **k: pytest.fail("no gate step may start"))
    assert ticket.run_ticket(profile=profile, skip_smoke=True) == 2
    assert "Operator mode only" in capsys.readouterr().err
    assert ticket.heavy_profile_refusal("smoke", {}) is None and ticket.heavy_profile_refusal("fast", {}) is None
    assert ticket.heavy_profile_refusal(profile, {"CI": "true"}) is None
    assert ticket.heavy_profile_refusal(profile, {ticket.OPERATOR_HEAVY_ENV: "1"}) is None
    assert ticket.heavy_profile_refusal(profile, {ticket.OPERATOR_HEAVY_ENV: "0"})


def test_smoke_hint_is_for_runtime_or_agents_source_only() -> None:
    from scripts.governance.igx_gov import ticket

    assert ticket._push_touches_runtime(frozenset({"intergrax/runtime/x.py"}))
    assert not ticket._push_touches_runtime(frozenset({"tests/unit/governance/test_a.py", "docs/a.md"}))


def test_ticket_fast_gate_does_not_resync(
    monkeypatch: pytest.MonkeyPatch, profile: str, failed_step: int | None
) -> None:
    from scripts.governance.igx_gov import sdd, ticket

    monkeypatch.setattr(sdd, "verify_publication_alignment", lambda *args, **kwargs: (True, {"enrolled": False}))
    monkeypatch.setenv(ticket.OPERATOR_HEAVY_ENV, "1")  # enterprise and full are Operator mode only
    calls: list[list[str]] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> subprocess.CompletedProcess[str]:
        assert cwd == ticket._REPO
        assert check is False
        calls.append(command)
        return subprocess.CompletedProcess(command, 7 if len(calls) == failed_step else 0)

    monkeypatch.setattr(ticket.subprocess, "run", run)
    assert ticket.run_ticket(profile=profile, skip_smoke=True) == (7 if failed_step else 0)

    expected = [
        [sys.executable, str(ticket._REPO / "scripts/governance/validate_policy_registry.py")],
        [sys.executable, str(ticket._REPO / "scripts/ci/run_regression_gate_ci.py"), "--profile", profile],
    ]
    if profile == "fast":
        expected[1].append("--skip-uv-sync")
    assert calls == expected[:failed_step]


def test_ticket_rejects_invalid_enrollment_before_any_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    from scripts.governance.igx_gov import sdd, ticket

    monkeypatch.setattr(
        sdd, "verify_publication_alignment", lambda *args, **kwargs: (False, {"enrolled": True, "error": "fixture"})
    )

    def unexpected_run(*args: object, **kwargs: object) -> None:
        pytest.fail("invalid enrollment must not dispatch a subprocess")

    monkeypatch.setattr(ticket.subprocess, "run", unexpected_run)
    assert ticket.run_ticket(skip_smoke=True) == 14


@pytest.fixture
def coordination_repo(tmp_path, monkeypatch):
    m = _load()
    monkeypatch.delenv("IGX_HOOKS", raising=False)
    monkeypatch.delenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", raising=False)
    monkeypatch.setattr(m, "_validate_gates", lambda *_args: None)
    root = tmp_path / "report-repo"
    root.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "development", str(root)], check=True)
    spec = "coordination/adaptive-harness-evolution/0001-budget/SPEC.md"
    report = spec.replace("SPEC.md", "REPORT.md")
    (root / spec).parent.mkdir(parents=True)
    (root / spec).write_text("# Specification\n", encoding="utf-8")
    (root / ".githooks").mkdir()
    (root / ".githooks/pre-push").write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    assert _git(root, "config", "core.hooksPath", ".githooks").returncode == 0
    assert _git(root, "add", ".").returncode == 0
    assert _git(root, *_GIT_IDENT, "commit", "-qm", "base").returncode == 0
    base = _git(root, "rev-parse", "HEAD").stdout.strip()
    assert _git(root, "update-ref", "refs/remotes/origin/development", base).returncode == 0
    assert _git(root, "switch", "-qc", "report/ahe-0001").returncode == 0
    return m, root, spec, report, base


def _coordination_commit(root, path, body):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(body, encoding="utf-8")
    assert _git(root, "add", path).returncode == 0
    assert _git(root, *_GIT_IDENT, "commit", "-qm", "artifact").returncode == 0


def test_coordination_report_from_owned_branch_preserves_gates(coordination_repo, monkeypatch):
    m, root, _, report, base = coordination_repo
    _coordination_commit(root, report, "# PARTIAL\n")
    seen = []
    monkeypatch.setattr(m, "_validate_gates", lambda *args: seen.append(args) or "gate failure")
    assert m.validate_coordination_push(root, expected_path=report, spec_commit=base) == "gate failure"
    assert seen == [(root.resolve(), base, _git(root, "rev-parse", "HEAD").stdout.strip())]
    monkeypatch.setattr(m, "_validate_gates", lambda *_args: None)
    assert m.validate_coordination_push(root, expected_path=report, spec_commit=base) is None


@pytest.mark.parametrize("kind", ["product", "extra_commit", "dirty", "missing_spec", "wrong_pin", "skip"])
def test_coordination_report_rejects_unsafe_range(coordination_repo, monkeypatch, kind):
    m, root, _, report, base = coordination_repo
    if kind == "missing_spec":
        report = "coordination/intelligence/0002-unissued/REPORT.md"
    _coordination_commit(root, report, "# BLOCKED\n")
    if kind == "product":
        (root / "product.py").write_text("x = 1\n", encoding="utf-8")
        assert _git(root, "add", "product.py").returncode == 0
        assert _git(root, *_GIT_IDENT, "commit", "--amend", "--no-edit").returncode == 0
    elif kind == "extra_commit":
        _coordination_commit(root, "foreign.txt", "foreign\n")
    elif kind == "dirty":
        (root / "foreign.txt").write_text("foreign\n", encoding="utf-8")
    elif kind == "skip":
        monkeypatch.setenv("IGX_CURSOR_PUSH_PRECHECK_SKIP", "1")
    pin = "0" * 40 if kind == "wrong_pin" else None
    assert m.validate_coordination_push(root, spec_commit=pin) is not None


def test_coordination_spec_only_from_assigned_roadmap(coordination_repo):
    m, root, _, _, _ = coordination_repo
    spec = "coordination/intelligence/0002-next/SPEC.md"
    _coordination_commit(
        root,
        spec,
        "## Execution Directive\ndo it\n## 1. Identity & References\nx\n## 2. Objective\nx\n"
        "## 3. Implementation\nx\n## 4. Acceptance\nx\n## 5. Constraints & Delivery\nx\n",
    )
    assert m.validate_coordination_push(root, artifact="SPEC", allowed_roadmaps={"intelligence"}) is None
    assert m.validate_coordination_push(root, artifact="SPEC", allowed_roadmaps={"arch-freeze"}) is not None
    assert m.validate_coordination_push(root) is not None


def test_coordination_report_inherits_identical_main_hook(coordination_repo):
    m, main, _, report, base = coordination_repo
    linked = main.parent / "linked-report"
    assert _git(main, "config", "core.hooksPath", str(main / ".githooks")).returncode == 0
    assert _git(main, "worktree", "add", "-b", "report/linked", str(linked), base).returncode == 0
    _coordination_commit(linked, report, "# PARTIAL\n")
    assert m.validate_coordination_push(linked) is None
    (main / ".githooks/pre-push").write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    assert "differs" in m.validate_coordination_push(linked)


_SPEC_BODY = (
    "## Execution Directive\ndo it\n## 1. Identity & References\nx\n## 2. Objective\nx\n"
    "## 3. Implementation\nx\n## 4. Acceptance\nx\n## 5. Constraints & Delivery\nx\n"
)


def test_coordination_push_rejects_ghost_domain_accepts_existing(coordination_repo, monkeypatch):
    m, root, _, _, _ = coordination_repo
    monkeypatch.setattr(m.fxc, "domains", lambda _root: ("adaptive-harness-evolution",))
    ghost = "coordination/ghost-domain/0002-next/SPEC.md"
    _coordination_commit(root, ghost, _SPEC_BODY)
    assert m.validate_coordination_push(root, artifact="SPEC") == "Expected exactly one new coordination SPEC.md."
    assert _git(root, "reset", "-q", "--hard", "HEAD~1").returncode == 0
    real = "coordination/adaptive-harness-evolution/0002-next/SPEC.md"
    _coordination_commit(root, real, _SPEC_BODY)
    assert m.validate_coordination_push(root, artifact="SPEC") is None

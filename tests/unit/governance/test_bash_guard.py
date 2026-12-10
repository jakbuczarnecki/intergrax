# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / "scripts" / "hooks" / "igx_bash_guard.py"


def _run(command: str, cwd: Path, **env: str) -> dict:
    base = {k: v for k, v in os.environ.items() if k != "IGX_HOOKS"}
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"tool_name": "Bash", "tool_input": {"command": command}, "cwd": str(cwd)}),
        capture_output=True,
        text=True,
        env={**base, **env},
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout else {}


def _denied(out: dict) -> bool:
    return out.get("hookSpecificOutput", {}).get("permissionDecision") == "deny"


def test_cat_large_file_denied(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    assert _denied(_run("cat big.txt", tmp_path))
    assert _denied(_run("git status && Get-Content big.txt", tmp_path))


def test_cat_small_file_allowed(tmp_path: Path) -> None:
    (tmp_path / "small.txt").write_text("x")
    assert not _denied(_run("cat small.txt", tmp_path))


def test_sed_wide_range_denied(tmp_path: Path) -> None:
    assert _denied(_run("sed -n '1,700p' file.py", tmp_path))
    assert not _denied(_run("sed -n '1,600p' file.py", tmp_path))


def test_other_commands_untouched(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    assert not _denied(_run("grep -n foo big.txt", tmp_path))
    assert not _denied(_run("ls -la", tmp_path))


def test_kill_switch(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    assert not _denied(_run("cat big.txt", tmp_path, IGX_HOOKS="off"))


def test_powershell_get_content_of_large_file_denied(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    assert _denied(_run('powershell -Command "Get-Content big.txt"', tmp_path))
    assert _denied(
        _run('powershell.exe -NoProfile -Command "Get-Content -Path big.txt | Select-Object -First 5"', tmp_path)
    )
    assert _denied(_run("pwsh -c 'gc big.txt'", tmp_path))
    assert _denied(_run('pwsh -NoProfile -Command "type .\\big.txt"', tmp_path))
    assert _denied(_run("git status && powershell -Command \"Get-Content 'big.txt'\"", tmp_path))
    assert _denied(_run(f'pwsh -Command "Get-Content {tmp_path / "big.txt"}"', tmp_path))


def test_powershell_other_commands_and_small_files_allowed(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    (tmp_path / "small.txt").write_text("x")
    assert not _denied(_run('powershell -Command "Get-ChildItem big.txt"', tmp_path))
    assert not _denied(_run('pwsh -Command "Get-ChildItem -Recurse"', tmp_path))
    assert not _denied(_run('powershell -Command "Get-Content small.txt"', tmp_path))
    assert not _denied(_run("pwsh -File script.ps1", tmp_path))
    assert not _denied(_run('powershell -Command "Select-String foo big.txt"', tmp_path))


def test_powershell_kill_switch(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 90_000)
    assert not _denied(_run('powershell -Command "Get-Content big.txt"', tmp_path, IGX_HOOKS="off"))


# --- T-IGX-152-A: publication guard (AT-A10, AT-A16), runs for Bash and PowerShell before IGX_HOOKS=off ---

SETTINGS = Path(__file__).resolve().parents[3] / ".claude" / "settings.json"
SESSION = "local_44444444-4444-4444-8444-444444444444"
CLI = "cli-session-1"
MERGE_CMD = f"uv run python -m scripts.governance.igx_gov merge --pr 1 --expect-sha {'a' * 40} --session {SESSION}"


def _load_guard() -> object:
    import importlib.util

    spec = importlib.util.spec_from_file_location("igx_bash_guard_under_test", HOOK)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _pub(
    command: str, cwd: Path, *, tool: str = "Bash", session: str = CLI, transcript: str | None = None, **env: str
) -> dict:
    base = {k: v for k, v in os.environ.items() if k != "IGX_HOOKS"}
    payload = {"tool_name": tool, "tool_input": {"command": command}, "cwd": str(cwd), "session_id": session}
    if transcript is not None:
        payload["transcript_path"] = transcript
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps(payload),
        capture_output=True,
        text=True,
        env={**base, **env},
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout) if done.stdout else {}


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, check=True)  # noqa: S603, S607


def _clean_checkout(root: Path) -> Path:
    """A git checkout whose merge-control files equal refs/remotes/origin/development (self-check passes)."""
    repo = root / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "igx/x")
    files = [*_load_guard().SELF_CHECK_FILES, "scripts/governance/igx_gov/__init__.py"]  # type: ignore[attr-defined]
    assert {"scripts/__init__.py", "scripts/governance/__init__.py"} <= set(files)
    for rel in files:
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x\n")
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "base")
    _git(repo, "update-ref", "refs/remotes/origin/development", "HEAD")
    return repo


def _default_transcript(root: Path) -> tuple[Path, str]:
    """A fake USERPROFILE with a valid default-layout transcript file: ``(home, transcript_path)``."""
    home = root / "home"
    transcript = home / ".claude" / "projects" / "proj" / f"{CLI}.jsonl"
    transcript.parent.mkdir(parents=True, exist_ok=True)
    transcript.write_text("", encoding="utf-8")
    return home, str(transcript)


def _pub_default(command: str, repo: Path, root: Path, appdata: Path, **kw: str) -> dict:
    home, transcript = _default_transcript(root)
    return _pub(command, repo, transcript=transcript, APPDATA=str(appdata), USERPROFILE=str(home), **kw)


def _record(appdata: Path, name: str, data: dict, folder: str = "a/b") -> None:
    path = appdata / "Claude" / "claude-code-sessions" / folder / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_at_a10_merge_allowed_with_one_matching_record_and_clean_checkout(tmp_path: Path) -> None:
    repo, appdata = _clean_checkout(tmp_path), tmp_path / "appdata"
    _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": CLI})
    assert not _denied(_pub_default(MERGE_CMD, repo, tmp_path, appdata))
    assert not _denied(_pub_default(MERGE_CMD, repo, tmp_path, appdata, tool="PowerShell"))


def test_at_a10_merge_denied_when_self_check_fails(tmp_path: Path) -> None:
    repo, appdata = _clean_checkout(tmp_path), tmp_path / "appdata"
    _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": CLI})
    (repo / "scripts" / "governance" / "agent_merge.py").write_bytes(b"changed\n")
    assert _denied(_pub_default(MERGE_CMD, repo, tmp_path, appdata))


def _deny_case(case: str, tmp_path: Path) -> dict:
    repo, appdata = _clean_checkout(tmp_path), tmp_path / "appdata"
    good = {"sessionId": SESSION, "cliSessionId": CLI}
    command, tool, env = MERGE_CMD, "Bash", {}
    if case == "cli_mismatch":
        _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": "other"})
    elif case == "session_mismatch":
        _record(appdata, SESSION, {"sessionId": "local_55555555-5555-4555-8555-555555555555", "cliSessionId": CLI})
    elif case == "two_records":
        _record(appdata, SESSION, good)
        _record(appdata, SESSION, good, folder="c/d")
    elif case == "no_record":
        pass
    elif case == "cloud_id":
        cloud = "cloud_44444444-4444-4444-8444-444444444444"
        _record(appdata, cloud, {"sessionId": cloud, "cliSessionId": CLI})
        command = MERGE_CMD.replace(SESSION, cloud)
    elif case == "hooks_off":
        _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": "other"})
        env["IGX_HOOKS"] = "off"
    elif case == "powershell":
        _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": "other"})
        tool = "PowerShell"
    elif case == "agent_merge_module":
        command = f"python -m scripts.governance.agent_merge --pr 1 --expect-sha {'a' * 40}"
    return _pub_default(command, repo, tmp_path, appdata, tool=tool, **env)


@pytest.mark.parametrize(
    "case",
    [
        "cli_mismatch",
        "session_mismatch",
        "two_records",
        "no_record",
        "cloud_id",
        "hooks_off",
        "powershell",
        "agent_merge_module",
    ],  # fmt: skip
)
def test_at_a10_merge_denied(case: str, tmp_path: Path) -> None:
    assert _denied(_deny_case(case, tmp_path))


@pytest.mark.parametrize(
    ("command", "code"),
    [
        (MERGE_CMD, 2),
        ("python -m scripts.governance.agent_merge --pr 1", 2),
        ("uv run python -m scripts.governance.igx_gov review-record --pr 1", 2),  # T-IGX-178-A
        ("python scripts/governance/igx_gov/review_record.py --pr 1", 2),
        ("git status", 0),
    ],
)
def test_at_a10_guard_file_missing_blocks_merge_only(command: str, code: int) -> None:
    """The inline runner in .claude/settings.json exits 2 for merges when igx_bash_guard.py cannot be found."""
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    hooks = [h for e in settings["hooks"]["PreToolUse"] if e["matcher"] == "Bash|PowerShell" for h in e["hooks"]]
    inline = next(h["command"] for h in hooks if "igx_bash_guard.py" in h["command"])
    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PROJECT_DIR"}
    payload = json.dumps({"tool_name": "Bash", "tool_input": {"command": command}})
    with tempfile.TemporaryDirectory(prefix="igx-no-guard-") as outside:  # pytest tmp_path lies inside the repo
        assert not any(
            (Path(d) / "scripts" / "hooks" / "igx_bash_guard.py").is_file() for d in [outside, *Path(outside).parents]
        )
        done = subprocess.run(inline, shell=True, cwd=outside, input=payload, text=True, env=env, check=False)  # noqa: S602
    assert done.returncode == code


REVIEW_CMD = (
    "uv run python -m scripts.governance.igx_gov review-record --pr 1 --ticket governance/tickets/T-IGX-900-A.md "
    f"--sha {'a' * 40} --session {SESSION}"
)


def test_t_igx_178_a_review_record_is_bound_like_merge(tmp_path: Path) -> None:
    repo, appdata = _clean_checkout(tmp_path), tmp_path / "appdata"
    _record(appdata, SESSION, {"sessionId": SESSION, "cliSessionId": CLI})
    assert not _denied(_pub_default(REVIEW_CMD, repo, tmp_path, appdata))
    assert _denied(_pub_default(REVIEW_CMD, repo, tmp_path, appdata, session="other-cli"))
    assert _denied(_pub_default(REVIEW_CMD.replace(f" --session {SESSION}", ""), repo, tmp_path, appdata))
    assert _denied(_pub_default("python -m scripts.governance.igx_gov.review_record --pr 1", repo, tmp_path, appdata))
    (repo / "scripts" / "governance" / "agent_merge.py").write_bytes(b"changed\n")
    assert _denied(_pub_default(REVIEW_CMD, repo, tmp_path, appdata))


class _Host:
    """Fake host dirs (APPDATA, LOCALAPPDATA, USERPROFILE) under tmp_path for profile-aware session binding."""

    def __init__(self, root: Path) -> None:
        self.repo = _clean_checkout(root)
        self.appdata, self.local, self.home = root / "appdata", root / "local", root / "home"
        for d in (self.appdata, self.local, self.home):
            d.mkdir()

    @property
    def env(self) -> dict[str, str]:
        return {"APPDATA": str(self.appdata), "LOCALAPPDATA": str(self.local), "USERPROFILE": str(self.home)}

    def profile_root(self, name: str) -> Path:
        return self.local / "ClaudeDesktopProfiles" / name / "desktop" / "claude-code-sessions"

    def record(self, profile: str | None, data: dict, name: str = SESSION, folder: str = "a/b") -> Path:
        root = self.profile_root(profile) if profile else self.appdata / "Claude" / "claude-code-sessions"
        path = root / folder / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def transcript(self, profile: str | None, *, create: bool = True) -> str:
        if profile is None:
            path = self.home / ".claude" / "projects" / "proj" / f"{CLI}.jsonl"
        else:
            path = self.local / "ClaudeDesktopProfiles" / profile / "code" / "projects" / "proj" / f"{CLI}.jsonl"
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("", encoding="utf-8")
        return str(path)

    def run(self, command: str, transcript: str | None, **kw: str) -> dict:
        return _pub(command, self.repo, transcript=transcript, **self.env, **kw)


GOOD = {"sessionId": SESSION, "cliSessionId": CLI}


@pytest.mark.parametrize("command", [MERGE_CMD, REVIEW_CMD])
@pytest.mark.parametrize("profile", [None, "work"])
def test_profile_record_allowed_in_running_profile(tmp_path: Path, command: str, profile: str | None) -> None:
    host = _Host(tmp_path)
    host.record(profile, GOOD)
    assert not _denied(host.run(command, host.transcript(profile)))


def test_profile_isolation_between_default_and_named(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.record(None, GOOD)
    assert _denied(host.run(MERGE_CMD, host.transcript("work")))
    (tmp_path / "rev").mkdir()
    other = _Host(tmp_path / "rev")
    other.record("work", GOOD)
    assert _denied(other.run(MERGE_CMD, other.transcript(None)))
    assert _denied(other.run(MERGE_CMD, None))  # no transcript: no profile, no fallback


def test_same_session_id_in_two_profiles_running_profile_decides(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.record("work", GOOD)
    host.record("play", {"sessionId": SESSION, "cliSessionId": "other"})
    assert not _denied(host.run(MERGE_CMD, host.transcript("work")))
    assert _denied(host.run(MERGE_CMD, host.transcript("play")))
    assert _denied(host.run(MERGE_CMD, host.transcript("third")))


def test_two_records_inside_named_profile_denied(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.record("work", GOOD)
    host.record("work", GOOD, folder="c/d")
    assert _denied(host.run(MERGE_CMD, host.transcript("work")))


@pytest.mark.parametrize("case", ["unreadable", "not_dict", "session_mismatch", "cli_mismatch", "empty_payload"])
def test_named_profile_bad_records_denied(tmp_path: Path, case: str) -> None:
    host = _Host(tmp_path)
    session = CLI
    if case == "unreadable":
        host.record("work", GOOD).write_text("{not json", encoding="utf-8")
    elif case == "not_dict":
        host.record("work", ["x"])  # type: ignore[arg-type]
    elif case == "session_mismatch":
        host.record("work", {"sessionId": "local_55555555-5555-4555-8555-555555555555", "cliSessionId": CLI})
    elif case == "cli_mismatch":
        host.record("work", {"sessionId": SESSION, "cliSessionId": "other"})
    else:
        host.record("work", {"sessionId": SESSION, "cliSessionId": ""})
        session = ""
    assert _denied(host.run(MERGE_CMD, host.transcript("work"), session=session))


def test_named_profile_non_local_id_denied(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    cloud = "cloud_44444444-4444-4444-8444-444444444444"
    host.record("work", {"sessionId": cloud, "cliSessionId": CLI}, name=cloud)
    assert _denied(host.run(MERGE_CMD.replace(SESSION, cloud), host.transcript("work")))


def test_nested_profile_path_is_not_a_profile_layout(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    host.record("a", GOOD)
    host.record("b", GOOD)
    nested = host.local / "ClaudeDesktopProfiles" / "a" / "b" / "c" / f"{CLI}.jsonl"
    nested.parent.mkdir(parents=True)
    nested.write_text("", encoding="utf-8")
    assert _denied(host.run(MERGE_CMD, str(nested)))
    assert not _denied(host.run(MERGE_CMD, host.transcript("a")))


def _profile_cases(host: _Host) -> dict[str, tuple[str | None, dict[str, str]]]:
    """Transcript inputs from which the profile cannot be determined: ``name -> (transcript, env overrides)``."""
    host.record(None, GOOD)
    host.record("work", GOOD)
    profiles = host.local / "ClaudeDesktopProfiles"
    outside = host.home.parent / "elsewhere" / f"{CLI}.jsonl"
    flat = profiles / "work" / f"{CLI}.jsonl"
    for f in (outside, flat):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text("", encoding="utf-8")
    valid_default = Path(host.transcript(None))
    trav = os.sep.join([str(profiles), "..", "..", *valid_default.relative_to(host.home.parent).parts])
    return {
        "none": (None, {}),
        "empty": ("", {}),
        "blank": ("   ", {}),
        "relative": (f"home/.claude/projects/proj/{CLI}.jsonl", {}),
        "missing_file": (host.transcript(None, create=False).replace(".jsonl", "-x.jsonl"), {}),
        "outside_layouts": (str(outside), {}),
        "profile_not_code_projects": (str(flat), {}),
        "profiles_traversal": (trav, {}),
        "named_without_localappdata": (host.transcript("work"), {"LOCALAPPDATA": ""}),
        "default_without_appdata": (host.transcript(None), {"APPDATA": ""}),
    }


@pytest.mark.parametrize("command", [MERGE_CMD, REVIEW_CMD])
@pytest.mark.parametrize(
    "case",
    [
        "none",
        "empty",
        "blank",
        "relative",
        "missing_file",
        "outside_layouts",
        "profile_not_code_projects",
        "profiles_traversal",
        "named_without_localappdata",
        "default_without_appdata",
    ],  # fmt: skip
)
def test_unknown_profile_fails_closed(tmp_path: Path, command: str, case: str) -> None:
    host = _Host(tmp_path)
    transcript, env = _profile_cases(host)[case]
    assert _denied(_pub(command, host.repo, transcript=transcript, **{**host.env, **env}))


def test_unknown_profile_transcript_not_a_string_denied() -> None:
    guard = _load_guard()
    for value in (None, 5, ["x"], {"a": 1}):
        assert guard._records_root(value)[0] is None  # type: ignore[attr-defined]


@pytest.mark.parametrize("command", [MERGE_CMD, REVIEW_CMD])
def test_valid_profiles_allowed_including_nested_shell(tmp_path: Path, command: str) -> None:
    host = _Host(tmp_path)
    host.record(None, GOOD)
    host.record("work", GOOD)
    for profile in (None, "work"):
        assert not _denied(host.run(command, host.transcript(profile)))
        assert not _denied(host.run(f'bash -c "{command}"', host.transcript(profile)))


def _link(link: Path, target: Path) -> None:
    """Redirect ``link`` to ``target`` (directory or file) with a symlink, else a junction; skip when impossible."""
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(target, target_is_directory=target.is_dir())
        return
    except OSError:
        if os.name != "nt" or not target.is_dir():
            pytest.skip("symlinks cannot be created on this platform")
    try:
        import _winapi

        _winapi.CreateJunction(str(target), str(link))  # type: ignore[attr-defined]
    except (ImportError, OSError):
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], capture_output=True, check=False)  # noqa: S603, S607
        if done.returncode != 0:
            pytest.skip("symlinks and junctions cannot be created on this platform")


def _redirected_host(tmp_path: Path, case: str) -> tuple[_Host, str]:
    """A host whose genuine record is reachable only through a redirected directory/file of ``case``."""
    host = _Host(tmp_path)
    cdp = host.local / "ClaudeDesktopProfiles"
    host.record("other", GOOD)
    work = cdp / "work"
    away = tmp_path / "away"
    if case == "named_records_root":
        transcript = host.transcript("work")
        _link(host.profile_root("work"), host.profile_root("other"))
    elif case == "named_profile_dir":
        host.transcript("other")
        _link(work, cdp / "other")
        transcript = host.transcript("work", create=False)
    elif case == "named_desktop_dir":
        transcript = host.transcript("work")
        _link(work / "desktop", cdp / "other" / "desktop")
    elif case == "named_record_subdir":
        transcript = host.transcript("work")
        (away / "b").mkdir(parents=True)
        (away / "b" / f"{SESSION}.json").write_text(json.dumps(GOOD), encoding="utf-8")
        _link(host.profile_root("work") / "a", away)
    elif case == "named_project_dir":
        host.record("work", GOOD)
        away.mkdir()
        (away / f"{CLI}.jsonl").write_text("", encoding="utf-8")
        _link(work / "code" / "projects" / "proj", away)
        transcript = host.transcript("work", create=False)
    elif case == "named_transcript_file":
        host.record("work", GOOD)
        away.mkdir()
        (away / "t.jsonl").write_text("", encoding="utf-8")
        transcript = host.transcript("work", create=False)
        _link(Path(transcript), away / "t.jsonl")
    elif case == "default_records_root":
        transcript = host.transcript(None)
        (away / "a" / "b").mkdir(parents=True)
        (away / "a" / "b" / f"{SESSION}.json").write_text(json.dumps(GOOD), encoding="utf-8")
        _link(host.appdata / "Claude" / "claude-code-sessions", away)
    elif case == "default_claude_dir":
        host.record(None, GOOD)
        (away / "projects" / "proj").mkdir(parents=True)
        (away / "projects" / "proj" / f"{CLI}.jsonl").write_text("", encoding="utf-8")
        _link(host.home / ".claude", away)
        transcript = host.transcript(None, create=False)
    elif case == "default_projects_dir":
        host.record(None, GOOD)
        (away / "proj").mkdir(parents=True)
        (away / "proj" / f"{CLI}.jsonl").write_text("", encoding="utf-8")
        _link(host.home / ".claude" / "projects", away)
        transcript = host.transcript(None, create=False)
    elif case == "default_project_dir":
        host.record(None, GOOD)
        away.mkdir()
        (away / f"{CLI}.jsonl").write_text("", encoding="utf-8")
        _link(host.home / ".claude" / "projects" / "proj", away)
        transcript = host.transcript(None, create=False)
    else:
        raise AssertionError(case)
    assert Path(transcript).is_file()
    return host, transcript


REDIRECT_CASES = [
    "named_records_root",
    "named_profile_dir",
    "named_desktop_dir",
    "named_record_subdir",
    "named_project_dir",
    "named_transcript_file",
    "default_records_root",
    "default_claude_dir",
    "default_projects_dir",
    "default_project_dir",
]


@pytest.mark.parametrize("command", [MERGE_CMD, REVIEW_CMD])
@pytest.mark.parametrize("case", REDIRECT_CASES)
def test_redirected_directories_denied(tmp_path: Path, command: str, case: str) -> None:
    host, transcript = _redirected_host(tmp_path, case)
    assert _denied(host.run(command, transcript))


def test_record_symlink_or_junction_leaving_root_denied(tmp_path: Path) -> None:
    host = _Host(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / f"{SESSION}.json").write_text(json.dumps(GOOD), encoding="utf-8")
    link = host.profile_root("work") / "a" / "b"  # the whole leaf folder points outside the root
    link.parent.mkdir(parents=True)
    try:
        link.symlink_to(outside, target_is_directory=True)
    except OSError:
        if os.name != "nt":
            pytest.skip("symlinks cannot be created on this platform")
        done = subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], capture_output=True, check=False)  # noqa: S603, S607
        if done.returncode != 0:
            pytest.skip("symlinks and junctions cannot be created on this platform")
    assert _denied(host.run(MERGE_CMD, host.transcript("work")))


def test_at_a10_settings_allow_only_igx_gov_merge_and_deny_powershell_merge() -> None:
    perms = json.loads(SETTINGS.read_text(encoding="utf-8"))["permissions"]
    assert "Bash(uv run python -m scripts.governance.igx_gov merge *)" in perms["allow"]
    assert not any("agent_merge" in rule for rule in perms["allow"])
    assert {"PowerShell(*igx_gov merge*)", "PowerShell(*agent_merge*)"} <= set(perms["deny"])


DENIED = [
    "git push origin HEAD:development",
    "git push origin HEAD:refs/heads/development",
    "git push origin +HEAD:development",
    "git push origin refs/heads/development",
    "git push origin development",
    "git push -u origin development",
    "git push",
    "git push origin",
    "git push origin igx/x --no-verify",
    "git push --all origin",
    "git push --mirror origin",
    "git -C ../x push origin HEAD:development",
    "git -c remote.origin.push=x push",
    "git -c alias.p=push p",
    "gh pr merge 1",
    "gh api -X PUT repos/o/r/pulls/1/merge",
    "gh api -XPUT repos/o/r/pulls/1/merge",
    "gh api --method PUT repos/o/r/pulls/1/merge",
    "gh api --method=PUT repos/o/r/pulls/1/merge",
    f"gh api -X PATCH repos/o/r/git/refs/heads/development -f sha={'a' * 40}",
    "gh api repos/o/r/merges -f base=development -f head=x",
    "gh api graphql -f query='mutation{mergePullRequest(input:{}){clientMutationId}}'",
    "curl -X PATCH https://api.github.com/repos/o/r/git/refs/heads/development",
    "Invoke-RestMethod -Method Patch https://api.github.com/repos/o/r/pulls/1",
    "iwr https://api.github.com/repos/o/r/pulls/1",
]
ALLOWED = [
    "git push origin igx/x",
    "git push -u origin igx/x:igx/x",
    "git fetch origin development",
    "git log origin/development",
    "gh api repos/o/r/pulls/1",
    "gh api graphql -f query='query{viewer{login}}'",
    "gh pr create --draft --title t --body b",
    "git push -u origin igx/x",
    "gh pr create --title t --body 'a; b & c'",
    "gh pr view 943 --json isDraft,headRefOid",
    "gh pr checks 943",
    "gh api repos/o/r/actions/runs/1/artifacts",
    "git fetch origin development && git log -1 origin/development",
    "git status 2>&1 | tail -3",
    "uv run python -m scripts.governance.igx_gov ticket",
]
# Qualification round 1 (H1, H2, M fields, M push, L module form): each bypass is denied via Bash and PowerShell.
BYPASS = [
    "echo x\ngit push origin development",
    "true & git push origin development",
    "& git push origin development",
    "FOO=1 git push origin development",
    "env A=1 git push origin HEAD:development",
    "command git push origin development",
    "time git push origin development",
    "uv run git push origin development",
    "uv run --frozen gh pr merge 1",
    "python scripts/hooks/igx_bounded.py run --name p --limit 60 -- git push origin development",
    "uv run python scripts/hooks/igx_bounded.py run --limit 60 --name p -- gh pr merge 1",
    "python -u scripts/hooks/igx_bounded.py run --name p --limit 60 -- gh pr merge 1",
    "python -m scripts.hooks.igx_bounded run --name p --limit 60 -- git push origin development",
    "uv run scripts/hooks/igx_bounded.py run --name p --limit 60 -- gh pr merge 1",
    "scripts/hooks/igx_bounded.py run --name p --limit 60 '--' gh pr merge 1",
    'python scripts/hooks/igx_bounded.py run --name p --limit 60 -- "git" push origin development',
    'bash -c "python scripts/hooks/igx_bounded.py run --name p --limit 60 -- git push origin development"',
    'python scripts/hooks/igx_bounded.py run --name p --limit 5 --dir "a -- b" -- gh pr merge 1',
    "curl https://api.github.com/repos/o/r/pulls/1/merge?x=/igx_bounded.py run -X PUT -o --",
    "bash -c 'git push origin development'",
    "sh -c 'gh pr merge 1'",
    'cmd /c "git push origin development"',
    'pwsh -c "gh pr merge 1"',
    'pwsh -Command "git push origin development"',
    "echo $(gh pr merge 1)",
    "echo `gh pr merge 1`",
    "git push origin 'unbalanced",
    'gh pr merge "1',
    "gh api -fbody=x repos/o/r/issues/1/comments",
    "gh api -Fquery=@f graphql",
    "gh api graphql -Fquery=@mutation.graphql",
    "gh api graphql --field=query=@f",
    "gh api graphql --raw-field=query=@f",
    "gh api graphql --input=body.json",
    "gh api graphql --input body.json",
    "gh api repos/o/r/pulls/1/merge --input=x.json",
    "git push origin 'refs/heads/*:refs/heads/*'",
    "git push origin '*:*'",
    "git push origin @:development",
    "git push origin +@:refs/heads/development",
    "uv run -m scripts.governance.igx_gov merge --pr 1",
    "uv run python --module=scripts.governance.igx_gov merge --pr 1",
    "uv run --module scripts.governance.agent_merge --pr 1",
]


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize("command", DENIED)
def test_at_a16_publication_denied(tmp_path: Path, command: str, tool: str) -> None:
    assert _denied(_pub(command, tmp_path, tool=tool, IGX_HOOKS="off"))


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize("command", ALLOWED)
def test_at_a16_publication_allowed(tmp_path: Path, command: str, tool: str) -> None:
    assert not _denied(_pub(command, tmp_path, tool=tool))


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize("command", BYPASS)
def test_round1_publication_bypass_denied(tmp_path: Path, command: str, tool: str) -> None:
    """Hooks off does not matter: publication checks run first and never fail open."""
    assert _denied(_pub(command, tmp_path, tool=tool, IGX_HOOKS="off"))


def test_round1_push_of_at_on_development_denied(tmp_path: Path) -> None:
    """``@`` resolves like ``HEAD``: pushing it from a development checkout targets development."""
    _git(tmp_path, "init", "-q", "-b", "development")
    for tool in ("Bash", "PowerShell"):
        assert _denied(_pub("git push origin @", tmp_path, tool=tool))
        assert _denied(_pub("git push origin HEAD", tmp_path, tool=tool))


def test_round1_guard_fails_closed_on_internal_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    guard = _load_guard()

    def boom(*_a: object, **_k: object) -> str:
        raise RuntimeError("boom")

    monkeypatch.setattr(guard, "publication_reason", boom)
    monkeypatch.setattr(guard.lib, "load_input", lambda: {"tool_name": "Bash", "tool_input": {"command": "ls"}})  # type: ignore[attr-defined]
    assert guard.main() == 2  # type: ignore[attr-defined]
    assert "denied" in capsys.readouterr().err


# --- T-IGX-152-A fix round 2 (H1-H4) ---

ROUND2_ALLOWED_BASH = [
    "git commit -m \"$(cat <<'EOF'\nfix: guarded merge of the push path\n\n"
    'Ref: governance/tickets/T-IGX-152-A.md\nEOF\n)"',
    "gh pr create --draft --title t --body \"$(cat <<'EOF'\nWe push nothing here; merge stays human.\nEOF\n)\"",
    "bash scripts/ci/merge_check.sh",
]
ROUND2_ALLOWED_ANY = [
    'cmd /c "uv run pytest tests/unit/governance/test_agent_merge_guard.py"',
    "git config --get alias.p",
]
ROUND2_DENIED_BASH = [
    "echo $(git push origin development)",
    "echo `git push origin development`",
    'echo "x $(echo y; git push origin development)"',
    'git config set alias.p "!git push origin development"',
    "git config --file .git/config alias.p '!git push origin development'",
    "git config -f .git/config alias.p '!git push origin development'",
    "git config --global --add alias.p '!git push origin development'",
    "git config --replace-all alias.p '!git push origin development'",
    "git --config-env=alias.p=EVIL p",
    "echo development | xargs git push origin",
    "bash -c 'git push origin development'",
    "bash <<'EOF'\ngit push origin development\nEOF",
]
ROUND2_DENIED_POWERSHELL = [
    'iex "git push origin development"',
    "Invoke-Expression 'git push origin development'",
    "Start-Process git -ArgumentList 'push','origin','development'",
    'pwsh -Command "git push origin development"',
    "git config set alias.p '!git push origin development'",
]


@pytest.mark.parametrize("command", ROUND2_ALLOWED_BASH)
def test_round2_substitution_heredoc_and_script_allowed(tmp_path: Path, command: str) -> None:
    assert not _denied(_pub(command, tmp_path, tool="Bash"))


@pytest.mark.parametrize("tool", ["Bash", "PowerShell"])
@pytest.mark.parametrize("command", ROUND2_ALLOWED_ANY)
def test_round2_nested_shell_parsed_not_keyword_scanned(tmp_path: Path, command: str, tool: str) -> None:
    assert not _denied(_pub(command, tmp_path, tool=tool))


@pytest.mark.parametrize("command", ROUND2_DENIED_BASH)
def test_round2_bash_bypass_denied(tmp_path: Path, command: str) -> None:
    assert _denied(_pub(command, tmp_path, tool="Bash", IGX_HOOKS="off"))


@pytest.mark.parametrize("command", ROUND2_DENIED_POWERSHELL)
def test_round2_powershell_bypass_denied(tmp_path: Path, command: str) -> None:
    assert _denied(_pub(command, tmp_path, tool="PowerShell", IGX_HOOKS="off"))


# --- T-IGX-152-A fix round 3 (R1-R6) ---

ROUND3_DENIED_BASH = [
    "cat <<'EOF' | bash\ngh pr merge 1 --merge\nEOF",
    "cat <<'EOF' | bash\ngit push origin development\nEOF",
    "cat <<EOF | sh -s\ngit push origin development\nEOF",
    "cat <<-EOF | env bash\n\tgit push origin development\nEOF",
    'echo "<<X"\ngit push origin development\nX',
    "echo '<<X'\ngit push origin development\nX",
    "echo hi # <<X\ngit push origin development\nX",
    'bash <<< "git push origin development"',
    "bash <<<'gh pr merge 1'",
    'bash -o pipefail -c "git push origin development"',
    "bash +x -c 'git push origin development'",
    "bash -eo pipefail -c 'gh pr merge 1'",
    "sh -O extglob -c 'gh pr merge 1'",
    "git diff --name-only | xargs git push origin",
    "xargs -I{} git push origin {}",
    "xargs -n1 gh pr merge",
    "GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=alias.p GIT_CONFIG_VALUE_0='!git push origin development' git p",
    "export GIT_CONFIG_KEY_0=alias.p",
    "env GIT_CONFIG_KEY_0=core.hooksPath git commit",
    "GIT_CONFIG_KEY_0=$K git p",
    "GIT_CONFIG_PARAMETERS=x git p",
    'git push origin "$(echo development)"',
    "git push origin $BRANCH",
]
ROUND3_DENIED_POWERSHELL = [
    "$env:GIT_CONFIG_COUNT=1; $env:GIT_CONFIG_KEY_0='alias.p'",
    "$env:GIT_CONFIG_KEY_0 = 'alias.p'",
    "echo `gh pr merge 1`",
    "git push origin @'\ndevelopment\n'@",
    "git push origin $b",
]
ROUND3_ALLOWED_BASH = [
    "cat > x.sh <<EOF\ngit push origin development\nEOF",
    "cat <<'EOF' > notes.md\ngh pr merge is denied\nEOF",
    "git diff --name-only | xargs grep -n merge",
    "bash -o pipefail -c 'uv run pytest -q'",
    "gh pr create --body 'never run `gh pr merge`'",
    "git push -u origin igx/t-igx-152-exec-contract",
]
ROUND3_ALLOWED_POWERSHELL = [
    "gh pr create --body 'never run `gh pr merge`'",
    "gh pr create --body @'\nnever run `gh pr merge`\n'@",
]


@pytest.mark.parametrize("command", ROUND3_DENIED_BASH)
def test_round3_bash_bypass_denied(tmp_path: Path, command: str) -> None:
    assert _denied(_pub(command, tmp_path, tool="Bash", IGX_HOOKS="off"))


@pytest.mark.parametrize("command", ROUND3_DENIED_POWERSHELL)
def test_round3_powershell_bypass_denied(tmp_path: Path, command: str) -> None:
    assert _denied(_pub(command, tmp_path, tool="PowerShell", IGX_HOOKS="off"))


@pytest.mark.parametrize("command", ROUND3_ALLOWED_BASH)
def test_round3_bash_data_allowed(tmp_path: Path, command: str) -> None:
    assert not _denied(_pub(command, tmp_path, tool="Bash"))


@pytest.mark.parametrize("command", ROUND3_ALLOWED_POWERSHELL)
def test_round3_powershell_literals_allowed(tmp_path: Path, command: str) -> None:
    assert not _denied(_pub(command, tmp_path, tool="PowerShell"))


# --- T-IGX-152-A closure fixes (F1-F3): unparseable text and env config fail closed ---

CLOSURE_DENIED = [
    ('echo "x`"' + "'" + '"; gh pr merge 1 --merge; echo "' + "'" + '"', False),
    ("echo $'\\' <<X'\ngit push origin development\nX", True),
    ("GIT_CONFIG_KEY_0+=alias.p git p", True),
    ("printf -v GIT_CONFIG_KEY_0 alias.p", True),
    ("Set-Item env:GIT_CONFIG_KEY_0 alias.p", False),
    ("export GIT_CONFIG_COUNT=1", True),
    ("$env:GIT_CONFIG_PARAMETERS = 'x'", False),
]


@pytest.mark.parametrize(("command", "posix"), CLOSURE_DENIED)
def test_closure_fail_closed(tmp_path: Path, command: str, posix: bool) -> None:
    tool = "Bash" if posix else "PowerShell"
    assert _denied(_pub(command, tmp_path, tool=tool, IGX_HOOKS="off"))


def test_t_igx_178_a_review_record_fallbacks() -> None:
    guard = _load_guard()
    assert guard._keyword_fallback("x `igx_gov review-record --pr 1")  # type: ignore[attr-defined]
    assert guard._keyword_fallback("x `review_record.py --pr 1")  # type: ignore[attr-defined]
    settings = json.loads(SETTINGS.read_text(encoding="utf-8"))
    deny = settings["permissions"]["deny"]
    assert "PowerShell(*igx_gov review-record*)" in deny and "PowerShell(*review_record*)" in deny


def _decision(payload: dict, **env: str) -> str:
    base = {k: v for k, v in os.environ.items() if k not in ("IGX_HOOKS", "IGX_GOAL_MODE", "IGX_GOAL_DIR")}
    done = subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"tool_name": "Bash", **payload}),
        capture_output=True,
        text=True,
        env={**base, **env},
        check=False,
    )
    out = json.loads(done.stdout) if done.stdout.strip() else {}
    return str(out.get("hookSpecificOutput", {}).get("permissionDecision", "allow" if done.returncode == 0 else "deny"))


@pytest.mark.parametrize(
    "command",
    [
        "python -m scripts.hooks.igx_goal resume g1",
        "uv run python -m scripts.hooks.igx_goal resume g1 --session s",
        "python scripts/hooks/igx_goal.py --shadow resume g1",
    ],
)
def test_model_issued_goal_resume_asks_like_the_stop_guard_takeover(tmp_path: Path, command: str) -> None:
    assert _decision({"tool_input": {"command": command}, "cwd": str(tmp_path)}) == "ask"
    asked = json.loads(SETTINGS.read_text(encoding="utf-8"))["permissions"]["ask"]
    assert "Bash(python scripts/hooks/igx_stop_guard.py *--takeover*)" in asked
    assert "Bash(python -m scripts.hooks.igx_goal *resume*)" in asked


def test_goal_stop_stays_allowed(tmp_path: Path) -> None:
    command = "python -m scripts.hooks.igx_goal stop g1"
    assert _decision({"tool_input": {"command": command}, "cwd": str(tmp_path)}) == "allow"


def test_goal_hook_denies_a_superseded_lease_only_when_the_mode_is_on(tmp_path: Path) -> None:
    sys.path.insert(0, str(HOOK.parent.parent.parent))
    from scripts.hooks import igx_goal as goal  # noqa: PLC0415

    gdir = tmp_path / "goals"
    rec = goal.new_record("g1", "o", "s1", [], 1.0)
    rec["lease"].update(owner="s2", epoch=2, sessions=["s1", "s2"])
    goal.save(gdir, rec)
    payload = {"tool_input": {"command": "python -m scripts.hooks.igx_bounded x"}, "cwd": str(tmp_path)}
    # Package C: the default mode is on, so the pre-goal baseline is mode off.
    baseline = _decision({**payload, "session_id": "s1"}, IGX_GOAL_DIR=str(gdir), IGX_GOAL_MODE="off")
    assert _decision({**payload, "session_id": "s1"}, IGX_GOAL_DIR=str(gdir), IGX_GOAL_MODE="shadow") == baseline
    assert _decision({**payload, "session_id": "s1"}, IGX_GOAL_DIR=str(gdir), IGX_GOAL_MODE="on") == "deny"
    assert _decision({**payload, "session_id": "s2"}, IGX_GOAL_DIR=str(gdir), IGX_GOAL_MODE="on") == baseline

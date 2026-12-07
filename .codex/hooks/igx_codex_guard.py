# © Artur Czarnecki. All rights reserved.
"""Codex-only lifecycle adapter. Stdlib only; state belongs to one Codex session.

Hook decisions are guardrails, not an OS sandbox or a shell security parser.
No Claude, Cursor, or Antigravity state is read or written.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_contract():
    path = Path(__file__).resolve().parents[2] / "scripts" / "governance" / "file_exchange_contract.py"
    spec = importlib.util.spec_from_file_location("igx_file_exchange_contract", path)
    if spec is None or spec.loader is None:
        raise ImportError("File Exchange contract is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fxc = _load_contract()
SECRET_NAMES = {".env", ".env.local", ".env.production"}
AGENTS = {"igx-researcher", "igx-architect", "igx-implementer", "igx-reviewer", "ci-investigator"}
PLAN_COMMAND = re.compile(
    r'\$(?:intergrax-codex:)?codex-igx-run-plan(?:[ \t]+("[^"\r\n]+"|\x27[^\x27\r\n]+\x27|[^\s`]+))?'
)
STEP = re.compile(r"^\s*[-*]\s+\[( |x|X)\]\s+(.*\S)\s*$", re.MULTILINE)


def coordinator_slug(name: str) -> str | None:
    """Generic name -> coordination domain slug; authorized only if coordination/<slug>/ exists (fail closed)."""
    slug = re.sub(r"[\s_]+", "-", name.strip().lower())
    root = Path(__file__).resolve().parents[2]
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", slug) or not (root / "coordination" / slug).is_dir():
        return None
    return slug


SPEC_PATH = fxc.SPEC_PATH_PATTERN
SPEC_ASSIGNMENT = re.compile(r"@?(" + SPEC_PATH + r")(?:[ \t]*\r?\n[ \t]*SPEC_COMMIT:[ \t]*([a-f0-9]{40}))?")
PUSH = re.compile(r"\bgit(?:\.exe|\.cmd)?\b[^\n;&|]*\bpush\b", re.IGNORECASE)
SHELL_DENY = (
    (r"\bgit(?:\.exe|\.cmd)?\b[^\n;&|]*\b(?:send-pack|http-push)\b", "Direct Git transport is forbidden."),
    (
        r"\bgh(?:\.exe)?\b[^\n;&|]*\bapi\b[^\n;&|]*(?:--method|-[XfF]\b|--input|--field|--raw-field)",
        "Do not use the GitHub API to bypass scoped publication.",
    ),
    (r"\bgit(?:\.exe)?\b[^\n;&|]*\breset\b[^\n;&|]*--hard\b", "Hard reset is forbidden."),
    (r"--no-verify\b|\bINTERGRAX_SKIP_", "Governance bypass is forbidden."),
    (
        r"\bgit(?:\.exe)?\b[^\n;&|]*\b(?:checkout|switch)\b",
        "Use the approved worktree procedure; do not switch the shared checkout.",
    ),
    (
        r"\bgh(?:\.exe)?\b[^\n;&|]*\b(?:pr|repo)\b[^\n;&|]*\b(?:create|new|merge|edit|delete)\b",
        "Remote delivery/settings remain a human action under the shared core.",
    ),
)


def project_root(data: dict[str, Any]) -> Path:
    here = Path(str(data.get("cwd") or Path.cwd())).resolve()
    return next((p for p in (here, *here.parents) if (p / ".git").exists()), Path(__file__).resolve().parents[2])


def state_path(root: Path, session: str) -> Path:
    key = hashlib.sha256(session.encode("utf-8")).hexdigest()[:32]
    return root / ".tmp" / "session" / "codex" / key / "plan.json"


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    state = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(state, dict):
        raise ValueError("Invalid Codex plan state")
    return state


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".new")
    temporary.write_text(json.dumps(state), encoding="utf-8")
    temporary.replace(path)


def deny(reason: str) -> dict[str, Any]:
    return {
        "hookSpecificOutput": {
            "hookEventName": "PreToolUse",
            "permissionDecision": "deny",
            "permissionDecisionReason": reason,
        }
    }


def context(event: str, message: str) -> dict[str, Any]:
    return {"hookSpecificOutput": {"hookEventName": event, "additionalContext": message}}


def secret_path(raw: str) -> bool:
    return raw.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1].lower() in SECRET_NAMES


def _git(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
        encoding="utf-8",
        errors="strict",
        timeout=10,
    )
    if result.returncode:
        raise ValueError(f"Git preflight failed: {' '.join(args[:2])}")
    return result.stdout.strip()


def _common_dir(root: Path) -> Path:
    return Path(_git(root, "rev-parse", "--path-format=absolute", "--git-common-dir")).resolve()


def assignment_path(root: Path, session: str) -> Path:
    try:
        common = _common_dir(root)
        owner = common.parent if common.name == ".git" else root
    except (OSError, ValueError, subprocess.SubprocessError):
        owner = root
    return state_path(owner, session).with_name("assignment.json")


def assigned_role(data: dict[str, Any], root: Path) -> dict[str, Any]:
    session = str(data.get("session_id") or "")
    return load_state(assignment_path(root, session)) if session else {}


def assignment_prompt(data: dict[str, Any], root: Path) -> dict[str, Any]:
    session = str(data.get("session_id") or "")
    if not session:
        return {}
    path = assignment_path(root, session)
    prompt = str(data.get("prompt") or "").strip()
    match = SPEC_ASSIGNMENT.fullmatch(prompt)
    if match:
        save_state(path, {"role": "executor", "spec": match[1], "commit": match[2]})
        return context(
            "UserPromptSubmit",
            f"Assigned File Exchange Executor: {match[1]}. "
            "Follow .codex/AGENTS.md and the pinned SPEC; verify authority before edits.",
        )
    roadmaps = re.search(
        r"^(?:Przypisane roadmapy|Przypisane domeny|Assigned roadmaps|Assigned domains):[ \t]*(.+)$",
        prompt,
        re.I | re.M,
    )
    if (
        roadmaps
        and re.search(r"Architect\s*/\s*Coordinator", prompt, re.I)
        and "coordination/ARCHITECT_COORDINATOR_INSTRUCTIONS.md" in prompt
    ):
        names = [name.strip().lower() for name in re.split(r"[,;]", roadmaps[1])]
        slugs = [coordinator_slug(name) for name in names]
        if names and all(slugs):
            save_state(path, {"role": "coordinator", "roadmaps": sorted(set(slugs))})
            return context("UserPromptSubmit", "Assigned File Exchange Coordinator; only assigned SPEC writes.")
    prior = load_state(path)
    if prior and prompt.lower().rstrip(".") in {"continue", "resume", "kontynuuj", "wznów", "kontynuuj realizację"}:
        return context("UserPromptSubmit", "Continue the existing File Exchange assignment, within its scope.")
    if prior.get("role") == "coordinator":
        report_path = prompt.removeprefix("@")
        if (
            report_path.endswith("/REPORT.md")
            and re.fullmatch(SPEC_PATH, report_path.removesuffix("REPORT.md") + "SPEC.md")
            and report_path.split("/")[1] in prior["roadmaps"]
        ):
            return context("UserPromptSubmit", "Review the assigned report and continue the coordinator workflow.")
    path.unlink(missing_ok=True)
    return {}


def _field(spec: str, prefix: str) -> str:
    """Optional shared-contract field: absent gives empty, duplicated fails closed."""
    name = prefix.removeprefix("- ").removesuffix(":")
    if not re.search(r"^-\s+" + re.escape(name) + ":", spec, re.M):
        return ""
    return fxc.field(spec, name)


def _product_scope(spec: str) -> tuple[set[str], str]:
    authority = _field(spec, "- Ticket, approved plan digest, decisions and publication authority:")
    mode = _field(spec, "- Publication mode:")
    if mode and (mode not in fxc.PUBLICATION_MODES or mode in fxc.PRODUCT_WRITING_MODES - {"DIRECT_DEVELOPMENT"}):
        raise ValueError("No authorized Codex direct-development product route")
    if mode == "REPORT_ONLY" or re.search(r"\breport[-_ ]only\b|\bno[-_ ]product[-_ ]change\b", authority, re.I):
        return set(), ""
    if mode != "DIRECT_DEVELOPMENT" and "DIRECT_DEVELOPMENT" not in authority:
        raise ValueError("SPEC does not identify an eligible direct-development route")
    if "AUTHORIZED_INTEGRATION" in authority:
        raise ValueError("Ambiguous integration authority; resolve through the Coordinator")
    raw = _field(spec, "- Product write paths:")
    if not raw:
        raw = _field(spec, "- Exact authorized write set and workspace:").split(". ", 1)[0]
    paths = set()
    for part in raw.split(";"):
        match = re.fullmatch(
            r"\s*[\x60]?((?:intergrax|agents|applications|tests|docs)/[A-Za-z0-9_./-]+)"
            r"[\x60]?(?: \([^()\n]*\))?\s*",
            part,
        )
        if not match or ".." in match[1].split("/") or secret_path(match[1]):
            raise ValueError("SPEC product write set is not an explicit eligible file list")
        paths.add(match[1])
    ticket = re.search(r"governance/tickets/T-IGX-[0-9]{3}-[A-Z]\.md", authority)
    if not ticket or not paths:
        raise ValueError("SPEC lacks an explicit approved ticket or product write set")
    return paths, ticket[0]


def _publication_helper():
    path = Path(__file__).resolve().parents[2] / "scripts/hooks/cursor_development_push.py"
    spec = importlib.util.spec_from_file_location("igx_coordination_publication", path)
    if spec is None or spec.loader is None:
        raise ValueError("Existing publication preflight is unavailable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _publication_error(data: dict[str, Any], root: Path, args: dict[str, Any], command: str) -> str | None:
    assignment = assigned_role(data, root)
    if not assignment or data.get("subagent_id") or data.get("agent_type") in AGENTS:
        return "Push requires the explicitly assigned top-level File Exchange role."
    if command not in {"git push origin development", "git push origin HEAD:development"}:
        return "Use a standalone authorized Git push with the actual shell workdir; no options or chaining."
    if any(key.startswith("INTERGRAX_SKIP_") and value for key, value in os.environ.items()):
        return "Governance skip variables are forbidden for File Exchange publication."
    if os.environ.get("IGX_CURSOR_PUSH_PRECHECK_SKIP", "").strip().lower() in {"1", "true", "yes", "on"}:
        return "File Exchange publication cannot skip preflight."
    try:
        checkout = Path(str(args.get("workdir") or root)).resolve()
        checkout = Path(_git(checkout, "rev-parse", "--show-toplevel")).resolve()
        if _common_dir(checkout) != _common_dir(root):
            return "Publication checkout is outside the assigned repository."
        helper = _publication_helper()
        if assignment["role"] == "coordinator":
            if command != "git push origin HEAD:development":
                return "Coordinator must use the single-artifact coordination route."
            return helper.validate_coordination_push(
                checkout, artifact="SPEC", allowed_roadmaps=set(assignment["roadmaps"])
            )
        if assignment["role"] != "executor":
            return "Unknown assignment role."
        path = str(assignment["spec"])
        if not re.fullmatch(SPEC_PATH, path):
            return "Invalid assigned SPEC path."
        if command == "git push origin HEAD:development":
            return helper.validate_coordination_push(
                checkout,
                expected_path=path.removesuffix("SPEC.md") + "REPORT.md",
                spec_commit=assignment.get("commit"),
            )
        if _git(checkout, "symbolic-ref", "HEAD") != "refs/heads/development":
            return "Product publication requires the authorized development checkout."
        hook_problem = helper.hooks_error(checkout)
        if hook_problem:
            return hook_problem
        if _git(checkout, "status", "--porcelain"):
            return "Publication checkout must be clean; do not stash or alter another writer's changes."
        _git(checkout, "merge-base", "--is-ancestor", "origin/development", "HEAD")
        history = _git(checkout, "log", "--format=%H", "origin/development", "--", path).splitlines()
        if len(history) != 1 or assignment.get("commit") not in (None, history[0]):
            return "SPEC publication identity is missing, changed or mismatched."
        spec = _git(checkout, "show", f"{history[0]}:{path}")
        allowed, ticket = _product_scope(spec)
        base = _git(checkout, "rev-parse", "origin/development")
        scope = helper.range_error(checkout, base, _git(checkout, "rev-parse", "HEAD"), "PRODUCT")
        if scope:
            return scope
        outgoing = "origin/development..HEAD"
        commits = _git(checkout, "rev-list", outgoing).splitlines()
        if not allowed or not commits or _git(checkout, "rev-list", "--merges", outgoing):
            return "Product publication requires a nonempty authorized linear product range."
        if not re.search(r"^Approved:", _git(checkout, "show", f"origin/development:{ticket}"), re.M):
            return "Assigned product ticket lacks a recorded approval."
        for sha in commits:
            files = set(
                _git(checkout, "diff-tree", "--no-commit-id", "--name-only", "--no-renames", "-r", "-z", sha)
                .rstrip("\0")
                .split("\0")
            )
            if not files or not files <= allowed:
                return "Outgoing commits exceed the assigned product scope or mix product and report."
            refs = re.findall(r"^Ref: (.+)$", _git(checkout, "show", "-s", "--format=%B", sha), re.M)
            if refs != [ticket]:
                return "Every product commit must carry the assigned canonical ticket Ref."
        return helper.validate_development_push(checkout)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        return f"File Exchange publication preflight blocked: {exc}"


def pre_tool(data: dict[str, Any], root: Path) -> dict[str, Any]:
    name = str(data.get("tool_name") or "").rsplit(".", 1)[-1]
    args = data.get("tool_input") or {}
    if not isinstance(args, dict):
        return deny("Invalid tool arguments; correct the call before retrying.")
    if name in {"spawn_agent", "Agent"}:
        if assigned_role(data, root).get("role") == "executor":
            return deny("Assigned Executor is the sole product writer; use the authorized fresh verifier process.")
        agent = str(args.get("agent_type") or args.get("subagent_type") or "")
        if agent not in AGENTS:
            return deny("Use a registered Intergrax Codex profile and the operator-authorized delegation scope.")
    if name in {"Read", "read_file"} or name.endswith("__read_file"):
        if secret_path(str(args.get("file_path") or args.get("path") or "")):
            return deny("Reading secret .env files is forbidden by project policy.")
    if name in {"apply_patch", "Edit", "Write"}:
        patch = str(args.get("command") or args.get("patch") or args.get("input") or "")
        paths = re.findall(r"^\*\*\* (?:Add File|Update File|Delete File|Move to): (.+)$", patch, re.MULTILINE)
        paths.append(str(args.get("file_path") or args.get("path") or ""))
        if any(secret_path(path) for path in paths):
            return deny("Secret environment files are outside the Codex edit scope.")
    if name in {"Bash", "exec_command", "shell", "shell_command"}:
        command = str(args.get("command") or args.get("cmd") or "")
        command = re.sub(r"(?:\x60|\\)\r?\n", " ", command).strip()
        if PUSH.search(command):
            reason = _publication_error(data, root, args, command)
            if reason:
                return deny(reason)
        if re.search(r"\bgit(?:\.exe|\.cmd)?\b[^\n;&|]*\bstash\b", command, re.I) and assigned_role(data, root):
            return deny("File Exchange forbids stash-based workspace cleanup.")
        for pattern, reason in SHELL_DENY:
            if re.search(pattern, command, re.IGNORECASE):
                return deny(reason)
        if re.search(r"(?<![\w.])\.env(?:\.local|\.production)?(?![\w.])", command, re.IGNORECASE):
            return deny("Do not access secret environment files through the shell.")
        # Reuse the existing pure dump check without invoking another harness's hook.
        path = root / "scripts" / "hooks" / "igx_bash_guard.py"
        if path.is_file():
            spec = importlib.util.spec_from_file_location("igx_codex_dump_check", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            # PowerShell bounded Get-Content reads are the Codex equivalent of Read ranges.
            for statement in re.split(r"[;\r\n]|&&|\|\|", command):
                bound = re.search(r"(?i)(?<!\w)(?:-TotalCount|-Head|-First|-Last|-Tail)\s+(\d+)", statement)
                bounded = bound is not None and 0 < int(bound.group(1)) <= 600
                reason = "" if bounded else module.check(statement, str(args.get("workdir") or root), posix=False)
                if reason:
                    return deny(reason)
    return {}


def plan_prompt(data: dict[str, Any], root: Path, path: Path) -> dict[str, Any]:
    match = PLAN_COMMAND.search(str(data.get("prompt") or ""))
    if not match:
        return {}
    argument = (match.group(1) or "").strip("\"'")
    if argument == "stop":
        path.unlink(missing_ok=True)
        return context("UserPromptSubmit", "Codex plan execution stopped for this session.")
    if argument == "status":
        return context("UserPromptSubmit", f"Codex plan state: {json.dumps(load_state(path))}")
    if not argument:
        return context(
            "UserPromptSubmit", "Use $intergrax-codex:codex-igx-run-plan <approved-plan.md>, stop, or status."
        )
    plan = Path(argument)
    plan = (root / plan).resolve() if not plan.is_absolute() else plan.resolve()
    if not plan.is_relative_to(root):
        return context("UserPromptSubmit", "Plan not activated: select an approved plan inside this worktree.")
    steps = STEP.findall(plan.read_text(encoding="utf-8"))
    if not any(flag == " " for flag, _ in steps):
        return context("UserPromptSubmit", "Plan not activated: no open checklist steps.")
    save_state(path, {"plan": str(plan.relative_to(root)), "stalls": 0})
    return context("UserPromptSubmit", f"Codex plan activated for this session: {plan.relative_to(root)}")


def stop(data: dict[str, Any], root: Path, path: Path) -> dict[str, Any]:
    state = load_state(path)
    if not state or state.get("paused"):
        return {}
    plan = (root / state["plan"]).resolve()
    if not plan.is_relative_to(root):
        raise ValueError("Active plan escaped the worktree")
    text = plan.read_text(encoding="utf-8")
    steps = STEP.findall(text)
    if not steps:
        raise ValueError("Active plan no longer has a checklist")
    remaining = [title for flag, title in steps if flag == " "]
    if not remaining:
        path.unlink(missing_ok=True)
        return {}
    message = str(data.get("last_assistant_message") or "")
    if re.search(r"(?m)^\s*(?:[>#*_-]\s*)*ESCALATION:", message):
        return {}
    fingerprint = hashlib.sha256(json.dumps(steps).encode()).hexdigest()
    # Codex may continue within the same turn_id. Count every Stop invocation;
    # treating the turn id as a unique delivery id would defeat the stall cap.
    stalls = int(state.get("stalls", 0)) + 1 if state.get("fingerprint") == fingerprint else 1
    response = (
        {"systemMessage": "Codex plan stalled after three stops without checklist progress; inspect before resuming."}
        if stalls >= 3
        else {"decision": "block", "reason": f"Continue the approved plan. Next open step: {remaining[0]}"}
    )
    state.update(fingerprint=fingerprint, stalls=stalls)
    save_state(path, state)
    return response


def handle(data: dict[str, Any]) -> dict[str, Any]:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return {}
    root = project_root(data)
    event = str(data.get("hook_event_name") or "")
    if event == "PreToolUse":
        return pre_tool(data, root)
    if event == "SubagentStart":
        return context(
            event, "Follow .codex/AGENTS.md and your typed profile. Never spawn workers or declare G6/IIAC PASS."
        )
    session = str(data.get("session_id") or "")
    if not session:
        return {"systemMessage": "Codex session id unavailable; session-owned plan enforcement is inactive."}
    path = state_path(root, session)
    if event == "UserPromptSubmit":
        assignment = assignment_prompt(data, root)
        return assignment or plan_prompt(data, root, path)
    if event == "Stop":
        return stop(data, root, path)
    if event == "Interrupt":
        assignment_path(root, session).unlink(missing_ok=True)
        if path.is_file():
            state = load_state(path)
            state["paused"] = True
            save_state(path, state)
    return {}


def main() -> int:
    event = ""
    try:
        data = json.load(sys.stdin)
        if not isinstance(data, dict):
            raise ValueError("Hook input must be an object")
        event = str(data.get("hook_event_name") or "")
        response = handle(data)
    except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
        message = (
            f"Codex guard could not validate {event or 'event'} ({type(exc).__name__}); "
            "inspect setup before continuing."
        )
        response = deny(message) if event == "PreToolUse" else {"systemMessage": message}
    print(json.dumps(response))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

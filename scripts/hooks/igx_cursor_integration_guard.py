#!/usr/bin/env python3
"""Cursor-only pre-shell gate for git/gh commands.

Allows a guarded ``git push origin development`` from branch ``development`` when
``cursor_development_push`` preflight passes. Denies force push, other refs,
destructive git operations, disallowed ``git worktree add`` destinations, and direct ``gh``
remote mutations. Does not bypass Git pre-push hooks or GitHub branch protection.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import sys
from pathlib import Path

_PUSH_MOD = Path(__file__).resolve().parent / "cursor_development_push.py"
_spec = importlib.util.spec_from_file_location("cursor_development_push", _PUSH_MOD)
assert _spec and _spec.loader
_push = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_push)
push_target_is_allowed_development = _push.push_target_is_allowed_development
validate_development_push = _push.validate_development_push
validate_coordination_push = _push.validate_coordination_push
artifact_kind = _push.artifact_kind

_LAYOUT = Path(__file__).resolve().parent.parent / "cursor" / "igx_worktree_layout.py"
_layout_spec = importlib.util.spec_from_file_location("igx_worktree_layout", _LAYOUT)
assert _layout_spec and _layout_spec.loader
_layout = importlib.util.module_from_spec(_layout_spec)
_layout_spec.loader.exec_module(_layout)
worktree_add_denial = _layout.worktree_add_denial

_VALUE = r"""(?:"[^"]*"|'[^']*'|[^\s;&|"'-][^\s;&|]*)"""
_OPTS = rf"(?:\s+-[^\s;&|]*(?:\s+{_VALUE})?)*"
_GIT = rf"""\b(?i:git(?:\.exe|\.cmd)?)["']?{_OPTS}"""
_GH = rf"""\b(?i:gh(?:\.exe)?)["']?{_OPTS}"""
_SEG = r"[^;&|\n]*"


def _sub(names: str) -> str:
    return rf"""\s+["']?(?i:{names})\b["']?"""


_FORCE = r"\s(?:--force\b|-[A-Za-z]*f)"
_PUSH_CMD = re.compile(_GIT + _sub("push"))
_OWN_BRANCH_PUSH = re.compile(r"(?:-u|--set-upstream)?\s*origin\s+([A-Za-z0-9][A-Za-z0-9._/-]*)")
_PROTECTED_BRANCHES = frozenset({"development", "main", "master", "head"})
_PUSH_FORCE = re.compile(r"(?i)(?:^|\s)(?:\+|--force\b|--force-with-lease\b)")

BANNED = (
    re.compile(_GIT + _sub("send-pack|http-push")),
    re.compile(_GIT + _sub("subtree") + _SEG + r"\spush\b"),
    re.compile(_GIT + _sub("reset") + _SEG + r"\s--hard\b"),
    re.compile(_GIT + _sub("branch") + rf"(?={_SEG}\s-[A-Za-z]*D)"),
    re.compile(_GIT + _sub("branch") + rf"(?={_SEG}\s(?:--delete\b|-[A-Za-z]*d))(?={_SEG}{_FORCE})"),
    re.compile(_GIT + _sub("worktree") + r"\s+(?i:remove)\b" + rf"(?={_SEG}{_FORCE})"),
    re.compile(_GIT + _sub("update-ref") + rf"(?={_SEG}\s(?:-d\b|--delete\b))"),
    re.compile(_GH + _sub("pr") + _OPTS + _sub("merge")),
    re.compile(_GH + _sub("api") + rf"""(?={_SEG}(?:\s-X\s*|\s--method(?:\s+|=))["']?(?i:POST|PUT|PATCH|DELETE)\b)"""),
)

# Anywhere in the command, so wrappers, env prefixes and ``bash -c`` do not hide it (a mere mention is blocked too).
_OPERATOR_ONLY = re.compile(
    r"igx_gov(?:[./\\](?:cli|__main__)(?:\.py)?)?\s+(?:-\S+\s+)*authorize\b|ssh-keygen(?:\.exe)?\s(?:\S+\s+)*?-Y\s*sign\b",
    re.IGNORECASE,
)
_GH_API_TAIL = re.compile(_GH + _sub("api") + rf"({_SEG})")
_FIELD = re.compile(r"\s(?:-[fF]|--field\b|--raw-field\b|--input\b)")
_EXPLICIT_READ = re.compile(r"""(?:\s-X\s*|\s--method(?:\s+|=))["']?(?i:GET|HEAD)\b""")
# A direct development push accepts no Git global overrides except a single -C.
# This excludes -c, --git-dir and --work-tree, which could change the checked repository.
_DIRECT_PUSH_PREFIX = re.compile(rf"""(?i:git(?:\.exe|\.cmd)?)["']?(?:\s+-C\s+({_VALUE}))?\s+["']?push["']?\s*$""")


_GH_PR_CREATE = re.compile(_GH + _sub("pr") + _OPTS + _sub("create|new") + rf"({_SEG})")
_PROTECTED_PR_BASE = re.compile(r"""(?:^|\s)(?:--base(?:\s+|=)|-B\s*=?\s*)["']?(?i:main|master)["']?(?=\s|$)""")


def _gh_pr_create_protected_base(cmd: str) -> bool:
    """``gh pr create`` targeting main or master (development and feature bases stay allowed)."""
    return any(_PROTECTED_PR_BASE.search(m.group(1)) for m in _GH_PR_CREATE.finditer(cmd))


def _gh_api_implicit_post(cmd: str) -> bool:
    for match in _GH_API_TAIL.finditer(cmd):
        tail = match.group(1)
        if not _FIELD.search(tail) or _EXPLICIT_READ.search(tail):
            continue
        is_graphql = re.match(r"""\s*["']?graphql\b""", tail) is not None
        if is_graphql and not re.search(r"(?i)\bmutation\b|--input\b|=@", tail):
            continue
        return True
    return False


def _normalize(cmd: str) -> str:
    return re.sub(r"(?:`|\\)\r?\n", " ", cmd)


def _strip_quotes(value: str) -> str:
    text = value.strip()
    if (text.startswith('"') and text.endswith('"')) or (text.startswith("'") and text.endswith("'")):
        return text[1:-1]
    return text


def _repo_root(prefix: str, cwd: Path) -> Path | None:
    match = _DIRECT_PUSH_PREFIX.fullmatch(prefix)
    if match is None:
        return None
    if match.group(1):
        path = Path(_strip_quotes(match.group(1)))
        return path if path.is_absolute() else cwd / path
    return cwd


def own_branch_push_target(push_tail: str) -> str | None:
    """Return the branch of ``[-u] origin <own-branch>``; never development, main or an option or ref form."""
    match = _OWN_BRANCH_PUSH.fullmatch(push_tail.strip())
    if match is None:
        return None
    branch = match.group(1)
    if branch.lower() in _PROTECTED_BRANCHES or branch.startswith("refs/") or ".." in branch:
        return None
    return branch


def _push_denial(cmd: str, cwd: Path) -> dict[str, str] | None:
    if os.environ.get("IGX_HOOKS", "").strip().lower() == "off":
        return None
    segments = re.split(r"[;&|\n]", cmd)
    for segment in segments:
        piece = segment.strip()
        if not piece:
            continue
        match = _PUSH_CMD.search(piece)
        if not match:
            continue
        tail = piece[match.end() :].strip()
        if _PUSH_FORCE.search(tail):
            return {
                "permission": "deny",
                "user_message": "Force push is not allowed. Publish only a fast-forward to origin/development.",
            }
        if own_branch_push_target(tail) is not None:
            # Core Delivery: own-branch publication, explicit refspec, never force. Same single-command rule.
            if (
                len([part for part in segments if part.strip()]) != 1
                or _repo_root(piece[match.start() : match.end()], cwd) is None
            ):
                return {
                    "permission": "deny",
                    "user_message": "Run the own-branch push as one standalone command "
                    "(git [-C <checkout>] push -u origin <branch>).",
                }
            continue
        if not push_target_is_allowed_development(tail):
            return {
                "permission": "deny",
                "user_message": (
                    "Allowed: non-force `git push -u origin <own-branch>` (never development or main), and "
                    "`git push origin development` (or HEAD:refs/heads/development) from branch development; "
                    "HEAD:development is reserved for guarded report-only publication."
                ),
            }
        # Do not guess the execution directory of a compound shell command.
        # A standalone git -C <checkout> push is deterministic and works from any session.
        if len([part for part in segments if part.strip()]) != 1:
            return {
                "permission": "deny",
                "user_message": (
                    "Run the authorized development push as one standalone command: "
                    "git -C <checkout> push origin development."
                ),
            }
        root = _repo_root(piece[match.start() : match.end()], cwd)
        if root is None:
            return {
                "permission": "deny",
                "user_message": "Unsupported Git global options; use git -C <checkout> push origin development.",
            }
        # The short HEAD refspec is reserved for one new SPEC or REPORT artifact; the range is
        # classified by artifact type from the real diff, never assumed to be a REPORT.
        if tail.split() == ["origin", "HEAD:development"]:
            kind = artifact_kind(root)
            if kind is None:
                return {
                    "permission": "deny",
                    "user_message": "HEAD:development accepts only a single SPEC or REPORT artifact range.",
                }
            reason = validate_coordination_push(root, artifact=kind)
        else:
            reason = validate_development_push(root)
        if reason:
            return {"permission": "deny", "user_message": reason}
    return None


def decide(value: object) -> dict[str, str]:
    if not isinstance(value, dict) or not isinstance(value.get("command"), str):
        return {"permission": "deny", "user_message": "Cursor integration hook received invalid shell payload."}
    cmd = _normalize(value["command"])
    if _OPERATOR_ONLY.search(re.sub(r"[\"'`]", "", cmd)):
        return {
            "permission": "deny",
            "user_message": (
                "igx_gov authorize and ssh-keygen -Y sign are the Operator's own action; run it in your own "
                "terminal, an agent session never signs a merge authorization."
            ),
        }
    raw_cwd = value.get("cwd")
    cwd = Path(raw_cwd) if isinstance(raw_cwd, str) and raw_cwd else Path.cwd()
    push_block = _push_denial(cmd, cwd)
    if push_block:
        return push_block
    wt_block = worktree_add_denial(cmd, cwd)
    if wt_block:
        return {"permission": "deny", "user_message": wt_block}
    if (
        any(pattern.search(cmd) for pattern in BANNED)
        or _gh_api_implicit_post(cmd)
        or _gh_pr_create_protected_base(cmd)
    ):
        return {
            "permission": "deny",
            "user_message": "Command blocked by Cursor shell guard (destructive git or direct gh mutation).",
        }
    return {"permission": "allow"}


def main() -> int:
    try:
        value = json.loads(sys.stdin.read() or "{}")
    except ValueError:
        value = None
    print(json.dumps(decide(value)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# © Artur Czarnecki. All rights reserved.
"""SessionStart hook (``compact`` / ``resume``): point the agent at its task checkpoint (T-IGX-103-A).

After auto-compaction the conversation keeps a summary, not the exact state of the task. When a
checkpoint exists, this hook adds ONE line of context naming it, so the agent reads the checkpoint
instead of re-deriving the state from the repository. Adapted from the Motiva OS compact pointer.

Guarantees (each one has a test):

* it injects a **pointer only**, never the file content;
* the path is always inside ``<repo>/.tmp/checkpoints/`` (names are reduced to safe file names, so
  ``..`` or a separator cannot escape the directory);
* it never fails the session: every error ends in exit code 0 with no output;
* ``IGX_TOKEN_HOOKS=0`` switches it off;
* it reads ``.git/HEAD`` directly (no subprocess);
* lookup order: the session-id file (several orchestrators share ``development``), the exact
  branch-derived name, the branch with separators written as ``-``, then the single file naming the
  ticket key of the branch (``t-igx-103``). Ambiguity names nothing: a wrong checkpoint is worse
  than none.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

CHECKPOINT_DIR = Path(".tmp") / "checkpoints"
ACTIVE_PLAN = Path(".tmp") / "session" / "autonomy" / "active-plan"  # the stop guard's durable goal record
PLAN_STATE = Path(".tmp") / "session" / "autonomy" / "stop-state.json"  # holds the plan owner
SPEC_LINE = re.compile(r"^\s*Specification:\s*`?([^`\s]+)`?\s*$")
SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")
TASK_KEY = re.compile(r"(?<![a-z0-9])t-igx-(\d+)", re.IGNORECASE)
MAX_DEPTH = 12
SOURCES = (None, "compact", "resume")


def hooks_disabled() -> bool:
    return os.environ.get("IGX_TOKEN_HOOKS", "").strip() == "0"


def find_repo_root(start: Path) -> Path | None:
    """Return the nearest ancestor of ``start`` that holds a ``.git`` entry."""
    current = start.resolve()
    for candidate in [current, *list(current.parents)[:MAX_DEPTH]]:
        if (candidate / ".git").exists():
            return candidate
    return None


def current_branch(root: Path) -> str | None:
    """Read the branch from ``HEAD`` (handles linked worktrees, where ``.git`` is a file)."""
    git = root / ".git"
    try:
        if git.is_file():
            first = git.read_text(encoding="utf-8").strip()
            if not first.startswith("gitdir:"):
                return None
            git = (root / first.removeprefix("gitdir:").strip()).resolve()
        head = (git / "HEAD").read_text(encoding="utf-8").strip()
    except OSError:
        return None
    prefix = "ref: refs/heads/"
    return head.removeprefix(prefix) if head.startswith(prefix) else None


def safe_name(value: str) -> str:
    """Reduce a branch or session id to a single safe file name; never empty, never a dot path."""
    name = SAFE_NAME.sub("_", value).strip("._")
    return f"{name or 'unnamed'}.md"


def task_key(name: str) -> str | None:
    """The ticket key (``t-igx-103``) named in a branch or file name, lower case."""
    match = TASK_KEY.search(name)
    return f"t-igx-{int(match.group(1))}" if match else None


def _inside(directory: Path, name: str) -> Path | None:
    candidate = (directory / name).resolve()
    return candidate if candidate.parent == directory and candidate.is_file() else None


def find_checkpoint(directory: Path, branch: str | None, session_id: str = "") -> Path | None:
    """The checkpoint inside ``directory``, or ``None`` when absent or ambiguous."""
    if not directory.is_dir():
        return None
    names = []
    if session_id:
        names.append(safe_name(session_id))
    if branch:
        names.append(safe_name(branch))
        names.append(SAFE_NAME.sub("-", branch.replace("_", "-")).strip(".-") + ".md")
    for name in names:
        found = _inside(directory, name)
        if found is not None:
            return found
    key = task_key(branch or "")
    if key is None:
        return None
    matches = [
        path for path in directory.iterdir() if path.suffix == ".md" and path.is_file() and task_key(path.stem) == key
    ]
    return matches[0].resolve() if len(matches) == 1 else None


def plan_pointer(root: Path, session_id: str = "") -> str | None:
    """Name the active plan and its delivery specification, only to the session that owns the plan.

    An unbound plan is nobody's and another session's plan is not this one's (stop guard ownership), so
    neither is pointed at.
    """
    try:
        owner = str(json.loads((root / PLAN_STATE).read_text(encoding="utf-8")).get("owner") or "")
    except (OSError, ValueError, AttributeError):
        owner = ""
    if not session_id or owner != session_id:
        return None
    try:
        raw = (root / ACTIVE_PLAN).read_text(encoding="utf-8").strip().splitlines()
        plan = Path(raw[0].strip()) if raw and raw[0].strip() else None
        if plan is None:
            return None
        plan = plan if plan.is_absolute() else root / plan
        head = plan.read_text(encoding="utf-8-sig").splitlines()[:5]
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    spec = next((m.group(1) for m in map(SPEC_LINE.match, head) if m), "")
    try:
        shown = plan.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        shown = plan.as_posix()
    if not spec:
        return f"Active plan: `{shown}`. Continue its next open step."
    return (
        f"Active plan: `{shown}`, derived from delivery specification `{spec}`. Continue that specification; "
        "do not select another document (core, Delivery specifications)."
    )


def pointer_for(cwd: Path, session_id: str = "") -> str | None:
    """The context line for ``cwd``, or ``None`` when there is nothing to point at."""
    root = find_repo_root(cwd)
    if root is None:
        return None
    branch = current_branch(root)
    directory = (root / CHECKPOINT_DIR).resolve()
    target = find_checkpoint(directory, branch, session_id)
    lines = [plan_pointer(root, session_id)]
    if target is not None and target.parent == directory:
        relative = target.relative_to(root.resolve()).as_posix()
        lines.append(
            f"Task checkpoint: `{relative}`. Read it before continuing (state, SHA, open issues, "
            "next step) instead of re-deriving the state from the repository."
        )
    found = [line for line in lines if line]
    return " ".join(found) if found else None


RESUMED = (
    "Session resumed after a restart: background commands and sub-agents started before it no longer run and will "
    "send no notification (unless listed below as running). Do not wait for them. Use finished results as they are; "
    "rerun only what has no result."
)
COMPACTED = (
    "Context was compacted, nothing was restarted: background commands and sub-agents started earlier still run "
    "and will notify. Do not start them again and do not wait in a loop."
)


def task_state_for(cwd: Path, source: str) -> str | None:
    """What happened to background work, by event: a restart ended it, a compaction did not; plus recorded states."""
    try:
        import igx_bounded
    except ImportError:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import igx_bounded
    if source not in ("resume", "compact"):
        return None
    directory = (find_repo_root(cwd) or cwd) / igx_bounded.TASK_DIR
    if source == "resume":
        found = igx_bounded.records(directory)  # a record left running by a dead wrapper becomes cancelled
    else:
        found = igx_bounded.snapshot(directory)  # read only: the wrappers still run
    found = sorted(found, key=lambda record: str(record.get("started") or ""), reverse=True)[:20]
    states = "; ".join(igx_bounded.line_for(record) for record in found)
    head = RESUMED if source == "resume" else COMPACTED
    return f"{head} Recorded tasks: {states}." if states else head


def handle(payload: dict[str, object]) -> dict[str, object] | None:
    """Build the hook output for a SessionStart payload; ``None`` means print nothing."""
    if hooks_disabled() or payload.get("source") not in SOURCES:
        return None
    cwd = payload.get("cwd")
    line = pointer_for(Path(str(cwd)) if cwd else Path.cwd(), str(payload.get("session_id") or ""))
    if line is None:
        return None
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": line}}


def with_task_state(payload: dict[str, object]) -> dict[str, object] | None:
    """The checkpoint pointer plus, on ``resume`` and ``compact``, what that event did to background work."""
    output = handle(payload)
    if hooks_disabled():
        return output
    cwd = payload.get("cwd")
    try:
        state = task_state_for(Path(str(cwd)) if cwd else Path.cwd(), str(payload.get("source")))
    except Exception:  # the task line is an extra: its failure must not cost the checkpoint pointer
        return output
    if state is None:
        return output
    pointer = output["hookSpecificOutput"]["additionalContext"] if output else ""  # type: ignore[index]
    line = f"{pointer} {state}".strip()
    return {"hookSpecificOutput": {"hookEventName": "SessionStart", "additionalContext": line}}


def main() -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        output = with_task_state(payload if isinstance(payload, dict) else {})
        if output is not None:
            sys.stdout.write(json.dumps(output))
    except Exception:  # a context helper must never break a session
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# © Artur Czarnecki. All rights reserved.
"""Operator mandate contract (T-IGX-177-A): the single shared interpretation of ``governance/mandates/M-<NNN>.yaml``.

A mandate is an authorization record: approved product requirements, a product scope, the repository paths and the
operations an agent may use for routine packages inside it, a budget reference and a validity window. It never
carries orchestration (sessions, roles, process steps).

A ticket under a mandate carries exactly one ``Mandate: governance/mandates/M-<NNN>.yaml`` line. Callers read the
mandate only at a trusted ref (``refs/remotes/origin/development``, or the trusted ref ``verify_ticket_approvals
--since`` computes), never from the working tree or the PR head. ``governance/mandates/`` is Operator-merge-only
(``protected_paths``), so the presence of a mandate on that ref is the Operator authorization.

T-IGX-178-A: the requirement sources and the budget policy must be reachable at the trusted ref: every
``requirements[].path`` exists there, every ``version`` is a full 40-hex commit sha that is an ancestor of the trusted
ref and holds that path, and ``budget.policy`` exists there (``source_errors``). ``budget.limits`` is a process limit
the agent applies and reports; no hook or gate reads cost or token data, so it is not mechanically enforced.
A ticket may carry one ``History: preserve`` line (``history_mode``): the guarded merge then keeps the PR commits
(merge commit) instead of the default squash.

Honest limit: all agents and the Operator share one GitHub token, so this is a repository-process control (who can
merge into ``governance/mandates/``), not proof of identity.
"""

from __future__ import annotations

import fnmatch
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import PurePosixPath
from typing import Any

import yaml

SCHEMA = "intergrax.mandate.v1"
MANDATE_DIR = "governance/mandates/"
OPERATIONS = frozenset({"implement", "test", "push", "open_pr", "guarded_merge"})
KEYS = frozenset(
    {
        "schema", "id", "requirements", "product_scope", "allowed_paths", "excluded_paths", "operations",
        "budget", "valid_from", "valid_until", "authorization",
    }
)  # fmt: skip
ID_RE = re.compile(r"^M-[0-9]{3}$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
TS_RE = re.compile(
    r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(?::[0-9]{2}(?:\.[0-9]+)?)?(?:Z|[+-][0-9]{2}:[0-9]{2})$"
)
SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
MANDATE_LINE_RE = re.compile(r"^Mandate:.*$", re.MULTILINE)
MANDATE_REF_RE = re.compile(r"^Mandate: (governance/mandates/M-[0-9]{3}\.yaml)$")
APPROVED_RE = re.compile(r"^(?:Approved|Delegation|Delegate session):", re.MULTILINE)
HISTORY_LINE_RE = re.compile(r"^History:.*$", re.MULTILINE)
WRITE_SET_RE = re.compile(r"^##\s+Write set\b[^\n]*\n(.*?)(?=^##\s|\Z)", re.MULTILINE | re.DOTALL)
_LIST_ITEM_RE = re.compile(r"^(?:[-*+]|\d+[.)])\s+")
_BACKTICK_RE = re.compile(r"`([^`\n]+)`")


@dataclass(frozen=True)
class TrustedRef:
    """Reader bound to a trusted ref: ``show_at(rev, path)`` (None when absent), ``is_ancestor(ancestor, ref)``."""

    ref: str
    show_at: Callable[[str, str], str | None]
    is_ancestor: Callable[[str, str], bool]

    def show(self, path: str) -> str | None:
        return self.show_at(self.ref, path)


@dataclass(frozen=True)
class Mandate:
    id: str
    requirements: tuple[tuple[str, str], ...]
    product_scope: str
    allowed_paths: tuple[str, ...]
    excluded_paths: tuple[str, ...]
    operations: frozenset[str]
    budget_policy: str
    budget_limits: str | None
    valid_from: date
    valid_until: date
    decided_at: str
    statement: str


def _strs(value: Any, name: str, errors: list[str], *, non_empty: bool) -> tuple[str, ...]:
    if not isinstance(value, list) or (non_empty and not value):
        errors.append(f"{name} must be a{' non-empty' if non_empty else ''} list")
        return ()
    if not all(isinstance(v, str) and v.strip() for v in value):
        errors.append(f"{name} entries must be non-empty strings")
        return ()
    return tuple(value)


def _date(value: Any, name: str, errors: list[str]) -> date | None:
    text = value.isoformat() if isinstance(value, date) and not isinstance(value, datetime) else value
    if not isinstance(text, str) or not DATE_RE.match(text):
        errors.append(f"{name} must be YYYY-MM-DD")
        return None
    try:
        return date.fromisoformat(text)
    except ValueError:
        errors.append(f"{name} is not a calendar date")
        return None


def _paths_ok(items: tuple[str, ...], name: str, errors: list[str], *, exact_files: bool = False) -> None:
    """Prefixes ending '/' or fnmatch globs; ``exact_files`` also admits exact repo-relative file paths."""
    for item in items:
        if not item or item.startswith("/") or ".." in PurePosixPath(item).parts or "\\" in item:
            errors.append(f"{name} entry {item!r} is not a repo-relative path")
        elif exact_files:
            continue
        elif not item.endswith("/") and not any(ch in item for ch in "*?["):
            errors.append(f"{name} entry {item!r} must be a prefix ending '/' or an fnmatch glob")


def parse_mandate(text: str, expected_id: str) -> tuple[Mandate | None, list[str]]:
    """Strict parse of a mandate text; unknown or missing keys are errors."""
    try:
        # BaseLoader keeps every scalar a string (no implicit dates, booleans or numbers).
        doc = yaml.load(text, Loader=yaml.BaseLoader)  # noqa: S506 - BaseLoader constructs no objects
    except yaml.YAMLError as exc:
        return None, [f"mandate is not valid YAML: {exc}"]
    if not isinstance(doc, dict):
        return None, ["mandate must be a mapping"]
    errors: list[str] = []
    keys = set(doc)
    if keys - KEYS:
        errors.append(f"unknown keys: {sorted(keys - KEYS)}")
    if KEYS - keys:
        errors.append(f"missing keys: {sorted(KEYS - keys)}")
    if errors:
        return None, errors
    if doc["schema"] != SCHEMA:
        errors.append(f"schema must be {SCHEMA}")
    mid = doc["id"]
    if not isinstance(mid, str) or not ID_RE.match(mid) or mid != expected_id:
        errors.append(f"id must be M-NNN and equal the file stem {expected_id!r}")
    reqs: list[tuple[str, str]] = []
    if not isinstance(doc["requirements"], list) or not doc["requirements"]:
        errors.append("requirements must be a non-empty list")
    else:
        for req in doc["requirements"]:
            if (
                not isinstance(req, dict)
                or set(req) != {"path", "version"}
                or not all(isinstance(req[k], str) and req[k].strip() for k in ("path", "version"))
            ):
                errors.append("each requirement must be exactly {path, version} with non-empty strings")
                break
            if not SHA40_RE.match(req["version"]):
                errors.append(
                    f"requirement {req['path']!r}: version must be a full 40-hex commit sha (free text is invalid)"
                )
            reqs.append((req["path"], req["version"]))
        _paths_ok(tuple(p for p, _ in reqs), "requirements.path", errors, exact_files=True)
    scope = doc["product_scope"]
    if not isinstance(scope, str) or not scope.strip():
        errors.append("product_scope must be a non-empty string")
    allowed = _strs(doc["allowed_paths"], "allowed_paths", errors, non_empty=True)
    excluded = _strs(doc["excluded_paths"], "excluded_paths", errors, non_empty=False)
    _paths_ok(allowed, "allowed_paths", errors)
    _paths_ok(excluded, "excluded_paths", errors, exact_files=True)
    ops = _strs(doc["operations"], "operations", errors, non_empty=True)
    if set(ops) - OPERATIONS:
        errors.append(f"unknown operations: {sorted(set(ops) - OPERATIONS)}")
    budget = doc["budget"]
    policy, limits = "", None
    if not isinstance(budget, dict) or set(budget) != {"policy", "limits"}:
        errors.append("budget must be exactly {policy, limits}")
    else:
        policy, limits = budget["policy"], budget["limits"]
        if not isinstance(policy, str) or not policy.strip():
            errors.append("budget.policy must be a non-empty path reference")
        else:
            _paths_ok((policy,), "budget.policy", errors, exact_files=True)
        if limits in ("null", "~", ""):
            limits = None
        elif not isinstance(limits, str):
            errors.append("budget.limits must be a string or null")
    start, end = _date(doc["valid_from"], "valid_from", errors), _date(doc["valid_until"], "valid_until", errors)
    if start and end and start > end:
        errors.append("valid_from is after valid_until")
    auth = doc["authorization"]
    decided, statement = "", ""
    if not isinstance(auth, dict) or set(auth) != {"by", "decided_at", "statement"}:
        errors.append("authorization must be exactly {by, decided_at, statement}")
    else:
        decided, statement = auth["decided_at"], auth["statement"]
        if auth["by"] != "Operator":
            errors.append("authorization.by must be 'Operator'")
        if not isinstance(decided, str) or not TS_RE.match(decided):
            errors.append("authorization.decided_at must be ISO 8601 with an offset")
        if not isinstance(statement, str) or not statement.strip():
            errors.append("authorization.statement must be a non-empty string")
    if errors or start is None or end is None:
        return None, errors
    return (
        Mandate(
            id=mid,
            requirements=tuple(reqs),
            product_scope=scope,
            allowed_paths=allowed,
            excluded_paths=excluded,
            operations=frozenset(ops),
            budget_policy=policy,
            budget_limits=limits,
            valid_from=start,
            valid_until=end,
            decided_at=decided,
            statement=statement,
        ),  # fmt: skip
        [],
    )


def has_mandate_line(ticket_text: str) -> bool:
    return MANDATE_LINE_RE.search(ticket_text.replace("\r\n", "\n")) is not None


def ticket_mandate_ref(ticket_text: str) -> tuple[str | None, str | None]:
    """``(path, None)`` for exactly one well-formed ``Mandate:`` line, ``(None, None)`` for none, else an error."""
    text = ticket_text.replace("\r\n", "\n")
    found = MANDATE_LINE_RE.findall(text)
    if not found:
        return None, None
    if len(found) > 1:
        return None, "ticket has more than one 'Mandate:' line"
    match = MANDATE_REF_RE.match(found[0].rstrip())
    if not match:
        return None, "'Mandate:' must be 'Mandate: governance/mandates/M-NNN.yaml'"
    if APPROVED_RE.search(text):
        return None, (
            "ticket has both 'Mandate:' and 'Approved:' or a legacy 'Delegation:'/'Delegate session:' line (ambiguous "
            "authorization; a migrated ticket drops its legacy approval block)"
        )
    return match.group(1), None


def _without_editable_sections(text: str) -> str:
    """Ticket text without ``## Review`` and ``## Lifecycle state`` (editable after a PASS; T-IGX-178-A)."""
    parts = re.split(r"(?m)^(?=##\s)", text.replace("\r\n", "\n"))
    return "".join(p for p in parts if not re.match(r"##\s+(Review|Lifecycle state)\s*$", p.split("\n", 1)[0]))


def history_mode(ticket_text: str) -> tuple[str, str | None]:
    """C7 merge method of a mandate ticket: ``("merge", None)`` for one ``History: preserve`` line, ``("squash",
    None)`` without a ``History:`` line, else ``("squash", error)``."""
    found = HISTORY_LINE_RE.findall(_without_editable_sections(ticket_text))
    if not found:
        return "squash", None
    if len(found) > 1 or found[0].rstrip() != "History: preserve":
        return "squash", "'History:' must be exactly one line 'History: preserve'"
    return "merge", None


def write_set_items(text: str) -> list[str] | None:
    """Backticked paths in list items (and their indented continuation lines) of a ``## Write set`` section;
    a trailing ``/`` is a prefix. None when the section is absent or lists no path."""
    section = WRITE_SET_RE.search(text.replace("\r\n", "\n"))
    if not section:
        return None
    items: list[str] = []
    in_item = False
    for line in section.group(1).split("\n"):
        if _LIST_ITEM_RE.match(line):
            in_item = True
        elif not line.strip() or not line[:1].isspace():
            in_item = False
            continue
        if in_item:
            items.extend(t for t in _BACKTICK_RE.findall(line) if " " not in t and ("/" in t or "." in t))
    return items or None


def write_set_errors(m: Mandate, ticket_text: str) -> list[str]:
    """Every ``## Write set`` item of the ticket lies inside the mandate (a prefix item is checked as a path)."""
    items = write_set_items(ticket_text)
    if items is None:
        return ["ticket has no parseable '## Write set'"]
    outside = [item for item in items if not path_in_mandate(m, item)]
    return [f"write set items outside mandate {m.id}: {outside[:8]}"] if outside else []


def mandate_errors(m: Mandate, today: date, operation: str) -> list[str]:
    errors = []
    if today < m.valid_from:
        errors.append(f"mandate {m.id} is not valid before {m.valid_from.isoformat()}")
    if today > m.valid_until:
        errors.append(f"mandate {m.id} expired on {m.valid_until.isoformat()}")
    if operation not in m.operations:
        errors.append(f"mandate {m.id} does not permit '{operation}'")
    return errors


def _match(path: str, patterns: tuple[str, ...]) -> bool:
    for raw in patterns:
        pattern = raw.casefold()
        if pattern.endswith("/") and path.startswith(pattern):
            return True
        if path == pattern or fnmatch.fnmatchcase(path, pattern):
            return True
    return False


def path_in_mandate(m: Mandate, path: str) -> bool:
    """Case-folded; an ``excluded_paths`` match always wins over ``allowed_paths``."""
    norm = path.replace("\\", "/").casefold()
    return _match(norm, m.allowed_paths) and not _match(norm, m.excluded_paths)


def source_errors(m: Mandate, trusted: TrustedRef) -> list[str]:
    """T-IGX-178-A: requirement sources, their versions and the budget policy are reachable at the trusted ref."""
    errors = []
    for path, version in m.requirements:
        if trusted.show(path) is None:
            errors.append(f"mandate {m.id}: requirement {path} does not exist at the trusted ref")
        if not SHA40_RE.match(version):
            errors.append(f"mandate {m.id}: requirement {path} version is not a full commit sha")
        elif not trusted.is_ancestor(version, trusted.ref):
            errors.append(
                f"mandate {m.id}: requirement {path} version {version[:12]} is not an ancestor of the trusted ref"
            )
        elif trusted.show_at(version, path) is None:
            errors.append(f"mandate {m.id}: requirement {path} does not exist at its version {version[:12]}")
    if trusted.show(m.budget_policy) is None:
        errors.append(f"mandate {m.id}: budget.policy {m.budget_policy} does not exist at the trusted ref")
    return errors


def load_trusted(trusted: TrustedRef, path: str) -> tuple[Mandate | None, list[str]]:
    """Read and parse a mandate at the trusted ref; its requirement sources and budget policy must be reachable."""
    match = MANDATE_REF_RE.match(f"Mandate: {path}")
    if not match:
        return None, [f"mandate path {path!r} is not governance/mandates/M-NNN.yaml"]
    text = trusted.show(path)
    if text is None:
        return None, [f"mandate {path} is not on the trusted ref (Operator-merged mandates only)"]
    mandate, errors = parse_mandate(text.replace("\r\n", "\n"), PurePosixPath(path).stem)
    if mandate is None:
        return None, [f"mandate {path}: {e}" for e in errors]
    errors = source_errors(mandate, trusted)
    return (None if errors else mandate), errors


def check_trusted(
    trusted: TrustedRef, ticket_text: str, today: date, operation: str
) -> tuple[Mandate | None, list[str]]:
    """Ticket ``Mandate:`` reference resolved at a trusted ref and valid for ``operation`` on ``today``; the ticket
    ``## Write set`` lies inside the mandate."""
    path, err = ticket_mandate_ref(ticket_text)
    if err:
        return None, [err]
    if path is None:
        return None, ["ticket has no 'Mandate:' line"]
    mandate, errors = load_trusted(trusted, path)
    if mandate is None:
        return None, errors
    errors = mandate_errors(mandate, today, operation) + write_set_errors(mandate, ticket_text)
    _, history_err = history_mode(ticket_text)
    if history_err:
        errors.append(history_err)
    return (None if errors else mandate), errors

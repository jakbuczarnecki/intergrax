# © Artur Czarnecki. All rights reserved.
"""Operator mandate contract (T-IGX-177-A): the single shared interpretation of ``governance/mandates/M-<NNN>.yaml``.

A mandate is an authorization record: approved product requirements, a product scope, the repository paths and the
operations an agent may use for routine packages inside it, a budget reference and a validity window. It never
carries orchestration (sessions, roles, process steps).

A ticket under a mandate carries exactly one ``Mandate: governance/mandates/M-<NNN>.yaml`` line. Callers read the
mandate only at a trusted ref (``refs/remotes/origin/development``, or the trusted ref ``verify_ticket_approvals
--since`` computes), never from the working tree or the PR head. ``governance/mandates/`` is Operator-merge-only
(``protected_paths``), so the presence of a mandate on that ref is the Operator authorization.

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
MANDATE_LINE_RE = re.compile(r"^Mandate:.*$", re.MULTILINE)
MANDATE_REF_RE = re.compile(r"^Mandate: (governance/mandates/M-[0-9]{3}\.yaml)$")
APPROVED_RE = re.compile(r"^Approved:", re.MULTILINE)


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
            reqs.append((req["path"], req["version"]))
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
        return None, "ticket has both 'Mandate:' and 'Approved:' (ambiguous authorization)"
    return match.group(1), None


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


def load_trusted(show: Callable[[str], str | None], path: str) -> tuple[Mandate | None, list[str]]:
    """Read and parse a mandate through ``show`` (a reader bound to a trusted ref)."""
    match = MANDATE_REF_RE.match(f"Mandate: {path}")
    if not match:
        return None, [f"mandate path {path!r} is not governance/mandates/M-NNN.yaml"]
    text = show(path)
    if text is None:
        return None, [f"mandate {path} is not on the trusted ref (Operator-merged mandates only)"]
    mandate, errors = parse_mandate(text.replace("\r\n", "\n"), PurePosixPath(path).stem)
    return mandate, [f"mandate {path}: {e}" for e in errors]


def check_trusted(
    show: Callable[[str], str | None], ticket_text: str, today: date, operation: str
) -> tuple[Mandate | None, list[str]]:
    """Ticket ``Mandate:`` reference resolved at a trusted ref and valid for ``operation`` on ``today``."""
    path, err = ticket_mandate_ref(ticket_text)
    if err:
        return None, [err]
    if path is None:
        return None, ["ticket has no 'Mandate:' line"]
    mandate, errors = load_trusted(show, path)
    if mandate is None:
        return None, errors
    errors = mandate_errors(mandate, today, operation)
    return (None if errors else mandate), errors

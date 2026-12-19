# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Host-configured recurrence source for the long-running scheduler (T-IGX-180-A).

A host declares recurrence rules either explicitly (composition argument) or through
one JSON file named by ``INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE``. The file holds a
JSON array of ``RecurrenceRule`` objects. Nothing is configured when the variable is
unset or blank: hosts without recurrence configuration keep their current behaviour.

Every failure is fail-closed: an unreadable file, invalid JSON, a non-array document,
an invalid rule or a duplicate ``(tenant_id, rule_id)`` raises ``RecurrenceError``
before any occurrence is persisted.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path

from pydantic import ValidationError

from intergrax.runtime.long_running.recurrence import RecurrenceError, RecurrenceRule

ENV_SCHEDULER_RECURRENCE_RULES_FILE = "INTERGRAX_SCHEDULER_RECURRENCE_RULES_FILE"

__all__ = [
    "ENV_SCHEDULER_RECURRENCE_RULES_FILE",
    "load_recurrence_rules_file",
    "parse_recurrence_rules",
    "resolve_host_recurrence_rules",
]


def parse_recurrence_rules(raw: Iterable[object]) -> tuple[RecurrenceRule, ...]:
    """Validate rule objects (``RecurrenceRule`` or mappings); reject duplicates."""
    if isinstance(raw, (str, bytes, Mapping)):
        raise RecurrenceError("recurrence rules must be a sequence of rule objects")
    rules: list[RecurrenceRule] = []
    seen: set[tuple[str, str]] = set()
    for index, item in enumerate(raw):
        if isinstance(item, RecurrenceRule):
            rule = item
        elif isinstance(item, Mapping):
            try:
                rule = RecurrenceRule.model_validate(dict(item))
            except ValidationError as exc:
                raise RecurrenceError(f"recurrence rule #{index} is invalid: {exc}") from exc
        else:
            raise RecurrenceError(f"recurrence rule #{index} is not an object")
        key = (rule.tenant_id, rule.rule_id)
        if key in seen:
            raise RecurrenceError(f"duplicate recurrence rule_id {rule.rule_id!r} for tenant {rule.tenant_id!r}")
        seen.add(key)
        rules.append(rule)
    return tuple(rules)


def load_recurrence_rules_file(path: str | Path) -> tuple[RecurrenceRule, ...]:
    """Load and validate a JSON array of recurrence rules."""
    file_path = Path(path)
    try:
        text = file_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RecurrenceError(f"recurrence rules file is not readable: {file_path}") from exc
    try:
        document = json.loads(text)
    except json.JSONDecodeError as exc:
        raise RecurrenceError(f"recurrence rules file is not valid JSON: {file_path}") from exc
    if not isinstance(document, list):
        raise RecurrenceError(f"recurrence rules file must contain a JSON array: {file_path}")
    return parse_recurrence_rules(document)


def resolve_host_recurrence_rules(
    explicit: Iterable[RecurrenceRule | Mapping[str, object]] | None = None,
    *,
    environ: Mapping[str, str] | None = None,
) -> tuple[RecurrenceRule, ...]:
    """Explicit rules win; otherwise the env-named file; otherwise no rules."""
    if explicit is not None:
        return parse_recurrence_rules(explicit)
    env = os.environ if environ is None else environ
    raw_path = env.get(ENV_SCHEDULER_RECURRENCE_RULES_FILE, "").strip()
    if not raw_path:
        return ()
    return load_recurrence_rules_file(raw_path)

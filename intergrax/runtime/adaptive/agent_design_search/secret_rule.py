# © Artur Czarnecki. All rights reserved.

"""Static-gate rule: no candidate carries a secret-like value (AHS-W6-06).

Detection is the repository's ``secret_safety`` helper. Findings name the location and the rule id,
never the value.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping

from intergrax.core.security.secret_safety import is_secret_shaped_string

SECRET_RULE_ID = "secret_like_value"
_REDACTED_SEGMENT = "[redacted]"


def is_secret(value: str, key: str | None) -> bool:
    """The repository detector, fail closed: what it cannot parse counts as secret."""
    try:
        return is_secret_shaped_string(value, key=key)
    except ValueError:
        # A string the detector cannot parse is not proven safe.
        return True


def find_secret_locations(value: object, *, location: str = "", key: str | None = None) -> Iterator[str]:
    """Locations of secret-like strings in a JSON-like value, mapping keys included."""
    if isinstance(value, Mapping):
        for raw_key, child in value.items():
            name = str(raw_key)
            secret_key = is_secret(name, None)
            segment = _REDACTED_SEGMENT if secret_key else name
            child_location = f"{location}.{segment}" if location else segment
            if secret_key:
                yield child_location
            yield from find_secret_locations(child, location=child_location, key=name)
    elif isinstance(value, (list, tuple)):
        for index, child in enumerate(value):
            yield from find_secret_locations(child, location=f"{location}[{index}]", key=key)
    elif isinstance(value, str) and is_secret(value, key):
        yield location

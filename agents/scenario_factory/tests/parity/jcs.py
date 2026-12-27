# © Artur Czarnecki. All rights reserved.

"""Independent RFC 8785 serializer for the SFX data model (PC-5).

It shares no code with ``agents.scenario_factory.canonical``: string escaping is the standard
library encoder's, which matches RFC 8785 3.2.2.2. SFX contracts hold integers only (CF-4),
so any float is an error here.
"""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any


def jcs_text(value: Any) -> str:
    if value is None or isinstance(value, (bool, str)):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, int):
        return str(value)
    if isinstance(value, dict):
        names = sorted(value, key=lambda name: name.encode("utf-16-be"))
        return "{" + ",".join(f"{jcs_text(name)}:{jcs_text(value[name])}" for name in names) + "}"
    if isinstance(value, list):
        return "[" + ",".join(jcs_text(item) for item in value) + "]"
    raise TypeError(f"{type(value).__name__} is not part of the SFX data model")


def expected_canonical(record: dict[str, Any]) -> bytes:
    """CF-2 and CF-3 of a complete record dump."""
    return jcs_text({name: item for name, item in record.items() if name != "canonical_digest"}).encode("utf-8")


def expected_digest(data: bytes) -> str:
    return "sha256:" + sha256(data).hexdigest()

# © Artur Czarnecki. All rights reserved.

"""Locations and messages of schema errors that carry no caller text (REQ-SFX-030).

A caller may put a credential into a member name or a value. An error therefore names only the
members the contract itself declares.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import cache

from pydantic import BaseModel
from pydantic_core import ErrorDetails


@cache
def _declared_names(model: type[BaseModel]) -> frozenset[str]:
    names: set[str] = set()
    pending: list[object] = [model.model_json_schema()]
    while pending:
        node = pending.pop()
        if isinstance(node, Mapping):
            properties = node.get("properties")
            if isinstance(properties, Mapping):
                names.update(str(name) for name in properties)
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return frozenset(names)


def schema_pointer(model: type[BaseModel], location: Sequence[int | str]) -> str:
    """RFC 6901 pointer of ``location``, cut before the first part the contract does not declare."""
    names = _declared_names(model)
    parts: list[str] = []
    for part in location:
        if not isinstance(part, int) and part not in names:
            break
        parts.append("/" + str(part).replace("~", "~0").replace("/", "~1"))
    return "".join(parts)


def schema_message(error: ErrorDetails) -> str:
    """The message of one pydantic error; the one kind that quotes the input is replaced."""
    if error["type"] == "union_tag_invalid":
        return "unknown discriminator value"
    return error["msg"]

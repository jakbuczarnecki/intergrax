# © Artur Czarnecki. All rights reserved.

"""The door in PC-4: it is an input of the operation, and a record keeps it (OD-SFX-28).

``with_door`` gives a call the door value of another transport. For one door value
``assert_same`` holds: everything is equal, digests included. Between two door values
``assert_only_the_door_differs`` holds: the door members name their door, the digests differ
where they follow from it, and everything else is equal.
"""

from __future__ import annotations

import base64
import json
import re
from typing import Any

from agents.scenario_factory.services import SfxRequestContext, SfxResult, SfxServiceLayer

DOOR_MEMBERS = ("door", "source_door")
#: The bytes of an exported file; they are compared as the record or text they hold.
_FILE_MEMBER = "content_base64"
#: A digest, whole or inside an identifier computed from one (``job-<hex>``), and the three identifiers that keep
#: the first half of a digest: a decision, a rejection and a decision binding.
_DIGEST = re.compile(
    r"(?<![0-9a-f])[0-9a-f]{64}(?![0-9a-f])|(?:(?<=decision_)|(?<=hdec_)|(?<=cdb_))[0-9a-f]{32}(?![0-9a-f])"
)


class _WithDoor(SfxServiceLayer):
    def __init__(self, layer: SfxServiceLayer, door: str) -> None:
        self._layer = layer
        self._door = door

    @property
    def catalog(self) -> Any:
        return self._layer.catalog

    def invoke(self, operation_id: str, content: bytes, context: SfxRequestContext) -> SfxResult:
        given = SfxRequestContext.model_validate({**context.model_dump(), "door": self._door})
        return self._layer.invoke(operation_id, content, given)


def with_door(layer: SfxServiceLayer, door: str) -> SfxServiceLayer:
    """``layer`` for a transport whose calls carry ``door`` as their door value."""
    return _WithDoor(layer, door)


def _text(value: Any) -> str:
    """JSON text, so that ``1``, ``1.0`` and ``true`` are three values."""
    return json.dumps(value, sort_keys=True, default=repr)


def assert_same(one: Any, other: Any) -> None:
    """One door value: no member may differ, not even a digest."""
    assert one == other
    assert _text(one) == _text(other)


def _is_record_text(value: Any) -> bool:
    return isinstance(value, str) and value.startswith("{")


def _shape(value: Any, door: str) -> tuple[Any, list[str]]:
    """``value`` with its own door and every digest replaced by a mark, and the digests in order.

    A door member that names another door stays as it is, so it shows as a difference.
    """
    if _is_record_text(value):
        return _shape(json.loads(value), door)
    if isinstance(value, str):
        return _DIGEST.sub("<digest>", value), _DIGEST.findall(value)
    if isinstance(value, dict):
        members: dict[str, Any] = {}
        digests: list[str] = []
        for name in sorted(value):
            if name in DOOR_MEMBERS and value[name] == door:
                members[name] = "<door>"
                continue
            item = value[name]
            if name == _FILE_MEMBER:
                item = base64.b64decode(item, validate=True).decode("utf-8")
            members[name], found = _shape(item, door)
            digests += found
        return members, digests
    if isinstance(value, (list, tuple)):
        items = [_shape(item, door) for item in value]
        if all(_is_record_text(item) for item in value):
            # Stored records come sorted by their text, which starts with the door or a digest.
            items.sort(key=lambda item: _text(item[0]))
        return [item for item, _ in items], [digest for _, found in items for digest in found]
    return value, []


def assert_only_the_door_differs(one: Any, door: str, other: Any, other_door: str) -> None:
    """Two door values: only the door members and the digests that follow from them differ.

    The digests must match one to one, so a reference that names another record is a difference.
    That a digest differs because of the door and of nothing else is what ``assert_same`` shows.
    """
    shape, digests = _shape(one, door)
    other_shape, other_digests = _shape(other, other_door)
    assert shape == other_shape
    assert _text(shape) == _text(other_shape)
    pairs = set(zip(digests, other_digests, strict=True))
    assert len(pairs) == len(set(digests)) == len(set(other_digests)), "a digest names another record"
    if door == other_door or "<door>" not in _text(shape):
        # No record names a door, so nothing can follow from it.
        assert digests == other_digests

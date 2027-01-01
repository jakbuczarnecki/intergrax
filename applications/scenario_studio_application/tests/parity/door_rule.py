# © Artur Czarnecki. All rights reserved.

"""The door in PC-4: it is an input of the operation, and a record keeps it (OD-SFX-28).

``with_door`` gives a call the door value of another transport. For one door value
``assert_same`` holds: everything is equal, digests included. Between two door values
``assert_only_the_door_differs`` holds: the door members name their door, the digests differ
where they follow from it, and everything else is equal.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
from typing import Any

from agents.scenario_factory.services import SfxRequestContext, SfxResult, SfxServiceLayer

DOOR_MEMBERS = ("door", "source_door")
#: The bytes of an exported file; they are compared as the record or text they hold.
_FILE_MEMBER = "content_base64"
_MANIFEST = "manifest.json"
#: The members whose digest or identifier covers, directly or through a reference, a record that names its door.
#: A digest anywhere else, for example over an uploaded source or the capability inventory, must be the same for
#: every door; a new member belongs here only when what it covers names a door.
DOOR_DIGEST_MEMBERS = frozenset(
    {
        "acceptance_suite_digest",
        "acceptance_truth_digest",
        "approval",
        "approval_binding_refs",
        "approval_digest",
        "approval_ref",
        "approved_artifact_digest",
        "artifact_id",
        "assignment_id",
        "binding_id",
        "blueprint",
        "blueprint_digest",
        "blueprint_digest_pin",
        "canonical_digest",
        "content_base64",
        "content_digest",
        "decision_binding_ref",
        "decision_id",
        "digest",
        "engineering_job_id",
        "evaluation_report",
        "evaluation_suite_digest",
        "evidence_ref",
        "evidence_refs",
        "from_blueprint_digest",
        "generated_tree_digest",
        "goal_digest",
        "intent_id",
        "package_checksum",
        "package_tree_digest",
        "previous_record_digest",
        "rejection_id",
        "run_report",
        "run_result",
        "sandbox_profile_digest",
        "sha256",
        "specification_digest",
        "task_id",
        "test_plan",
        "test_plan_digest",
        "to_blueprint_digest",
        "tree_digest",
    }
)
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


def _shape(value: Any, door: str, member: str = "") -> tuple[Any, list[tuple[str, str]]]:
    """``value`` with its own door and every digest replaced by a mark, and the digests in order with their member.

    A door member that names another door stays as it is, so it shows as a difference.
    """
    if _is_record_text(value):
        return _shape(json.loads(value), door, member)
    if isinstance(value, str):
        return _DIGEST.sub("<digest>", value), [(member, digest) for digest in _DIGEST.findall(value)]
    if isinstance(value, dict):
        members: dict[str, Any] = {}
        digests: list[tuple[str, str]] = []
        for name in sorted(value):
            if name in DOOR_MEMBERS and value[name] == door:
                members[name] = "<door>"
                continue
            item = value[name]
            if name == _FILE_MEMBER:
                item = base64.b64decode(item, validate=True).decode("utf-8")
            # The digest of an uploaded source covers the upload, and an upload names no door.
            uploaded = name == "content_digest" and "source_id" in value and "source_kind" in value
            members[name], found = _shape(item, door, "content_digest of a source" if uploaded else name)
            digests += found
        return members, digests
    if isinstance(value, (list, tuple)):
        items = [_shape(item, door, member) for item in value]
        if all(_is_record_text(item) for item in value):
            # Stored records come sorted by their text, which starts with the door or a digest.
            items.sort(key=lambda item: _text(item[0]))
        return [item for item, _ in items], [digest for _, found in items for digest in found]
    return value, []


def assert_exported_digests_hold(value: Any) -> int:
    """Every digest an exported package states is the one of the bytes beside it; the number of packages seen."""
    if isinstance(value, (list, tuple)):
        return sum(assert_exported_digests_hold(item) for item in value)
    if not isinstance(value, dict):
        return 0
    found = sum(assert_exported_digests_hold(item) for item in value.values())
    files = value.get("files")
    if not isinstance(files, list) or not files or not all(isinstance(i, dict) and _FILE_MEMBER in i for i in files):
        return found
    content = {item["path"]: base64.b64decode(item[_FILE_MEMBER], validate=True) for item in files}
    if _MANIFEST not in content:
        return found
    assert len(content) == len(files), "two files have one path"
    manifest = content.pop(_MANIFEST)
    assert value["digest"] == _sha256(manifest)
    stated = json.loads(manifest)
    assert stated["files"] == [
        {"path": path, "sha256": _sha256(content[path]), "size": len(content[path])} for path in sorted(content)
    ]
    for name, digest in stated["records"].items():
        # A record file is the canonical form of its record, which leaves the digest itself out.
        assert _sha256(content[f"records/{name}.json"]) == digest
    return found + 1


def _sha256(content: bytes) -> str:
    return "sha256:" + hashlib.sha256(content).hexdigest()


def assert_only_the_door_differs(one: Any, door: str, other: Any, other_door: str) -> None:
    """Two door values: only the door members and the digests that follow from them differ.

    The digests must match one to one, so a reference that names another record is a difference, and they may
    differ only in ``DOOR_DIGEST_MEMBERS``. Only the digests of an exported package are computed again, from its
    bytes. For any other digest this shows that it differs where it may, not why: that two transports with one door
    value give equal digests is what ``assert_same`` shows.
    """
    for exported in (one, other):
        assert_exported_digests_hold(exported)
    shape, digests = _shape(one, door)
    other_shape, other_digests = _shape(other, other_door)
    assert shape == other_shape
    assert _text(shape) == _text(other_shape)
    members = {
        name for (name, one_digest), (_, other) in zip(digests, other_digests, strict=True) if one_digest != other
    }
    assert members <= DOOR_DIGEST_MEMBERS, f"a digest over content without a door: {members - DOOR_DIGEST_MEMBERS}"
    pairs = {(one_digest, other) for (_, one_digest), (_, other) in zip(digests, other_digests, strict=True)}
    assert len(pairs) == len({one for one, _ in pairs}) == len({other for _, other in pairs}), (
        "a digest names another record"
    )
    if door == other_door or "<door>" not in _text(shape):
        # No record names a door, so nothing can follow from it.
        assert digests == other_digests

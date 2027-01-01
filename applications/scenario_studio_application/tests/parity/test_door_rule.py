# © Artur Czarnecki. All rights reserved.

"""The comparison of PC-4 accepts the door and what follows from it, and nothing else (OD-SFX-28)."""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Any

import pytest

from scenario_studio_application.tests.parity.door_rule import (
    assert_exported_digests_hold,
    assert_only_the_door_differs,
    assert_same,
)

pytestmark = pytest.mark.unit


def _digest(mark: str) -> str:
    return "sha256:" + mark * 64


def _world(door: str, statement: str, lifecycle: str, /, **changed: Any) -> tuple[dict[str, Any], list[str]]:
    """An answer and two stored records: a statement with its door and a lifecycle record that names it."""
    first = {"source_door": door, "title": "Invoices", "canonical_digest": _digest(statement)}
    second = {"door": door, "blueprint_digest": _digest(statement), "count": 1, "canonical_digest": _digest(lifecycle)}
    second = {**second, **changed}
    return {"record": second}, sorted([json.dumps(first), json.dumps(second)])


STUDIO = _world("STUDIO", "a", "b")


def test_the_door_and_the_digests_over_it_may_differ() -> None:
    assert_only_the_door_differs(STUDIO, "STUDIO", _world("MCP", "c", "d"), "MCP")


@pytest.mark.parametrize(
    "other",
    [
        pytest.param(_world("MCP", "c", "d", count=2), id="another member"),
        pytest.param(_world("MCP", "c", "d", count=True), id="another type"),
        pytest.param(_world("MCP", "c", "d", extra=None), id="one member more"),
        pytest.param(_world("MCP", "c", "d", door="STUDIO"), id="a record naming the other door"),
        pytest.param(_world("MCP", "c", "d", blueprint_digest=_digest("e")), id="a reference to another record"),
        pytest.param(_world("MCP", "c", "c"), id="two records with one digest"),
        pytest.param(_world("MCP", "c", "d", job_id="job-1"), id="an identifier that holds no digest"),
    ],
)
def test_any_other_difference_is_found(other: Any) -> None:
    with pytest.raises(AssertionError):
        assert_only_the_door_differs(STUDIO, "STUDIO", other, "MCP")


def _file(door: str, count: int) -> dict[str, Any]:
    text = json.dumps({"door": door, "count": count, "canonical_digest": _digest("a" if door == "STUDIO" else "b")})
    return {"files": [{"path": "record.json", "content_base64": base64.b64encode(text.encode()).decode()}]}


def test_an_exported_file_is_compared_by_what_it_holds() -> None:
    assert_only_the_door_differs(_file("STUDIO", 1), "STUDIO", _file("MCP", 1), "MCP")
    for other in (_file("MCP", 2), _file("STUDIO", 1)):
        with pytest.raises(AssertionError):
            assert_only_the_door_differs(_file("STUDIO", 1), "STUDIO", other, "MCP")


def test_a_digest_may_not_differ_where_no_record_names_a_door() -> None:
    with pytest.raises(AssertionError):
        assert_only_the_door_differs({"digest": _digest("a")}, "STUDIO", {"digest": _digest("b")}, "MCP")


def test_a_digest_over_content_without_a_door_may_not_differ() -> None:
    one = {"door": "STUDIO", "source_digest": _digest("a")}
    assert_only_the_door_differs(one, "STUDIO", {**one, "door": "MCP"}, "MCP")
    with pytest.raises(AssertionError, match="source_digest"):
        assert_only_the_door_differs(one, "STUDIO", {"door": "MCP", "source_digest": _digest("b")}, "MCP")


def test_the_digest_of_an_uploaded_source_may_not_differ() -> None:
    def _source(door: str, mark: str) -> dict[str, Any]:
        source = {"source_id": "s-1", "source_kind": "DOCUMENT", "content_digest": _digest(mark)}
        return {"door": door, "sources": [source]}

    assert_only_the_door_differs(_source("STUDIO", "a"), "STUDIO", _source("MCP", "a"), "MCP")
    with pytest.raises(AssertionError, match="of a source"):
        assert_only_the_door_differs(_source("STUDIO", "a"), "STUDIO", _source("MCP", "b"), "MCP")


def _package(door: str, *, stated: bytes | None = None) -> dict[str, Any]:
    record = json.dumps({"door": door}).encode()
    digest = "sha256:" + hashlib.sha256(stated or record).hexdigest()
    manifest = json.dumps(
        {
            "files": [{"path": "records/approval.json", "sha256": digest, "size": len(record)}],
            "records": {"approval": digest},
        }
    ).encode()
    files = {"records/approval.json": record, "manifest.json": manifest}
    return {
        "digest": "sha256:" + hashlib.sha256(manifest).hexdigest(),
        "files": [{"path": path, "content_base64": base64.b64encode(data).decode()} for path, data in files.items()],
    }


def test_an_exported_package_must_hold_the_digests_it_states() -> None:
    # Two doors of one length: the manifest also states the size of each file.
    assert assert_exported_digests_hold([{"record": _package("API")}]) == 1
    assert_only_the_door_differs(_package("API"), "API", _package("MCP"), "MCP")
    wrong = _package("MCP", stated=b"other")
    with pytest.raises(AssertionError):
        assert_exported_digests_hold(wrong)
    with pytest.raises(AssertionError):
        assert_only_the_door_differs(_package("API"), "API", wrong, "MCP")


def test_for_one_door_value_not_even_a_digest_may_differ() -> None:
    assert_same(STUDIO, _world("STUDIO", "a", "b"))
    for other in (_world("STUDIO", "a", "c"), _world("MCP", "a", "b"), _world("STUDIO", "a", "b", count=True)):
        with pytest.raises(AssertionError):
            assert_same(STUDIO, other)

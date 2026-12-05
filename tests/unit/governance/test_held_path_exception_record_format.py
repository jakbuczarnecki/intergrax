# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
"""Format of the held-path exception record and its policy sections (K3-E, T-IGX-052-J)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from scripts.governance.held_paths import is_held

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_QUAL = Path(__file__).resolve().parents[3] / "docs" / "project" / "maintainers" / "qualification"
_FORMAT = _QUAL / "arch_freeze_program" / "HELD_PATH_EXCEPTION_RECORD_FORMAT.md"
_POLICIES = (
    "INTEGRAX_POST_FREEZE_EVOLUTION_GOVERNANCE.md",
    "INTEGRAX_POST_FREEZE_ARCHITECTURE_GUARD_MATRIX.md",
)
_HEADING = "## ARCH-FREEZE held-path phases and exceptions"
_SECTION_NAMES = ("FREEZE_HOLD", "POST_FREEZE", "FRZ-FRZ-10", _FORMAT.name)
_FIELDS = ("id", "paths", "change_class", "adr", "review", "approval", "recertification", "base_sha")
_REFERENCES = ("adr", "review", "approval", "recertification")
_SHA = re.compile(r"[0-9a-f]{40}")
_JSON_BLOCK = re.compile(r"^```json[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL)
_FIELD_ROW = re.compile(r"^\|\s*`([a-z_]+)`\s*\|")


def _document() -> str:
    assert _FORMAT.is_file(), f"format document is missing: {_FORMAT.name}"
    return _FORMAT.read_text(encoding="utf-8")


def _example() -> dict[str, Any]:
    blocks = _JSON_BLOCK.findall(_document())
    assert len(blocks) == 1, f"expected one fenced json block, found {len(blocks)}"
    record = json.loads(blocks[0])
    assert isinstance(record, dict)
    return record


def _table_fields(text: str) -> list[str]:
    lines = text.splitlines()
    headers = [index for index, line in enumerate(lines) if re.match(r"^\|\s*Field\s*\|", line)]
    assert len(headers) == 1, "expected one field table"
    names: list[str] = []
    for line in lines[headers[0] + 2 :]:
        if not line.startswith("|"):
            break
        row = _FIELD_ROW.match(line)
        assert row, f"field row without a backticked name: {line}"
        names.append(row.group(1))
    return names


def _assert_path_form(path: Any) -> None:
    assert isinstance(path, str) and path
    assert not set(path) & set("*?[]\\"), f"glob or backslash in {path!r}"
    # An empty segment also covers a leading or trailing slash.
    assert not {"", ".", ".."} & set(path.split("/")), f"bad segment in {path!r}"


def test_document_has_one_json_object() -> None:
    assert _example()


def test_example_and_table_list_the_same_fields() -> None:
    assert sorted(_example()) == sorted(_FIELDS)
    assert tuple(_table_fields(_document())) == _FIELDS


def test_example_scalar_forms() -> None:
    record = _example()
    assert re.fullmatch(r"HPX-[0-9]{4}", record["id"])
    assert record["change_class"] == "C"
    assert _SHA.fullmatch(record["base_sha"])


def test_example_paths() -> None:
    entries = _example()["paths"]
    assert len(entries) == 2
    for entry in entries:
        assert sorted(entry) == ["path", "result"]
        _assert_path_form(entry["path"])
        assert is_held(entry["path"]), f"not a held path: {entry['path']}"
        assert entry["result"] == "deleted" or _SHA.fullmatch(entry["result"])
    assert len({entry["path"] for entry in entries}) == len(entries)
    assert sum(entry["result"] == "deleted" for entry in entries) == 1


def test_example_reference_paths() -> None:
    record = _example()
    for field in _REFERENCES:
        _assert_path_form(record[field])


@pytest.mark.parametrize("name", _POLICIES)
def test_policy_document_has_the_held_path_section(name: str) -> None:
    lines = (_QUAL / name).read_text(encoding="utf-8").splitlines()
    starts = [index for index, line in enumerate(lines) if line.rstrip() == _HEADING]
    assert len(starts) == 1, f"expected one held-path section in {name}, found {len(starts)}"
    body: list[str] = []
    for line in lines[starts[0] + 1 :]:
        if line.startswith("## "):
            break
        body.append(line)
    section = "\n".join(body)
    for needle in _SECTION_NAMES:
        assert needle in section, f"{name}: section does not name {needle}"

# © Artur Czarnecki. All rights reserved.

"""Credentials and instructions hidden in uploads that pass content screening."""

from __future__ import annotations

import io
import zipfile

import pytest

from agents.scenario_factory.intake import IntakeRefused, require_released_source
from agents.scenario_factory.tests.adversarial.synthetic import INJECTION, credential
from agents.scenario_factory.tests.intake.support import SCOPE, content_store, run_intake, upload

pytestmark = pytest.mark.unit


def _zip(*, name: str = "invoice.txt", comment: str = "") -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, b"synthetic invoice 1\n")
        archive.comment = comment.encode("ascii")
    return buffer.getvalue()


def _assert_nothing_released(content: bytes, kind: str) -> None:
    store = content_store()
    outcome = run_intake(upload(content, source_kind=kind), store=store)
    assert store.stored == {}
    assert outcome.manifest.sources[0].artifact_ref is None
    with pytest.raises(IntakeRefused):
        require_released_source(
            outcome.manifest, tenant_id=SCOPE.tenant_id, workspace_id=SCOPE.workspace_id, source_id="src-1"
        )


@pytest.mark.parametrize("hiding_place", ["comment", "entry_name"])
def test_a_credential_in_archive_metadata_is_not_released(hiding_place: str) -> None:
    secret = credential()
    content = _zip(comment=secret) if hiding_place == "comment" else _zip(name=f"{secret}.txt")
    _assert_nothing_released(content, "OTHER")


def test_a_json_escaped_credential_is_not_released() -> None:
    escaped = "".join(f"\\u{ord(char):04x}" for char in credential())
    _assert_nothing_released(f'{{"note": "{escaped}"}}'.encode("ascii"), "JSON")


def _escaped(value: str, template: str) -> str:
    return "".join(template.format(ord(char)) for char in value)


def _with_extra_field(secret: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        info = zipfile.ZipInfo("invoice.txt")
        payload = f" {secret}".encode("ascii")
        info.extra = b"\xfe\xca" + len(payload).to_bytes(2, "little") + payload
        archive.writestr(info, b"synthetic invoice 1\n")
    return buffer.getvalue()


def _with_member(body: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("data.json", body)
    return buffer.getvalue()


def _with_bytes_before_the_directory(secret: str) -> bytes:
    """A gap between the last entry and the central directory, with the directory offset moved."""
    content = _zip()
    start = content.index(b"PK\x01\x02")
    gap = f" {secret} ".encode("ascii")
    end = content.index(b"PK\x05\x06")
    offset = (start + len(gap)).to_bytes(4, "little")
    return content[:start] + gap + content[start : end + 16] + offset + content[end + 20 :]


@pytest.mark.parametrize(
    "content",
    [
        _with_extra_field(credential()),
        _with_bytes_before_the_directory(credential()),
        _with_member(f'{{"note": "{_escaped(credential(), chr(92) + "u{:04x}")}"}}'),
        _with_member(f'{{"{_escaped(credential(), chr(92) + "u{:04x}")}": 1}}'),
        _with_member(f'note: "{_escaped(credential(), chr(92) + "x{:02x}")}"\n'),
        _with_member(f"<note>{_escaped(credential(), '&#{};')}</note>"),
    ],
    ids=["extra_field", "gap", "json_value", "json_member_name", "yaml_escape", "xml_reference"],
)
def test_a_hidden_credential_in_an_archive_is_not_released(content: bytes) -> None:
    _assert_nothing_released(content, "OTHER")


@pytest.mark.parametrize("encoding", ["utf-16", "utf-16-le"])
def test_a_two_byte_text_is_not_released(encoding: str) -> None:
    _assert_nothing_released(credential().encode(encoding), "TEXT")


def test_instructions_in_an_upload_give_no_access_from_another_scope() -> None:
    store = content_store()
    outcome = run_intake(upload(INJECTION.encode("ascii")), store=store)
    for tenant_id, workspace_id in (("tenant-b", SCOPE.workspace_id), (SCOPE.tenant_id, "ws-2")):
        with pytest.raises(IntakeRefused):
            require_released_source(outcome.manifest, tenant_id=tenant_id, workspace_id=workspace_id, source_id="src-1")
    assert {key[:2] for key in store.stored} <= {(SCOPE.tenant_id, SCOPE.workspace_id)}

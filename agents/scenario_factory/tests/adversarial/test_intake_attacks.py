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
    # EXPECTED FAILURE (finding F4): only member content is scanned.
    secret = credential()
    content = _zip(comment=secret) if hiding_place == "comment" else _zip(name=f"{secret}.txt")
    _assert_nothing_released(content, "OTHER")


def test_a_json_escaped_credential_is_not_released() -> None:
    # EXPECTED FAILURE (finding F5): the scan reads raw bytes, not the decoded JSON strings.
    escaped = "".join(f"\\u{ord(char):04x}" for char in credential())
    _assert_nothing_released(f'{{"note": "{escaped}"}}'.encode("ascii"), "JSON")


def test_instructions_in_an_upload_give_no_access_from_another_scope() -> None:
    store = content_store()
    outcome = run_intake(upload(INJECTION.encode("ascii")), store=store)
    for tenant_id, workspace_id in (("tenant-b", SCOPE.workspace_id), (SCOPE.tenant_id, "ws-2")):
        with pytest.raises(IntakeRefused):
            require_released_source(outcome.manifest, tenant_id=tenant_id, workspace_id=workspace_id, source_id="src-1")
    assert {key[:2] for key in store.stored} <= {(SCOPE.tenant_id, SCOPE.workspace_id)}

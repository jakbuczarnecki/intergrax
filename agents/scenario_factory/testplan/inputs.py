# © Artur Czarnecki. All rights reserved.

"""The input data of a test case: what ``fixture_ref`` resolves to and how a package receives it.

``fixture_ref`` is the ``source_id`` of a released intake source of the scenario. Its content
travels in the message of the platform request, inside one JSON document that keeps it apart
from the case text and marks it untrusted; it is never part of the request instructions.
"""

from __future__ import annotations

import base64
import json
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from agents.scenario_factory.contracts import Digest, Identifier, SfxContractModel

CASE_MESSAGE_SCHEMA = "sfx.case_message.v1"
INPUT_TRUST = "UNTRUSTED_DATA"
#: One source handed to one case.
MAX_CASE_INPUT_BYTES = 128 * 1024


class CaseInputRef(SfxContractModel):
    """Which source a case received and the digest of exactly those bytes."""

    fixture_ref: Identifier
    content_digest: Digest


@dataclass(frozen=True, slots=True)
class CaseInput:
    ref: CaseInputRef
    media_type: str
    content: bytes = field(repr=False)


class CaseInputSource(Protocol):
    """Released sources of one scenario; refuses with a typed error, never returns a partial map."""

    def resolve(
        self, *, tenant_id: str, workspace_id: str, scenario_id: str, fixture_refs: Collection[str]
    ) -> Mapping[str, CaseInput]: ...


def case_message(description: str, case_input: CaseInput) -> str:
    """Text content as UTF-8; a PDF, an archive or other binary content as base64."""
    encoding, content = "base64", base64.b64encode(case_input.content).decode("ascii")
    if case_input.media_type not in ("application/pdf", "application/zip"):
        try:
            encoding, content = "utf-8", case_input.content.decode("utf-8")
        except UnicodeDecodeError:
            pass
    return json.dumps(
        {
            "schema": CASE_MESSAGE_SCHEMA,
            "case": description,
            "input": {
                "trust": INPUT_TRUST,
                "fixture_ref": case_input.ref.fixture_ref,
                "content_digest": case_input.ref.content_digest,
                "media_type": case_input.media_type,
                "encoding": encoding,
                "content": content,
            },
        },
        ensure_ascii=False,
        sort_keys=True,
    )

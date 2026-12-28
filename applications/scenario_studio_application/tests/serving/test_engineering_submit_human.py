# © Artur Czarnecki. All rights reserved.

"""Only an attributable human submits engineering work."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import pytest
from agents.scenario_factory.services import SfxPolicyError, SfxRequestContext
from agents.scenario_factory.services.commands import SubmitEngineeringCommand
from agents.scenario_factory.services.operations import _submit_engineering, build_service_layer
from agents.scenario_factory.tests.parity.samples import encode

from scenario_studio_application.tests.serving.lifecycle_support import OPERATOR, TENANT, WORKSPACE, Studio

pytestmark = pytest.mark.unit


def _stored(studio: Studio) -> list[str]:
    # The test doubles expose the stored bytes only through private members.
    return sorted(cast(Any, studio.records)._content._object_storage.objects)


def test_a_system_actor_with_a_bearer_credential_submits_nothing(tmp_path: Path) -> None:
    studio = Studio(tmp_path)
    studio.walk_to("APPROVED")
    studio.plan()
    content = encode({"workspace_id": WORKSPACE, "request": studio.handoff()})
    context = SfxRequestContext(
        door="STUDIO",
        credential="IDP_BEARER",
        actor_kind="SYSTEM",
        tenant_id=TENANT,
        principal_id=OPERATOR,
        workspace_id=WORKSPACE,
    )
    before = _stored(studio)
    command = SubmitEngineeringCommand.model_validate_json(content)

    # The door caps a system actor below L2; the operation itself refuses it as well.
    with pytest.raises(SfxPolicyError) as at_the_door:
        build_service_layer(studio.ports).invoke("sfx.submit_engineering", content, context)
    with pytest.raises(SfxPolicyError) as in_the_operation:
        _submit_engineering(studio.ports, command, context)

    assert at_the_door.value.code == "sfx.policy.authority_exceeded"
    assert in_the_operation.value.code == "sfx.policy.approver_not_attributable"
    assert _stored(studio) == before

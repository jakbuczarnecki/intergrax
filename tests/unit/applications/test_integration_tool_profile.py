# © Artur Czarnecki. All rights reserved.

"""Tests for integration-driven Tier-1 tool profile extension (M-P6-WIRE)."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from intergrax.applications._shared.integration_tool_profile import (
    apply_resolved_integration_tool_guardrails,
    extend_tool_profile_for_integration,
    integration_category_configured,
)
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.providers.security_scanner.trivy.bundle import create_trivy_security_scanner
from intergrax.integrations.registry.presets import harness_sandbox_stack, harness_security_stack
from intergrax.integrations.registry.profile import IntegrationProfile
from intergrax.runtime.integrations.contract_metadata import contract_for_category
from intergrax.tools.providers.message_bus.bundle import MESSAGE_BUS_TOOL_IDS
from intergrax.tools.providers.message_bus.service import (
    MESSAGE_BUS_ENQUEUE_TOOL_ID,
    MESSAGE_BUS_GET_STATUS_TOOL_ID,
    MESSAGE_BUS_PURGE_COMPLETED_TOOL_ID,
)
from intergrax.tools.providers.notify.service import NOTIFY_SCHEDULE_TOOL_ID, NOTIFY_SEND_BATCH_TOOL_ID
from intergrax.tools.providers.records.service import RECORDS_COUNT_TOOL_ID
from intergrax.tools.providers.security.service import SECURITY_SCAN_TOOL_ID
from intergrax.tools.providers.storage.service import STORAGE_EXISTS_TOOL_ID
from intergrax.tools.providers.workflow.service import (
    WORKFLOW_CANCEL_RUN_TOOL_ID,
    WORKFLOW_LIST_RUNS_TOOL_ID,
    WORKFLOW_TRIGGER_TOOL_ID,
)
from intergrax.tools.registry.profile import ToolProfile
from intergrax.tools.registry.wiring import ToolWiringContext

pytestmark = [pytest.mark.unit, pytest.mark.gate]


class _FakeScanner:
    def scan_image(self, image_ref: str):
        return {"target": image_ref, "status": "completed", "findings": []}

    def scan_repo(self, repo_path: str):
        return {"target": repo_path, "status": "completed", "findings": []}

    def health(self) -> bool:
        return True


def test_integration_category_configured_for_instance_binding() -> None:
    profile = IntegrationProfile(security_scanner=create_trivy_security_scanner(client=_FakeScanner()))
    assert integration_category_configured(profile, IntegrationCategory.SECURITY_SCANNER) is True
    assert profile.slug_for_category(IntegrationCategory.SECURITY_SCANNER) is None


@pytest.mark.no_ci
def test_extend_tool_profile_adds_security_and_workflow_tools() -> None:
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    register_default_integrations(override=True)
    profile = harness_security_stack()
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=["rag.retrieve"]), profile)
    assert SECURITY_SCAN_TOOL_ID in tool_profile.enabled


@pytest.mark.no_ci
def test_extend_tool_profile_adds_sandbox_exec_for_host() -> None:
    from intergrax.integrations.providers.sandbox_host.e2b.bundle import create_e2b_sandbox_host
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    register_default_integrations(override=True)

    class _FakeHost:
        def create_session(self) -> dict[str, str]:
            return {"session_id": "s1", "status": "running"}

        def exec(self, session_id: str, command: str) -> dict[str, str]:
            return {"exit_code": 0, "stdout": command, "stderr": ""}

        def upload_artifact(self, session_id: str, *, local_path: str, remote_name: str) -> dict[str, str]:
            return {"artifact_id": remote_name, "uri": "hosted://x"}

        def health(self) -> bool:
            return True

    integration = IntegrationProfile(sandbox_host=create_e2b_sandbox_host(client=_FakeHost()))
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=[]), integration)
    assert "sandbox.exec" in tool_profile.enabled


@pytest.mark.no_ci
def test_harness_sandbox_stack_preset_enables_sandbox_tool_id() -> None:
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    register_default_integrations(override=True)
    profile = harness_sandbox_stack()
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=[]), profile)
    assert "sandbox.exec" in tool_profile.enabled


@pytest.mark.no_ci
def test_workflow_tools_enabled_for_orchestrator_slug() -> None:
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    register_default_integrations(override=True)
    profile = IntegrationProfile(workflow_orchestrator="prefect")
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=[]), profile)
    assert WORKFLOW_TRIGGER_TOOL_ID in tool_profile.enabled
    assert WORKFLOW_LIST_RUNS_TOOL_ID in tool_profile.enabled
    assert WORKFLOW_CANCEL_RUN_TOOL_ID in tool_profile.enabled


@pytest.mark.no_ci
def test_notify_batch_enabled_for_notification_channel() -> None:
    from intergrax.integrations.contracts.shipped_manifests import LOG
    from intergrax.integrations.registry.bootstrap import register_default_integrations

    register_default_integrations(override=True)
    profile = IntegrationProfile(notification_channel=LOG)
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=[]), profile)
    assert NOTIFY_SEND_BATCH_TOOL_ID in tool_profile.enabled
    assert NOTIFY_SCHEDULE_TOOL_ID in tool_profile.enabled


def test_resolved_message_bus_context_adds_all_message_bus_tools() -> None:
    ctx = ToolWiringContext(message_bus=object())
    profile = apply_resolved_integration_tool_guardrails(
        ToolProfile(enabled=[]),
        ctx,
        categories=(IntegrationCategory.MESSAGE_BUS,),
    )
    for tool_id in MESSAGE_BUS_TOOL_IDS:
        assert tool_id in profile.enabled


def test_missing_resolved_message_bus_context_prunes_message_bus_tools() -> None:
    ctx = ToolWiringContext(message_bus=None)
    profile = apply_resolved_integration_tool_guardrails(
        ToolProfile(
            enabled=[
                MESSAGE_BUS_ENQUEUE_TOOL_ID,
                MESSAGE_BUS_GET_STATUS_TOOL_ID,
                "rag.retrieve",
            ]
        ),
        ctx,
        categories=(IntegrationCategory.MESSAGE_BUS,),
    )
    assert MESSAGE_BUS_ENQUEUE_TOOL_ID not in profile.enabled
    assert MESSAGE_BUS_GET_STATUS_TOOL_ID not in profile.enabled
    assert "rag.retrieve" in profile.enabled


def _prebuilt(category: IntegrationCategory) -> object:
    return MagicMock(spec=contract_for_category(category.value))


def test_t10_integration_tools_enabled_for_matching_categories() -> None:
    profile = IntegrationProfile(
        object_storage=_prebuilt(IntegrationCategory.OBJECT_STORAGE),
        document_store=_prebuilt(IntegrationCategory.DOCUMENT_STORE),
        message_bus=_prebuilt(IntegrationCategory.MESSAGE_BUS),
    )
    tool_profile = extend_tool_profile_for_integration(ToolProfile(enabled=[]), profile)
    assert STORAGE_EXISTS_TOOL_ID in tool_profile.enabled
    assert RECORDS_COUNT_TOOL_ID in tool_profile.enabled
    assert MESSAGE_BUS_PURGE_COMPLETED_TOOL_ID in tool_profile.enabled

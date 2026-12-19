# © Artur Czarnecki. All rights reserved.

"""Conversation thread memory limits are operator-configurable through the environment."""

from __future__ import annotations

import pytest

from local_workspace_application.host.settings import LocalWorkspaceBackendSettings

pytestmark = [pytest.mark.unit]


def test_thread_memory_limits_are_read_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOCAL_WORKSPACE_CONVERSATION_THREAD_MEMORY_MAX_MESSAGES", "7")
    monkeypatch.setenv("LOCAL_WORKSPACE_CONVERSATION_THREAD_MEMORY_MAX_BYTES", "2048")
    monkeypatch.setenv("LOCAL_WORKSPACE_CONVERSATION_THREAD_MEMORY_MAX_AGE_SECONDS", "60")

    settings = LocalWorkspaceBackendSettings.from_env()

    assert settings.conversation_thread_memory_max_messages == 7
    assert settings.conversation_thread_memory_max_bytes == 2048
    assert settings.conversation_thread_memory_max_age_seconds == 60

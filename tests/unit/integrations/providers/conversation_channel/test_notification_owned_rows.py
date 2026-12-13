# © Artur Czarnecki. All rights reserved.

"""slack/teams/discord/telegram: one catalog row carrying notification_channel and conversation_channel."""

from __future__ import annotations

import importlib

import pytest
from intergrax.integrations.contracts.base import IntegrationCategory
from intergrax.integrations.registry.bootstrap import (
    register_default_integrations,
    reset_default_integrations_state,
)
from intergrax.integrations.registry.catalog import clear_catalog, get_entry
from intergrax.integrations.registry.factory import resolve

pytestmark = pytest.mark.unit

SLUGS = ("slack", "teams", "discord", "telegram")
_CAMEL = {"slack": "Slack", "teams": "Teams", "discord": "Discord", "telegram": "Telegram"}


@pytest.fixture(autouse=True)
def _fresh_catalog():
    clear_catalog()
    reset_default_integrations_state()
    yield
    clear_catalog()
    reset_default_integrations_state()


def _classes(slug: str):
    conv = importlib.import_module(f"intergrax.integrations.providers.conversation_channel.{slug}.integration")
    notif = importlib.import_module(f"intergrax.integrations.providers.notification_channel.{slug}.integration")
    return (
        getattr(notif, f"{_CAMEL[slug]}NotificationChannelIntegration"),
        getattr(conv, f"{_CAMEL[slug]}ConversationChannelIntegration"),
    )


@pytest.mark.parametrize("slug", SLUGS)
def test_full_bootstrap_row_has_both_categories(slug: str) -> None:
    register_default_integrations(preset="full")
    entry = get_entry(slug)
    assert entry.categories == (
        IntegrationCategory.NOTIFICATION_CHANNEL,
        IntegrationCategory.CONVERSATION_CHANNEL,
    )
    assert {spec.category for spec in entry.contract_specs} == {"notification_channel", "conversation_channel"}


@pytest.mark.parametrize("slug", SLUGS)
def test_resolve_returns_class_per_category(slug: str) -> None:
    register_default_integrations(preset="full")
    notif_cls, conv_cls = _classes(slug)
    notification = resolve(IntegrationCategory.NOTIFICATION_CHANNEL, slug=slug)
    conversation = resolve(IntegrationCategory.CONVERSATION_CHANNEL, slug=slug)
    assert type(notification) is notif_cls
    assert type(conversation) is conv_cls
    assert conversation.enabled is False


@pytest.mark.parametrize("slug", SLUGS)
def test_default_notification_resolution_unchanged_by_conversation(slug: str) -> None:
    register_default_integrations(preset="full")
    after = resolve(IntegrationCategory.NOTIFICATION_CHANNEL, slug=slug)
    notif_cls, _ = _classes(slug)
    assert type(after) is notif_cls
    assert getattr(after, "enabled", False) is False


@pytest.mark.parametrize("slug", SLUGS)
def test_second_bootstrap_with_override_is_idempotent_and_not_nested(slug: str) -> None:
    register_default_integrations(preset="full")
    register_default_integrations(preset="full", override=True)
    entry = get_entry(slug)
    assert entry.categories.count(IntegrationCategory.CONVERSATION_CHANNEL) == 1
    assert len(entry.contract_specs) == 2
    notif_cls, conv_cls = _classes(slug)
    assert type(resolve(IntegrationCategory.NOTIFICATION_CHANNEL, slug=slug)) is notif_cls
    assert type(resolve(IntegrationCategory.CONVERSATION_CHANNEL, slug=slug)) is conv_cls
    module = importlib.import_module(f"intergrax.integrations.providers.conversation_channel.{slug}.register")
    getattr(module, f"register_{slug}_integration")()
    assert len(get_entry(slug).contract_specs) == 2


def test_core_preset_slack_has_conversation_and_others_unaffected() -> None:
    register_default_integrations(preset="core")
    assert get_entry("slack").categories == (
        IntegrationCategory.NOTIFICATION_CHANNEL,
        IntegrationCategory.CONVERSATION_CHANNEL,
    )
    register_default_integrations(preset="core", override=True)
    assert len(get_entry("slack").contract_specs) == 2

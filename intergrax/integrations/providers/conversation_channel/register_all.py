# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Add conversation_channel to the notification-owned rows (slack, teams, discord, telegram)."""

from __future__ import annotations

NOTIFICATION_OWNED_CONVERSATION_SLUGS: tuple[str, ...] = ("slack", "teams", "discord", "telegram")


def register_notification_owned_conversation_integrations(*, override: bool = False) -> None:
    from intergrax.integrations.providers.conversation_channel.discord.register import (
        register_discord_integration,
    )
    from intergrax.integrations.providers.conversation_channel.slack.register import register_slack_integration
    from intergrax.integrations.providers.conversation_channel.teams.register import register_teams_integration
    from intergrax.integrations.providers.conversation_channel.telegram.register import (
        register_telegram_integration,
    )

    register_slack_integration(override=override)
    register_teams_integration(override=override)
    register_discord_integration(override=override)
    register_telegram_integration(override=override)

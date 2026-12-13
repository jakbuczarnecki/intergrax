# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Contribute the slack conversation channel to the ``slack`` catalog row.

The row is owned by ``notification_channel/slack``; this module only adds the
``conversation_channel`` category and contract spec (idempotent).
"""

from __future__ import annotations

from intergrax.integrations.providers.conversation_channel._shared_row import (
    augment_notification_row_with_conversation,
)
from intergrax.integrations.providers.conversation_channel.slack.bundle import (
    create_slack_conversation_channel_integration,
)
from intergrax.integrations.providers.conversation_channel.slack.contract_spec import CONTRACT_SPECS


def register_slack_integration(*, override: bool = False) -> None:
    del override
    from intergrax.integrations.providers.notification_channel.slack.register import (
        register_slack_integration as register_owner,
    )

    augment_notification_row_with_conversation(
        "slack",
        conversation_factory=create_slack_conversation_channel_integration,
        contract_specs=CONTRACT_SPECS,
        register_owner=register_owner,
    )

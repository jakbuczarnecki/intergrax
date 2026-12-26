# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.interaction.contracts import (
    InteractionGetLastInputInput,
    InteractionGetLastInputOutput,
    InteractionGetSessionHistoryInput,
    InteractionGetSessionHistoryOutput,
    InteractionListSessionsInput,
    InteractionListSessionsOutput,
    InteractionPostReplyInput,
    InteractionPostReplyOutput,
)
from intergrax.tools.providers.interaction.service import (
    interaction_get_last_input,
    interaction_get_session_history,
    interaction_list_sessions,
    interaction_post_reply,
)


class InteractionListSessionsHandler(
    RunTenantScopedToolHandler[InteractionListSessionsInput, InteractionListSessionsOutput]
):
    _service = interaction_list_sessions


class InteractionGetLastInputHandler(
    RunTenantScopedToolHandler[InteractionGetLastInputInput, InteractionGetLastInputOutput]
):
    _service = interaction_get_last_input


class InteractionGetSessionHistoryHandler(
    RunTenantScopedToolHandler[InteractionGetSessionHistoryInput, InteractionGetSessionHistoryOutput]
):
    _service = interaction_get_session_history


class InteractionPostReplyHandler(RunTenantScopedToolHandler[InteractionPostReplyInput, InteractionPostReplyOutput]):
    _service = interaction_post_reply

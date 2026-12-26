# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.message_bus.contracts import (
    MessageBusCancelInput,
    MessageBusCancelOutput,
    MessageBusEnqueueInput,
    MessageBusEnqueueOutput,
    MessageBusGetResultInput,
    MessageBusGetResultOutput,
    MessageBusGetStatusInput,
    MessageBusGetStatusOutput,
    MessageBusListTasksInput,
    MessageBusListTasksOutput,
    MessageBusPurgeCompletedInput,
    MessageBusPurgeCompletedOutput,
)
from intergrax.tools.providers.message_bus.service import (
    message_bus_cancel_for_run,
    message_bus_enqueue,
    message_bus_get_result_for_run,
    message_bus_get_status_for_run,
    message_bus_list_tasks_for_run,
    message_bus_purge_completed_for_run,
)


class MessageBusEnqueueHandler(ServiceToolHandler[MessageBusEnqueueInput, MessageBusEnqueueOutput]):
    _service = message_bus_enqueue


class MessageBusGetStatusHandler(RunTenantScopedToolHandler[MessageBusGetStatusInput, MessageBusGetStatusOutput]):
    _service = message_bus_get_status_for_run


class MessageBusGetResultHandler(RunTenantScopedToolHandler[MessageBusGetResultInput, MessageBusGetResultOutput]):
    _service = message_bus_get_result_for_run


class MessageBusListTasksHandler(RunTenantScopedToolHandler[MessageBusListTasksInput, MessageBusListTasksOutput]):
    _service = message_bus_list_tasks_for_run


class MessageBusCancelHandler(RunTenantScopedToolHandler[MessageBusCancelInput, MessageBusCancelOutput]):
    _service = message_bus_cancel_for_run


class MessageBusPurgeCompletedHandler(
    RunTenantScopedToolHandler[MessageBusPurgeCompletedInput, MessageBusPurgeCompletedOutput]
):
    _service = message_bus_purge_completed_for_run

# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.notify.contracts import (
    NotifyCancelScheduledInput,
    NotifyCancelScheduledOutput,
    NotifyDispatchDueInput,
    NotifyDispatchDueOutput,
    NotifyListScheduledInput,
    NotifyListScheduledOutput,
    NotifyScheduleInput,
    NotifyScheduleOutput,
    NotifySendBatchInput,
    NotifySendBatchOutput,
    NotifySendInput,
    NotifySendOutput,
)
from intergrax.tools.providers.notify.service import (
    notify_cancel_scheduled_for_run,
    notify_dispatch_due_for_run,
    notify_list_scheduled_for_run,
    notify_schedule_for_run,
    notify_send_batch_for_run,
    notify_send_for_run,
)


class NotifySendHandler(RunTenantScopedToolHandler[NotifySendInput, NotifySendOutput]):
    _service = notify_send_for_run


class NotifySendBatchHandler(RunTenantScopedToolHandler[NotifySendBatchInput, NotifySendBatchOutput]):
    _service = notify_send_batch_for_run


class NotifyScheduleHandler(RunTenantScopedToolHandler[NotifyScheduleInput, NotifyScheduleOutput]):
    _service = notify_schedule_for_run


class NotifyListScheduledHandler(RunTenantScopedToolHandler[NotifyListScheduledInput, NotifyListScheduledOutput]):
    _service = notify_list_scheduled_for_run


class NotifyCancelScheduledHandler(RunTenantScopedToolHandler[NotifyCancelScheduledInput, NotifyCancelScheduledOutput]):
    _service = notify_cancel_scheduled_for_run


class NotifyDispatchDueHandler(RunTenantScopedToolHandler[NotifyDispatchDueInput, NotifyDispatchDueOutput]):
    _service = notify_dispatch_due_for_run

# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantBoundToolHandler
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
    notify_cancel_scheduled,
    notify_dispatch_due,
    notify_list_scheduled,
    notify_schedule,
    notify_send,
    notify_send_batch,
)


class NotifySendHandler(RunTenantBoundToolHandler[NotifySendInput, NotifySendOutput]):
    _service = notify_send


class NotifySendBatchHandler(RunTenantBoundToolHandler[NotifySendBatchInput, NotifySendBatchOutput]):
    _service = notify_send_batch


class NotifyScheduleHandler(RunTenantBoundToolHandler[NotifyScheduleInput, NotifyScheduleOutput]):
    _service = notify_schedule


class NotifyListScheduledHandler(RunTenantBoundToolHandler[NotifyListScheduledInput, NotifyListScheduledOutput]):
    _service = notify_list_scheduled


class NotifyCancelScheduledHandler(RunTenantBoundToolHandler[NotifyCancelScheduledInput, NotifyCancelScheduledOutput]):
    _service = notify_cancel_scheduled


class NotifyDispatchDueHandler(RunTenantBoundToolHandler[NotifyDispatchDueInput, NotifyDispatchDueOutput]):
    _service = notify_dispatch_due

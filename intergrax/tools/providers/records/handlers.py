# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations  # noqa: I001

from dataclasses import replace

from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RUN_TENANT_MISSING, RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.records.contracts import (
    RecordsDeleteInput,
    RecordsDeleteOutput,
    RecordsDescribeCollectionInput,
    RecordsDescribeCollectionOutput,
    RecordsCountInput,
    RecordsCountOutput,
    RecordsGetInput,
    RecordsGetOutput,
    RecordsPutInput,
    RecordsPutOutput,
    RecordsQueryInput,
    RecordsQueryOutput,
)
from intergrax.tools.providers.records.service import (
    records_count,
    records_delete,
    records_describe_collection,
    records_get,
    records_put,
    records_query,
)
from intergrax.tools.tool_executor import InModelT, OutModelT


class _RunTenantPartitionHandler(ServiceToolHandler[InModelT, OutModelT]):
    """The partitions reached are the run tenant's; a call without a run tenant is refused."""

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        run_tenant = (request.run_tenant_id or "").strip()
        if not run_tenant:
            raise RunTenantRefusedError(RUN_TENANT_MISSING)
        service = type(self)._service
        ctx = replace(effective_wiring_for_request(request, self._ctx), tenant_id=run_tenant, run_tenant_id=run_tenant)
        return service(ctx, request.input)


class RecordsGetHandler(_RunTenantPartitionHandler[RecordsGetInput, RecordsGetOutput]):
    _service = records_get


class RecordsPutHandler(_RunTenantPartitionHandler[RecordsPutInput, RecordsPutOutput]):
    _service = records_put


class RecordsDeleteHandler(_RunTenantPartitionHandler[RecordsDeleteInput, RecordsDeleteOutput]):
    _service = records_delete


class RecordsQueryHandler(_RunTenantPartitionHandler[RecordsQueryInput, RecordsQueryOutput]):
    _service = records_query


class RecordsDescribeCollectionHandler(
    _RunTenantPartitionHandler[RecordsDescribeCollectionInput, RecordsDescribeCollectionOutput]
):
    _service = records_describe_collection


class RecordsCountHandler(_RunTenantPartitionHandler[RecordsCountInput, RecordsCountOutput]):
    _service = records_count

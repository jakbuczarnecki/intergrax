# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.integrations.relational_store_execution_adapter import RelationalStoreExecutionAdapter
from intergrax.tools.core.handler import ServiceToolHandler
from intergrax.tools.core.run_tenant_handler import RunTenantRefusedError
from intergrax.tools.execution_models import ToolExecutionRequest
from intergrax.tools.invocation_wiring_adapter import effective_wiring_for_request
from intergrax.tools.providers.database.contracts import (
    DatabaseDescribeSchemaInput,
    DatabaseDescribeSchemaOutput,
    DatabaseExecuteInput,
    DatabaseExecuteOutput,
    DatabaseQueryInput,
    DatabaseQueryOutput,
)
from intergrax.tools.providers.database.service import database_describe_schema, database_execute, database_query
from intergrax.tools.tool_executor import InModelT, OutModelT

DATABASE_PROFILE_STORE_NOT_TENANT_BOUND = "database_profile_store_not_tenant_bound"


class _InvocationBoundSqlHandler(ServiceToolHandler[InModelT, OutModelT]):
    """Raw SQL runs only on a configured, tenant-checked port, never on the platform's profile store."""

    def execute(self, request: ToolExecutionRequest[InModelT]) -> OutModelT:
        port = effective_wiring_for_request(request, self._ctx).relational_store_execution
        if isinstance(port, RelationalStoreExecutionAdapter):
            raise RunTenantRefusedError(DATABASE_PROFILE_STORE_NOT_TENANT_BOUND)
        return super().execute(request)


class DatabaseQueryHandler(_InvocationBoundSqlHandler[DatabaseQueryInput, DatabaseQueryOutput]):
    _service = database_query


class DatabaseExecuteHandler(_InvocationBoundSqlHandler[DatabaseExecuteInput, DatabaseExecuteOutput]):
    _service = database_execute


class DatabaseDescribeSchemaHandler(ServiceToolHandler[DatabaseDescribeSchemaInput, DatabaseDescribeSchemaOutput]):
    _service = database_describe_schema

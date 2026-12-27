# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.records.contracts import (
    RecordsCountInput,
    RecordsCountOutput,
    RecordsDeleteInput,
    RecordsDeleteOutput,
    RecordsDescribeCollectionInput,
    RecordsDescribeCollectionOutput,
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


class RecordsGetHandler(RunTenantScopedToolHandler[RecordsGetInput, RecordsGetOutput]):
    _service = records_get


class RecordsPutHandler(RunTenantScopedToolHandler[RecordsPutInput, RecordsPutOutput]):
    _service = records_put


class RecordsDeleteHandler(RunTenantScopedToolHandler[RecordsDeleteInput, RecordsDeleteOutput]):
    _service = records_delete


class RecordsQueryHandler(RunTenantScopedToolHandler[RecordsQueryInput, RecordsQueryOutput]):
    _service = records_query


class RecordsDescribeCollectionHandler(
    RunTenantScopedToolHandler[RecordsDescribeCollectionInput, RecordsDescribeCollectionOutput]
):
    _service = records_describe_collection


class RecordsCountHandler(RunTenantScopedToolHandler[RecordsCountInput, RecordsCountOutput]):
    _service = records_count

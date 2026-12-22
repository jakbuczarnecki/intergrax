# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.sandbox.contracts import (
    BrowserRunInput,
    BrowserRunOutput,
    CodeExecInput,
    SandboxExecOutput,
    SandboxListOperationsInput,
    SandboxListOperationsOutput,
    ScriptRunInput,
)
from intergrax.tools.providers.sandbox.extended_service import (
    browser_run,
    code_exec,
    sandbox_list_operations,
    script_run,
)


class CodeExecHandler(RunTenantScopedToolHandler[CodeExecInput, SandboxExecOutput]):
    _service = code_exec


class ScriptRunHandler(RunTenantScopedToolHandler[ScriptRunInput, SandboxExecOutput]):
    _service = script_run


class BrowserRunHandler(RunTenantScopedToolHandler[BrowserRunInput, BrowserRunOutput]):
    _service = browser_run


class SandboxListOperationsHandler(RunTenantScopedToolHandler[SandboxListOperationsInput, SandboxListOperationsOutput]):
    _service = sandbox_list_operations

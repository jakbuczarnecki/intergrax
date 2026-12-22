# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations

from intergrax.tools.core.run_tenant_handler import RunTenantScopedToolHandler
from intergrax.tools.providers.sandbox.contracts import SandboxExecInput, SandboxExecOutput
from intergrax.tools.providers.sandbox.service import sandbox_exec


class SandboxExecHandler(RunTenantScopedToolHandler[SandboxExecInput, SandboxExecOutput]):
    _service = sandbox_exec

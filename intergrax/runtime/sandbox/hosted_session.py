# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""Remote sandbox session bridge for ``SandboxHostBackend`` integrations."""

from __future__ import annotations

import shlex
import time
from uuid import uuid4

from intergrax.integrations.contracts.sandbox_host import SandboxHostBackend, SandboxSessionTeardown
from intergrax.runtime.sandbox.contracts import (
    SandboxSecurityCapabilities,
    SandboxSecurityCapable,
    SandboxSecurityConfigurable,
    SandboxSecurityRequirements,
    SandboxSessionSecurityEvidenceProvider,
)
from intergrax.runtime.sandbox.execution_environment import FilesystemAccess, ProcessExecution
from intergrax.runtime.sandbox.models import SandboxAuditEntry, SandboxExecutionResult
from intergrax.runtime.sandbox.sandbox_runtime import DEFAULT_SANDBOX_OPERATIONS
from intergrax.utils.time_provider import SystemTimeProvider

# Lab-only defaults for non-strict hosts without a composition tenant (Q-TEN-12).
LAB_ONLY_HOSTED_SANDBOX_TENANT_ID = "harness"
LAB_ONLY_HOSTED_SANDBOX_TASK_ID = "bootstrap"


class HostedSandboxTenantRequiredError(ValueError):
    """Raised when a fail-closed host must not open an untenanted hosted sandbox session."""


def _require_non_blank_label(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-blank string")
    return stripped


class HostedSandboxSession:
    """
    Cloud sandbox session delegating operations to ``SandboxHostBackend``.

    Maps local allowlisted operations to remote shell commands.
    """

    def __init__(
        self,
        *,
        session_id: str,
        backend: SandboxHostBackend,
        tenant_id: str,
        task_id: str,
        allowed_operations: frozenset[str] | None = None,
        security_capabilities: SandboxSecurityCapabilities | None = None,
    ) -> None:
        self.session_id = session_id
        self.tenant_id = _require_non_blank_label(tenant_id, field_name="tenant_id")
        self.task_id = _require_non_blank_label(task_id, field_name="task_id")
        self._backend = backend
        self._allowed_operations = allowed_operations or DEFAULT_SANDBOX_OPERATIONS
        self._security_capabilities = security_capabilities
        self._audit: list[SandboxAuditEntry] = []
        self._cancelled = False
        self._closed = False

    @classmethod
    def open(
        cls,
        backend: SandboxHostBackend,
        *,
        tenant_id: str,
        task_id: str,
        allowed_operations: frozenset[str] | None = None,
        security_requirements: SandboxSecurityRequirements | None = None,
    ) -> HostedSandboxSession | None:
        """Open a hosted session; return ``None`` when allowlist policy cannot be admitted.

        A host that takes security requirements gets them for ``deny`` as well as for ``allowlist``.
        Any other host opens a plain session for ``deny``; its evidence stays unknown, and a
        consumer that needs the denial must refuse the session.
        """
        tenant_id = _require_non_blank_label(tenant_id, field_name="tenant_id")
        task_id = _require_non_blank_label(task_id, field_name="task_id")
        security_capabilities: SandboxSecurityCapabilities | None = None
        if security_requirements is not None and isinstance(backend, SandboxSecurityConfigurable):
            session = backend.create_session_with_security(security_requirements)
            if isinstance(backend, SandboxSessionSecurityEvidenceProvider):
                security_capabilities = backend.session_security_capabilities(session.session_id)
        elif security_requirements is not None and security_requirements.network_egress == "allowlist":
            return None
        else:
            session = backend.create_session()
        return cls(
            session_id=session.session_id,
            backend=backend,
            tenant_id=tenant_id,
            task_id=task_id,
            allowed_operations=allowed_operations,
            security_capabilities=security_capabilities,
        )

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def security_capabilities(self) -> SandboxSecurityCapabilities:
        """Return trusted substrate security capability evidence."""
        if self._security_capabilities is not None:
            return self._security_capabilities
        backend = self._backend
        if isinstance(backend, SandboxSecurityCapable):
            return backend.security_capabilities()
        ops = frozenset(self._allowed_operations)
        exec_supported = "run_python" in ops or "run_script" in ops or "echo" in ops
        workspace_write = "write_file" in ops
        return SandboxSecurityCapabilities(
            isolation_tier="cloud",
            provider_id=f"hosted:{self.session_id}",
            network_egress_deny_enforced=None,
            network_egress_allowlist_enforced=None,
            enforced_network_hosts=None,
            supports_sandboxed_exec=exec_supported,
            supports_workspace_write=workspace_write,
            filesystem_access=(FilesystemAccess.WORKSPACE_WRITE if workspace_write else FilesystemAccess.READ_ONLY),
            process_execution=(ProcessExecution.SANDBOXED if exec_supported else ProcessExecution.DENIED),
        )

    def cancel(self) -> None:
        self._cancelled = True

    def close(self) -> bool:
        """End the session at its provider; ``False`` when the host has no teardown.

        No operation runs afterwards. A failed teardown raises and can be tried again.
        """
        self._cancelled = True
        if self._closed:
            return True
        backend = self._backend
        if not isinstance(backend, SandboxSessionTeardown):
            return False
        backend.destroy_session(self.session_id)
        self._closed = True
        return True

    def execute(self, operation: str, payload: dict | None = None) -> SandboxExecutionResult:
        started = time.perf_counter()
        payload = dict(payload or {})
        entry_id = f"sbox_audit_{uuid4().hex[:10]}"
        started_at = SystemTimeProvider.utc_now().isoformat()

        if self._cancelled:
            entry = SandboxAuditEntry(
                entry_id=entry_id,
                operation=operation,
                status="cancelled",
                started_at_utc=started_at,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error="sandbox_cancelled",
            )
            self._audit.append(entry)
            return SandboxExecutionResult(success=False, error="sandbox_cancelled", audit_entry=entry)

        if operation not in self._allowed_operations:
            entry = SandboxAuditEntry(
                entry_id=entry_id,
                operation=operation,
                status="denied",
                started_at_utc=started_at,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=f"operation_not_allowed:{operation}",
            )
            self._audit.append(entry)
            return SandboxExecutionResult(
                success=False,
                error=f"operation_not_allowed:{operation}",
                audit_entry=entry,
            )

        try:
            command = self._command_for_operation(operation, payload)
            remote = self._backend.exec(self.session_id, command)
            output = {
                "stdout": remote.stdout,
                "stderr": remote.stderr,
                "exit_code": remote.exit_code,
            }
            if operation == "echo":
                output["message"] = remote.stdout.strip()
            success = remote.exit_code == 0
            error = "" if success else remote.stderr or f"remote_exit_code:{remote.exit_code}"
        except Exception as exc:  # noqa: BLE001 — sandbox boundary
            entry = SandboxAuditEntry(
                entry_id=entry_id,
                operation=operation,
                status="failed",
                started_at_utc=started_at,
                duration_ms=int((time.perf_counter() - started) * 1000),
                error=str(exc),
            )
            self._audit.append(entry)
            return SandboxExecutionResult(success=False, error=str(exc), audit_entry=entry)

        entry = SandboxAuditEntry(
            entry_id=entry_id,
            operation=operation,
            status="success" if success else "failed",
            started_at_utc=started_at,
            duration_ms=int((time.perf_counter() - started) * 1000),
            error=error if not success else "",
        )
        self._audit.append(entry)
        return SandboxExecutionResult(success=success, output=output, error=error, audit_entry=entry)

    def _command_for_operation(self, operation: str, payload: dict[str, object]) -> str:
        if operation == "echo":
            message = str(payload.get("message", ""))
            return f"echo {shlex.quote(message)}"
        if operation == "write_file":
            rel = str(payload.get("path", ""))
            content = str(payload.get("content", ""))
            quoted_path = shlex.quote(rel)
            quoted_content = shlex.quote(content)
            return f"mkdir -p $(dirname {quoted_path}) && printf %s {quoted_content} > {quoted_path}"
        if operation == "read_file":
            rel = str(payload.get("path", ""))
            return f"cat {shlex.quote(rel)}"
        if operation == "list_files":
            return "find . -type f | sort"
        if operation == "run_python":
            code = str(payload.get("code", ""))
            return f"python3 -c {shlex.quote(code)}"
        if operation == "run_script":
            script = str(payload.get("script", ""))
            return f"python3 -c {shlex.quote(script)}"
        raise ValueError(f"unsupported operation: {operation}")

# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

"""E2B sandbox host integration (INTEGRATIONS-2D · INTEGRATIONS-2E runtime cutover)."""

from __future__ import annotations

from intergrax.integrations.contracts.base import IntegrationConfigurationError
from intergrax.integrations.contracts.sandbox_host import (
    SandboxHostBackend,
    SandboxSession,
    SandboxSessionTeardown,
)
from intergrax.integrations.providers.sandbox_host.e2b.config import E2bSandboxHostConfig
from intergrax.runtime.integrations.categories._base import CategoryIntegrationConfig
from intergrax.runtime.integrations.categories.devops import SandboxHostIntegrationContract
from intergrax.runtime.sandbox.contracts import (
    SandboxSecurityConfigurable,
    SandboxSecurityRequirements,
    SandboxSessionSecurityEvidenceProvider,
)
from pydantic import PrivateAttr

E2B_SANDBOX_HOST_PROVIDER_ID = "e2b"


class E2bSandboxHostIntegrationConfig(E2bSandboxHostConfig, CategoryIntegrationConfig):
    """Typed config for E2B sandbox host integration."""

    pass


E2bSandboxHostClient = SandboxHostBackend


class E2bSandboxHostIntegration(SandboxHostIntegrationContract):
    """
    Single public E2B sandbox host entrypoint.

    Legacy catalog factory (create_e2b_sandbox_host) owns catalog behavior; legacy factories use from_client().
    """

    config: E2bSandboxHostIntegrationConfig = E2bSandboxHostIntegrationConfig()
    _client: E2bSandboxHostClient | None = PrivateAttr(default=None)

    def create_session(self):
        return self._require_client().create_session()

    def create_session_with_security(
        self,
        requirements: SandboxSecurityRequirements,
    ) -> SandboxSession:
        client = self._require_client()
        if not isinstance(client, SandboxSecurityConfigurable):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} client does not support sandbox security configuration",
            )
        return client.create_session_with_security(requirements)

    def session_security_capabilities(self, session_id: str):
        client = self._require_client()
        if not isinstance(client, SandboxSessionSecurityEvidenceProvider):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} client does not provide session security evidence",
            )
        return client.session_security_capabilities(session_id)

    def exec(self, session_id, command):
        return self._require_client().exec(session_id, command)

    def upload_artifact(self, session_id, local_path, remote_name):
        return self._require_client().upload_artifact(session_id, local_path=local_path, remote_name=remote_name)

    def destroy_session(self, session_id: str) -> None:
        client = self._require_client()
        if not isinstance(client, SandboxSessionTeardown):
            raise IntegrationConfigurationError(
                f"{type(self).__name__} client does not support session teardown",
            )
        client.destroy_session(session_id)

    def _require_client(self) -> SandboxHostBackend:
        if self._client is None:
            raise IntegrationConfigurationError(
                f"{type(self).__name__} requires a catalog client for operations",
            )
        return self._client

    @classmethod
    def from_client(
        cls,
        client: E2bSandboxHostClient,
        *,
        enabled: bool = False,
    ) -> E2bSandboxHostIntegration:
        integration = cls.for_provider(
            provider_id=E2B_SANDBOX_HOST_PROVIDER_ID,
            display_name="E2B",
            config=E2bSandboxHostIntegrationConfig(enabled=enabled),
        )
        integration._client = client
        return integration

    @property
    def client(self) -> E2bSandboxHostClient | None:
        return self._client


SandboxHostBackend.register(E2bSandboxHostIntegration)
SandboxSecurityConfigurable.register(E2bSandboxHostIntegration)
SandboxSessionSecurityEvidenceProvider.register(E2bSandboxHostIntegration)
SandboxSessionTeardown.register(E2bSandboxHostIntegration)

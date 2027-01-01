# © Artur Czarnecki. All rights reserved.

"""SFP-S9-03: the guarded channel of one read-only connection.

Every call checks the platform connection again, takes a rate slot, pins an admitted address and resolves
the credential only for the request. A cause a person must act on stops the channel.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Final

from intergrax.contracts.sandbox_network_egress import NetworkEgressAllowlist
from intergrax.distributed.contracts.rate_limiter import DistributedRateLimiter
from intergrax.integrations.contracts.credential import (
    CredentialNotFoundError,
    CredentialRef,
    CredentialResolutionContext,
    CredentialResolutionError,
    CredentialResolver,
    CredentialScopeMismatchError,
)
from intergrax.runtime.vendor_knowledge.tenant_connections import (
    TenantConnection,
    TenantConnectionAdministrativeStatus,
    TenantConnectionRepository,
)

from .connection_egress import (
    AddressAdmission,
    ConnectionRefused,
    Endpoint,
    HostResolver,
    is_public_address,
    pinned_address,
    resolve_host,
)
from .connection_http import Answer, Failure, carries_credential, exchange

#: Causes that end the session: asking again cannot help until a person acted.
_STOPPING: Final = frozenset(
    {
        "sfx.connection.revoked",
        "sfx.connection.disabled",
        "sfx.connection.changed",
        "sfx.connector.credential_revoked",
        "sfx.connector.credential_refused",
        "sfx.connector.access_refused",
    }
)


@dataclass(frozen=True, slots=True)
class ConnectionPlatform:
    """What the composition hands in. Without an allowlist entry nothing is reachable."""

    connections: TenantConnectionRepository
    credentials: CredentialResolver
    rate_limiter: DistributedRateLimiter
    allowlist: Sequence[str] = ()
    resolver: HostResolver = resolve_host
    admit_address: AddressAdmission = is_public_address
    timeout_seconds: float = 10.0


class ConnectionLink:
    """The guarded channel to one system; holds no credential."""

    def __init__(
        self, platform: ConnectionPlatform, connection: TenantConnection, endpoint: Endpoint, calls_per_minute: int
    ) -> None:
        self._platform = platform
        self._connection = connection
        self._endpoint = endpoint
        self._calls_per_minute = calls_per_minute
        self._stopped: Failure | None = None

    def _current(self) -> None:
        now = self._platform.connections.get(
            tenant_id=self._connection.tenant_id, connection_ref=self._connection.connection_ref
        )
        if now is None or now.administrative_status is TenantConnectionAdministrativeStatus.REVOKED:
            raise ConnectionRefused("sfx.connection.revoked", "the connection was revoked; the run stops")
        if now.administrative_status is not TenantConnectionAdministrativeStatus.ACTIVE:
            raise ConnectionRefused("sfx.connection.disabled", "the connection is disabled; enable it and start again")
        if now.configuration_version != self._connection.configuration_version:
            raise ConnectionRefused("sfx.connection.changed", "the connection changed; qualify it again")

    def _take_slot(self) -> None:
        result = self._platform.rate_limiter.acquire(
            tenant_id=self._connection.tenant_id,
            key=f"sfx.connection:{self._connection.connection_ref}",
            capacity=self._calls_per_minute,
            refill_rate_per_second=self._calls_per_minute / 60.0,
        )
        if not result.allowed:
            raise ConnectionRefused(
                "sfx.connector.rate_limited",
                f"the call limit of the connection is used up; retry after {result.retry_after_seconds:.1f} s",
            )

    def _authenticated(self, address: str, method: str, path: str, query: Mapping[str, str]) -> Answer | Failure:
        """The only frame that holds the credential; it raises nothing of its own."""
        reference = CredentialRef(
            provider_id=self._connection.provider_id,
            secret_path=self._connection.credential_ref,
            tenant_id=self._connection.tenant_id,
        )
        context = CredentialResolutionContext(
            tenant_id=self._connection.tenant_id,
            operation="sfx.connection.read",
            integration_id=self._connection.connection_ref,
            target_scope=NetworkEgressAllowlist(hosts=(self._endpoint.host,)),
        )
        try:
            resolved = self._platform.credentials.resolve(reference, context=context)
        except CredentialNotFoundError:
            return Failure("sfx.connector.credential_revoked", "the secret reference resolves to nothing any more")
        except CredentialScopeMismatchError:
            return Failure("sfx.connector.credential_scope", "the secret reference belongs to another tenant or scope")
        except CredentialResolutionError:
            return Failure("sfx.connector.credential_unavailable", "the secrets store does not answer")
        return exchange(self._endpoint, address, method, path, query, resolved.value, self._platform.timeout_seconds)

    def send(self, method: str, resource: str, query: Mapping[str, str]) -> Answer:
        if self._stopped is not None:
            raise ConnectionRefused(self._stopped.code, self._stopped.message)
        try:
            self._current()
            self._take_slot()
            address = pinned_address(self._endpoint, self._platform.resolver, self._platform.admit_address)
            outcome = self._authenticated(address, method, self._endpoint.path(resource), query)
            if isinstance(outcome, Failure):
                raise ConnectionRefused(outcome.code, outcome.message)
            if outcome.status == 401:
                # The answer may repeat the credential: no frame of a raised refusal keeps it.
                del outcome
                raise ConnectionRefused(
                    "sfx.connector.credential_refused",
                    "the system refuses the credential (expired or revoked); its owner renews it",
                )
        except ConnectionRefused as refusal:
            self._stop_on(refusal)
            raise
        return outcome

    def _stop_on(self, refusal: ConnectionRefused) -> None:
        if refusal.code in _STOPPING:
            self._stopped = Failure(refusal.code, str(refusal).partition(": ")[2])

    def leaks(self, text: str) -> bool:
        """Whether ``text`` carries the credential; used before a record is returned."""
        reference = CredentialRef(
            provider_id=self._connection.provider_id,
            secret_path=self._connection.credential_ref,
            tenant_id=self._connection.tenant_id,
        )
        context = CredentialResolutionContext(tenant_id=self._connection.tenant_id, operation="sfx.connection.read")
        found = True
        try:
            found = carries_credential(text, self._platform.credentials.resolve(reference, context=context).value)
        except CredentialResolutionError:
            found = True
        return found

    def read(self, resource: str, cursor: str | None) -> object:
        answer = self.send("GET", resource, {} if cursor is None else {"cursor": cursor})
        status = answer.status
        document: object = None
        readable = False
        if status == 200:
            try:
                document = json.loads(answer.body)
                readable = True
            except (ValueError, RecursionError):
                readable = False
        # The answer may repeat the credential: no frame of a raised refusal keeps it.
        del answer
        if status != 200:
            refusal = ConnectionRefused(*_read_status(status))
            self._stop_on(refusal)
            raise refusal
        if not readable:
            raise ConnectionRefused("sfx.connector.answer_malformed", "the answer is not JSON")
        return document


def _read_status(status: int) -> tuple[str, str]:
    if status == 403:
        return "sfx.connector.access_refused", "the credential may not read this; its owner checks the scope"
    if status == 429:
        return "sfx.connector.rate_limited", "the system says the call limit is reached; retry later"
    if 300 <= status < 400:
        return "sfx.connector.redirect_refused", "the system redirects; redirects are not followed"
    if status >= 500:
        return "sfx.connector.server_error", f"the system failed with status {status}"
    return "sfx.connector.unexpected_status", f"the system answered with status {status}"

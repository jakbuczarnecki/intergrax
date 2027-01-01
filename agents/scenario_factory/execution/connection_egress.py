# © Artur Czarnecki. All rights reserved.

"""Where a read-only connection may go (SFP-S9-03): an explicit allowlist, compared after URL parsing.

The platform owns the canonical host form (``parse_network_egress_host``). No platform contract enforces
an allowlist on a connector's HTTP call together with the address a name resolves to (missing owner:
platform connector egress enforcement), so the factory states that rule here. Nothing is reachable by
default, an IP literal is never a host, and every resolved address must be admitted; the call then goes
to exactly that address, so a second lookup cannot redirect it.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from urllib.parse import urlsplit

from intergrax.contracts.sandbox_network_egress import (
    NetworkEgressHost,
    NetworkEgressScopeError,
    parse_network_egress_host,
)

from .write_ports import ConnectorError

Address = ipaddress.IPv4Address | ipaddress.IPv6Address
HostResolver = Callable[[str, int], tuple[str, ...]]
AddressAdmission = Callable[[Address], bool]

PATH_PATTERN = r"^/[A-Za-z0-9._~/-]*$"
_NUMERIC_LABEL = re.compile(r"0x[0-9a-f]*|[0-9]+")
_MAX_URL = 2048
# IPv6 ranges that carry an IPv4 address inside, which ``is_global`` does not look at.
_EMBEDDING = tuple(ipaddress.ip_network(item) for item in ("64:ff9b::/96", "64:ff9b:1::/48", "2002::/16"))


class ConnectionRefused(ConnectorError):
    """A read-only connection, or one call on it, was refused; ``code`` is stable."""


@dataclass(frozen=True, slots=True)
class Endpoint:
    """A parsed base address; never built from unparsed text."""

    host: NetworkEgressHost
    base_path: str

    def path(self, resource: str) -> str:
        return self.base_path.rstrip("/") + resource

    def described(self) -> str:
        return f"{self.host.scheme}://{self.host.hostname}:{self.host.port}{self.base_path}"


def _invalid(message: str) -> ConnectionRefused:
    # The refused text may carry a credential (userinfo, query), so it is never echoed.
    return ConnectionRefused("sfx.connection.endpoint_invalid", message)


def parse_endpoint(url: str) -> Endpoint:
    """``scheme://host[:port][/path]`` with a DNS name; anything else is refused."""
    if len(url) > _MAX_URL or "\\" in url or any(char <= " " or char == "\x7f" for char in url):
        raise _invalid("the address holds spaces, control characters or a backslash, or is too long")
    if "?" in url or "#" in url:
        raise _invalid("the address must have no query and no fragment")
    parts = None
    port: int | None = None
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        parts = None
    if parts is None or parts.scheme not in ("http", "https") or not parts.hostname:
        raise _invalid("give scheme://host[:port][/path] with http or https and a valid port")
    if "@" in parts.netloc or "%" in parts.netloc:
        raise _invalid("the address must carry no user name, password or escape in the host")
    if ".." in parts.path or (parts.path and not re.fullmatch(PATH_PATTERN, parts.path)):
        raise _invalid("the path may hold plain segments only")
    host: NetworkEgressHost | None = None
    try:
        host = parse_network_egress_host({"scheme": parts.scheme, "hostname": parts.hostname, "port": port})
    except NetworkEgressScopeError:
        host = None
    if host is None or ":" in host.hostname or _NUMERIC_LABEL.fullmatch(host.hostname.rpartition(".")[2]):
        raise _invalid("the host must be a public DNS name; IP literals and local names are refused")
    return Endpoint(host=host, base_path=parts.path)


def require_allowlisted(endpoint: Endpoint, allowlist: Sequence[str]) -> None:
    """Scheme, host and port must equal one entry; an empty allowlist admits nothing."""
    allowed = [parse_endpoint(entry) for entry in allowlist]
    if any(entry.base_path not in ("", "/") for entry in allowed):
        raise _invalid("an allowlist entry names scheme, host and port only")
    if endpoint.host not in {entry.host for entry in allowed}:
        raise ConnectionRefused(
            "sfx.connection.egress_denied",
            "the address of the connection is not on the allowlist; add its scheme, host and port to it",
        )


def is_public_address(address: Address) -> bool:
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            address = address.ipv4_mapped
        elif any(address in network for network in _EMBEDDING):
            return False
    return address.is_global and not address.is_multicast and not address.is_reserved


def resolve_host(hostname: str, port: int) -> tuple[str, ...]:
    return tuple(sorted({str(item[4][0]) for item in socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)}))


def pinned_address(endpoint: Endpoint, resolver: HostResolver, admit: AddressAdmission) -> str:
    """The one address to call, after every address of the name was admitted."""
    texts: tuple[str, ...] = ()
    try:
        texts = resolver(endpoint.host.hostname, endpoint.host.port)
    except OSError:
        texts = ()
    if not texts:
        raise ConnectionRefused("sfx.connector.unreachable", "the host name does not resolve; check the name")
    addresses: list[Address] = []
    try:
        addresses = [ipaddress.ip_address(text) for text in texts]
    except ValueError:
        addresses = []
    if not addresses or not all(admit(address) for address in addresses):
        raise ConnectionRefused(
            "sfx.connection.address_denied",
            "the host name resolves to an address that is not public; such a system is not called",
        )
    if endpoint.host.scheme == "http" and not all(address.is_loopback for address in addresses):
        raise ConnectionRefused(
            "sfx.connection.plaintext_refused", "a credential is sent over https only; use an https address"
        )
    return texts[0]

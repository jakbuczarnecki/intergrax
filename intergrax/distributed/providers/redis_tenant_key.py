# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.

from __future__ import annotations


def escape_tenant_key_part(tenant_id: str) -> str:
    """Escape the tenant segment of a Redis key ("%" first, then ":").

    The first ":" after the prefix then always ends the tenant part, so the
    (tenant, key) -> Redis key mapping is injective. Tenant ids without ":" or
    "%" are returned unchanged, so their historical keys stay byte-identical.
    """
    return tenant_id.replace("%", "%25").replace(":", "%3A")

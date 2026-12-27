# © Artur Czarnecki. All rights reserved.

"""Secret refusal for intake, on the platform detector ``intergrax.core.security.secret_safety``."""

from __future__ import annotations

from intergrax.core.security.secret_safety import (
    SecretSafetyValidationError,
    SecretSafeValidationPolicy,
    is_secret_shaped_string,
    validate_secret_safe_url,
)

_URL_POLICY = SecretSafeValidationPolicy(
    forbidden_key_names=frozenset(
        {
            "access_token",
            "api_key",
            "apikey",
            "client_secret",
            "key",
            "password",
            "secret",
            "sig",
            "signature",
            "token",
        }
    ),
)
_CHUNK_CHARS = 64 * 1024
_OVERLAP_CHARS = 4 * 1024


def holds_secret_value(value: str, *, field_name: str) -> bool:
    """True when a manifest field carries a secret value; an unparsable value counts as one."""
    try:
        if is_secret_shaped_string(value, key=field_name):
            return True
        if "://" in value:
            validate_secret_safe_url(value, field_name=field_name, policy=_URL_POLICY)
    except (SecretSafetyValidationError, ValueError):
        return True
    return False


class ContentSecretScan:
    """Looks for credential formats in content fed in pieces, keeping only a bounded tail."""

    def __init__(self) -> None:
        self._tail = ""
        self.found = False

    def feed(self, data: bytes) -> None:
        for start in range(0, len(data), _CHUNK_CHARS):
            if self.found:
                return
            # Credential formats are ASCII; latin-1 maps every byte and never fails.
            window = self._tail + data[start : start + _CHUNK_CHARS].decode("latin-1")
            try:
                self.found = is_secret_shaped_string(window)
            except ValueError:
                self.found = True
            self._tail = window[-_OVERLAP_CHARS:]

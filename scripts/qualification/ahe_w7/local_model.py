# © Artur Czarnecki. All rights reserved.

"""The locally served model of a LAB measurement: its pins and the checks against the server.

A local model has no dated vendor revision, so its revision is the full content digest of the model
(``sha256:<64 hex>``), verified against the running Ollama server on this machine. It has no vendor
price either: its costs come from a table of notional rates and are never money.
"""

from __future__ import annotations

import ipaddress
import os
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from intergrax.llm_adapters.providers.ollama_client import create_ollama_client
from scripts.qualification.ahe_w7.protocol import ModelSettings

__all__ = [
    "LOCAL_CONTEXT_WINDOW_TOKENS",
    "LOCAL_PROVIDER",
    "NOTIONAL_COST_UNIT",
    "NOTIONAL_PRICE_TABLE_PATH",
    "cost_unit_of",
    "local_adapter_arguments",
    "local_model_refusals",
    "prompt_may_not_fit",
    "server_address",
]

LOCAL_PROVIDER = "ollama"
# Sent as ``num_ctx`` with every call; Ollama truncates a longer prompt without saying so.
LOCAL_CONTEXT_WINDOW_TOKENS = 16_384
# A hung server must not stall a run; the first call after a model load took about 99 s.
LOCAL_CALL_TIMEOUT_SEC = 300.0
NOTIONAL_PRICE_TABLE_PATH = Path(__file__).resolve().parent / "lab_reference_price_table.json"
# The marker a price_ref carries when its rates are not a vendor's.
_NOTIONAL_MARKER = "NOTIONAL"
NOTIONAL_COST_UNIT = "notional weighted token units, not money"

_DIGEST_REVISION = re.compile(r"sha256:[0-9a-f]{64}")
_DEFAULT_ADDRESS = "127.0.0.1:11434"
_ADMIN_TIMEOUT_SEC = 10.0
# The token estimate is not the model's tokenizer, so it is widened before it is compared.
_ESTIMATE_MARGIN = 1.25
_TOKENS_PER_MESSAGE = 16


def cost_unit_of(price_ref: str) -> str | None:
    """The unit of costs priced by a notional table; None for a vendor-priced one (money)."""
    return NOTIONAL_COST_UNIT if _NOTIONAL_MARKER in price_ref else None


def server_address(environ: Mapping[str, str] | None = None) -> str | None:
    """The server inference and verification use, from ``OLLAMA_HOST``; None unless loopback."""
    env = os.environ if environ is None else environ
    value = env.get("OLLAMA_HOST", "").strip() or _DEFAULT_ADDRESS
    try:
        parts = urlsplit(value if "://" in value else f"http://{value}")
        host, port = parts.hostname or "", parts.port or 11434
        loopback = host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return None
    if not loopback or parts.scheme not in ("http", "https") or parts.username or parts.path.strip("/"):
        return None
    return f"{parts.scheme}://{f'[{host}]' if ':' in host else host}:{port}"


def local_model_refusals(model: ModelSettings, *, environ: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Why the pinned local model cannot be used now; reads the server's model list, no inference."""
    if not _DIGEST_REVISION.fullmatch(model.revision):
        return ("the revision of a local model is not a full content digest 'sha256:<64 hex>'",)
    if model.max_output_tokens >= LOCAL_CONTEXT_WINDOW_TOKENS:
        return ("the output limit leaves no room for a prompt in the context window",)
    address = server_address(environ)
    if address is None:
        return ("OLLAMA_HOST is not a loopback address; a local model is measured on this machine only",)
    try:
        listed = create_ollama_client(address, timeout=_ADMIN_TIMEOUT_SEC).list()
        served = {str(_field(item, "model")): str(_field(item, "digest")) for item in _field(listed, "models")}
    except ModuleNotFoundError:
        return ("the llm-ollama extra is not installed",)
    except Exception as exc:
        # Any fault of the client or server means the digest is not verified.
        return (f"the Ollama server at {address} cannot be read: {type(exc).__name__}",)
    name = model.model_id if ":" in model.model_id else f"{model.model_id}:latest"
    digest = served.get(name)
    if digest is None:
        return (f"the model {model.model_id} is not present on the Ollama server",)
    if digest.removeprefix("sha256:") != model.revision.removeprefix("sha256:"):
        return (f"the model {model.model_id} on the Ollama server resolves to another digest than the pinned one",)
    return ()


def _field(value: Any, name: str) -> Any:
    return value[name] if isinstance(value, Mapping) else getattr(value, name)


def local_adapter_arguments() -> dict[str, Any]:
    """Registry arguments of the measured adapter: the verified server and the pinned context."""
    address = server_address()
    if address is None:
        raise ValueError("OLLAMA_HOST is not a loopback address")
    return {
        "base_url": address,
        "context_window_tokens": LOCAL_CONTEXT_WINDOW_TOKENS,
        # Enforced on the transport; no retry below the campaign, which repeats a lost attempt once.
        "timeout_sec": LOCAL_CALL_TIMEOUT_SEC,
        "max_retries": 0,
        "options": {"num_ctx": LOCAL_CONTEXT_WINDOW_TOKENS},
    }


def prompt_may_not_fit(estimated_tokens: int, messages: Sequence[object], max_output_tokens: int) -> bool:
    """Whether the prompt plus the output limit may exceed the context window (checked before a call)."""
    prompt = estimated_tokens * _ESTIMATE_MARGIN + _TOKENS_PER_MESSAGE * len(messages)
    return prompt + max_output_tokens > LOCAL_CONTEXT_WINDOW_TOKENS

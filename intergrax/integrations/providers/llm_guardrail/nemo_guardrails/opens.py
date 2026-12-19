# © Artur Czarnecki. All rights reserved.

"""NVIDIA NeMo Guardrails vendor boundary (nemoguardrails imports allowed here only)."""

from __future__ import annotations

from typing import Any


def nemo_scan_colang(
    text: str,
    *,
    mode: str,
    colang_path: str,
) -> dict[str, Any] | None:
    """
    Run Colang-backed scan when ``nemoguardrails`` is installed.

    Returns a dict with keys ``allowed`` (bool) and optional ``detail``; ``None`` when SDK absent.
    A failing engine returns ``allowed=False`` with the exception type under ``engine_error``.
    """
    try:
        from nemoguardrails import RailsConfig
        from nemoguardrails.rails.llm.llmrails import LLMRails
    except ImportError:
        return None

    messages = [{"role": "user", "content": text}]
    if mode == "output":
        messages = [
            {"role": "user", "content": "context"},
            {"role": "assistant", "content": text},
        ]
    try:
        rails = LLMRails(RailsConfig.from_path(colang_path))
        output = rails.generate(messages=messages)
    except Exception as exc:  # noqa: BLE001 — vendor boundary
        return {"allowed": False, "engine_error": type(exc).__name__}
    blocked = not bool(str(output).strip())
    return {
        "allowed": not blocked,
        "detail": "nemo_guardrails Colang policy blocked" if blocked else "nemo_guardrails pass",
        "output_preview": str(output)[:120],
    }

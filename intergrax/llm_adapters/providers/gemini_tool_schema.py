# © Artur Czarnecki. All rights reserved.

"""OpenAI tools schema conversion for google.genai."""

from __future__ import annotations

from typing import Any


def openai_tools_to_gemini(tools_schema: list[dict[str, Any]]) -> list[Any]:
    """Convert OpenAI tools schema to google.genai Tool list."""
    from google.genai import types

    declarations: list[Any] = []
    for t in tools_schema:
        fn = t.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        declarations.append(
            types.FunctionDeclaration(
                name=name,
                description=fn.get("description") or "",
                parameters=fn.get("parameters") or {"type": "object", "properties": {}},
            )
        )
    if not declarations:
        return []
    return [types.Tool(function_declarations=declarations)]

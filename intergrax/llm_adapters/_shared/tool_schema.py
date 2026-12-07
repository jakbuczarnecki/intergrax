# © Artur Czarnecki. All rights reserved.
# Integrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

from __future__ import annotations

from typing import Any

from intergrax.llm_adapters._shared.openai_tool_call_interop import tool_calls_from_openai_message
from intergrax.llm_adapters.contracts.tool_call import LLMToolCall


def openai_tools_to_anthropic(tools_schema: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI function tools schema to Anthropic tools format."""
    out: list[dict[str, Any]] = []
    for t in tools_schema:
        fn = t.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        out.append(
            {
                "name": name,
                "description": fn.get("description") or "",
                "input_schema": fn.get("parameters") or {"type": "object", "properties": {}},
            }
        )
    return out


def openai_tools_to_bedrock_converse(tools_schema: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert OpenAI tools schema to Bedrock Converse ``toolConfig.tools`` entries."""
    out: list[dict[str, Any]] = []
    for t in tools_schema:
        fn = t.get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        out.append(
            {
                "toolSpec": {
                    "name": name,
                    "description": fn.get("description") or "",
                    "inputSchema": {
                        "json": fn.get("parameters") or {"type": "object", "properties": {}},
                    },
                }
            }
        )
    return out


def extract_openai_tool_calls(message: Any) -> tuple[LLMToolCall, ...]:
    """Extract typed tool_calls from an OpenAI-style chat completion message object."""
    return tool_calls_from_openai_message(message)

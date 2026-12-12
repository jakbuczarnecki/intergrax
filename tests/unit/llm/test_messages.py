# © Artur Czarnecki. All rights reserved.
# Intergrax framework – proprietary and confidential.
# Use, modification, or distribution without written permission is prohibited.

"""
Unit tests for intergrax.llm.messages.

These tests define the behavioral contract for:
- ChatMessage.to_dict(): stable projection to provider-compatible payloads,
- append_chat_messages(): deterministic, side-effect-free reducer semantics.

Why this matters:
- to_dict() is a boundary contract with external LLM APIs. Regressions here
  break integrations in subtle ways.
- append_chat_messages() is a state merge reducer used across graph/pipeline flows.
  It must be stable, deterministic, and must not mutate inputs.
"""

from __future__ import annotations

from enum import IntEnum, StrEnum

import pytest
from intergrax.llm.messages import (
    STRUCTURED_MODEL_INPUT_REQUIRED_REASON,
    ChatMessage,
    StructuredModelInputRequiredError,
    append_chat_messages,
    build_model_input_messages_envelope,
    compute_model_facing_messages_hash,
    copy_model_input_messages,
    model_input_messages_from_envelope,
    replace_final_user_message,
    requires_structured_model_input,
)

pytestmark = pytest.mark.unit


def test_append_chat_messages_when_existing_none_returns_copy_of_new() -> None:
    """
    When existing is None, reducer must return a new list containing all new messages.

    Contract:
    - return value is a list,
    - contains items in the same order as `new`,
    - and is NOT the same list object as `new` (defensive copy).
    """
    new = [ChatMessage(role="user", content="a"), ChatMessage(role="assistant", content="b")]

    out = append_chat_messages(None, new)

    assert out == new
    assert out is not new


def test_append_chat_messages_appends_preserving_order_and_not_mutating_inputs() -> None:
    """
    Reducer must append new messages to existing messages, preserving order.

    Contract:
    - output == existing + new
    - existing and new lists are not mutated
    """
    existing = [ChatMessage(role="user", content="e1")]
    new = [ChatMessage(role="assistant", content="n1"), ChatMessage(role="user", content="n2")]

    existing_snapshot = list(existing)
    new_snapshot = list(new)

    out = append_chat_messages(existing, new)

    assert out == [*existing_snapshot, *new_snapshot]
    assert existing == existing_snapshot
    assert new == new_snapshot


def test_append_chat_messages_returns_new_list_object() -> None:
    """
    Reducer must return a new list object (no aliasing with existing).
    """
    existing = [ChatMessage(role="user", content="e1")]
    new = [ChatMessage(role="assistant", content="n1")]

    out = append_chat_messages(existing, new)

    assert out is not existing
    assert out is not new


def test_chat_message_to_dict_minimal_fields() -> None:
    """
    to_dict() must return the minimal provider-compatible payload.

    Contract:
    - includes only role/content by default
    - does not leak internal fields (entry_id, created_at, metadata, attachments, etc.)
    """
    msg = ChatMessage(role="user", content="hello")
    out = msg.to_dict()

    assert out == {"role": "user", "content": "hello"}
    assert "entry_id" not in out
    assert "created_at" not in out
    assert "metadata" not in out
    assert "attachments" not in out


def test_chat_message_to_dict_includes_name_when_set() -> None:
    """
    If name is set, to_dict() must include it.
    """
    msg = ChatMessage(role="assistant", content="x", name="agent")
    assert msg.to_dict() == {"role": "assistant", "content": "x", "name": "agent"}


def test_chat_message_to_dict_includes_tool_call_id_when_set() -> None:
    """
    If tool_call_id is set, to_dict() must include it.
    """
    msg = ChatMessage(role="tool", content="result", tool_call_id="call_123")
    assert msg.to_dict() == {"role": "tool", "content": "result", "tool_call_id": "call_123"}


def test_chat_message_to_dict_includes_tool_calls_when_set() -> None:
    """
    If tool_calls is set, to_dict() must include it.
    """
    tool_calls = [{"id": "t1", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
    msg = ChatMessage(role="assistant", content="x", tool_calls=tool_calls)

    assert msg.to_dict() == {"role": "assistant", "content": "x", "tool_calls": tool_calls}


def test_chat_message_to_dict_does_not_include_optional_fields_when_empty_or_none() -> None:
    """
    Optional fields must not appear in the payload when unset/empty.

    Contract:
    - name/tool_call_id/tool_calls are omitted when None or empty.
    """
    msg = ChatMessage(role="assistant", content="x", name=None, tool_call_id=None, tool_calls=None)
    assert msg.to_dict() == {"role": "assistant", "content": "x"}

    msg2 = ChatMessage(role="assistant", content="x", tool_calls=[])
    assert msg2.to_dict() == {"role": "assistant", "content": "x"}


def test_compute_model_facing_messages_hash_is_stable_for_equivalent_messages() -> None:
    first = [
        ChatMessage(role="system", content="SYNTH-A", entry_id="one"),
        ChatMessage(role="user", content="SYNTH-B", created_at="2020-01-01T00:00:00"),
    ]
    second = [
        ChatMessage(role="system", content="SYNTH-A", entry_id="two"),
        ChatMessage(role="user", content="SYNTH-B", created_at="2026-01-01T00:00:00"),
    ]
    assert compute_model_facing_messages_hash(first) == compute_model_facing_messages_hash(second)


def test_compute_model_facing_messages_hash_changes_when_content_changes() -> None:
    baseline = [ChatMessage(role="user", content="SYNTH-A")]
    changed = [ChatMessage(role="user", content="SYNTH-B")]
    assert compute_model_facing_messages_hash(baseline) != compute_model_facing_messages_hash(changed)


def _structured_round_trip_messages() -> list[ChatMessage]:
    return [
        ChatMessage(role="system", content="[context:task_message:task-1] objective"),
        ChatMessage(role="user", content="history user", entry_id="hist-user"),
        ChatMessage(
            role="assistant",
            content="assistant reply",
            entry_id="hist-assistant",
            name="agent",
            tool_calls=[{"id": "call-1", "type": "function", "function": {"name": "search", "arguments": "{}"}}],
        ),
        ChatMessage(
            role="tool",
            content="tool result",
            entry_id="hist-tool",
            name="search",
            tool_call_id="call-1",
        ),
        ChatMessage(role="user", content="final user", entry_id="final-user"),
    ]


def test_model_input_envelope_round_trip_preserves_exact_send() -> None:
    messages = _structured_round_trip_messages()
    envelope = build_model_input_messages_envelope(messages)
    restored = model_input_messages_from_envelope(envelope)
    assert len(restored) == len(messages)
    for original, round_trip in zip(messages, restored, strict=True):
        assert round_trip.role == original.role
        assert round_trip.content == original.content
        assert round_trip.entry_id == original.entry_id
        assert round_trip.name == original.name
        assert round_trip.tool_call_id == original.tool_call_id
        assert round_trip.tool_calls == original.tool_calls
    assert compute_model_facing_messages_hash(messages) == compute_model_facing_messages_hash(restored)


def test_model_input_envelope_rejects_hash_mutation() -> None:
    envelope = build_model_input_messages_envelope(_structured_round_trip_messages())
    envelope["messages_hash"] = "0" * 64
    with pytest.raises(ValueError, match="hash mismatch"):
        model_input_messages_from_envelope(envelope)


def test_model_input_envelope_rejects_tool_call_mutation() -> None:
    messages = _structured_round_trip_messages()
    envelope = build_model_input_messages_envelope(messages)
    rows = envelope["messages"]
    assert isinstance(rows, list)
    assistant_row = rows[2]
    assert isinstance(assistant_row, dict)
    assistant_row["tool_calls"] = [{"id": "mutated", "type": "function", "function": {"name": "x", "arguments": "{}"}}]
    with pytest.raises(ValueError, match="hash mismatch"):
        model_input_messages_from_envelope(envelope)


def test_model_input_envelope_rejects_duplicate_entry_ids() -> None:
    messages = [
        ChatMessage(role="user", content="one", entry_id="dup"),
        ChatMessage(role="user", content="two", entry_id="dup"),
    ]
    with pytest.raises(ValueError, match="duplicate"):
        build_model_input_messages_envelope(messages)


def test_model_input_envelope_parser_rejects_duplicate_entry_ids() -> None:
    messages = [
        ChatMessage(role="user", content="one", entry_id="id-1"),
        ChatMessage(role="user", content="two", entry_id="id-2"),
    ]
    envelope = build_model_input_messages_envelope(messages)
    rows = envelope["messages"]
    assert isinstance(rows, list)
    duplicated_rows = list(rows) + [dict(rows[0])]
    tampered = dict(envelope)
    tampered["messages"] = duplicated_rows
    with pytest.raises(ValueError, match="duplicate"):
        model_input_messages_from_envelope(tampered)


def test_model_input_envelope_rejects_non_json_tool_calls() -> None:
    messages = [
        ChatMessage(
            role="assistant",
            content="x",
            entry_id="a1",
            tool_calls=[{"id": float("nan"), "type": "function", "function": {"name": "x", "arguments": "{}"}}],
        ),
        ChatMessage(role="user", content="final", entry_id="u1"),
    ]
    with pytest.raises(ValueError):
        build_model_input_messages_envelope(messages)


def test_replace_final_user_message_changes_only_content() -> None:
    messages = _structured_round_trip_messages()
    updated = replace_final_user_message(messages, "agent-specific prompt")
    assert len(updated) == len(messages)
    for index in range(len(messages) - 1):
        assert updated[index].role == messages[index].role
        assert updated[index].content == messages[index].content
        assert updated[index].entry_id == messages[index].entry_id
    final = updated[-1]
    assert final.role == "user"
    assert final.content == "agent-specific prompt"
    assert final.entry_id == messages[-1].entry_id
    assert final.name == messages[-1].name
    assert final.tool_call_id == messages[-1].tool_call_id
    assert final.tool_calls == messages[-1].tool_calls


def test_structured_transport_detection() -> None:
    simple = [
        ChatMessage(role="system", content="[context:task_message:t1] objective"),
        ChatMessage(role="user", content="final only"),
    ]
    assert requires_structured_model_input(simple) is False
    structured = _structured_round_trip_messages()
    assert requires_structured_model_input(structured) is True
    assert requires_structured_model_input([]) is False
    assert requires_structured_model_input([ChatMessage(role="user", content="final only")]) is False
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is False
    )
    assert (
        requires_structured_model_input([ChatMessage(role="system", content="[context:task_message:t1] objective")])
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(role="assistant", content="reply"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="assistant", content="reply"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(role="user", content="history user"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="plain system"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(role="user", content="final", name="agent"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(
                    role="user",
                    content="final",
                    tool_calls=[{"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
                ),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:task_message:t1] objective"),
                ChatMessage(role="user", content="final", tool_call_id="c1"),
            ]
        )
        is True
    )
    # A1-1: a preceding user context block is flattenable, like the system one.
    assert (
        requires_structured_model_input(
            [ChatMessage(role="user", content="[context:rag:r1] evidence"), ChatMessage(role="user", content="final")]
        )
        is False
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="system", content="[context:system_instructions:s1] rules"),
                ChatMessage(role="user", content="[context:rag:r1] evidence"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is False
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="user", content="[context:rag:r1] evidence", name="agent"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is True
    )
    assert (
        requires_structured_model_input(
            [
                ChatMessage(role="assistant", content="[context:rag:r1] evidence"),
                ChatMessage(role="user", content="final"),
            ]
        )
        is True
    )
    assert StructuredModelInputRequiredError().reason == STRUCTURED_MODEL_INPUT_REQUIRED_REASON


def test_copy_model_input_messages_is_deep_and_independent() -> None:
    original = [
        ChatMessage(
            role="assistant",
            content="assistant reply",
            entry_id="hist-assistant",
            tool_calls=[
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        ),
        ChatMessage(role="user", content="final user", entry_id="final-user"),
    ]
    copied = copy_model_input_messages(original)
    assert copied[0] is not original[0]
    assert copied[0].tool_calls is not original[0].tool_calls
    assert copied[0].tool_calls[0] is not original[0].tool_calls[0]
    assert copied[0].tool_calls[0]["function"] is not original[0].tool_calls[0]["function"]

    original[0].content = "MUTATED-ORIGINAL"
    original[0].tool_calls[0]["id"] = "MUTATED-CALL"
    original[0].tool_calls[0]["function"]["name"] = "MUTATED-FUNC"

    assert copied[0].content == "assistant reply"
    assert copied[0].tool_calls[0]["id"] == "call-1"
    assert copied[0].tool_calls[0]["function"]["name"] == "search"

    copied[0].content = "MUTATED-COPY"
    copied[0].tool_calls[0]["function"]["arguments"] = '{"mutated":true}'

    assert original[0].content == "MUTATED-ORIGINAL"
    assert original[0].tool_calls[0]["function"]["arguments"] == "{}"


def test_envelope_is_independent_from_source_mutation() -> None:
    messages = _structured_round_trip_messages()
    envelope = build_model_input_messages_envelope(messages)
    messages[1].content = "MUTATED-USER"
    messages[2].tool_calls[0]["id"] = "MUTATED-CALL"
    restored = model_input_messages_from_envelope(envelope)
    assert restored[1].content == "history user"
    assert restored[2].tool_calls[0]["id"] == "call-1"

    parsed = model_input_messages_from_envelope(envelope)
    rows = envelope["messages"]
    assert isinstance(rows, list)
    rows[0]["content"] = "MUTATED-ROW"
    assert parsed[0].content != "MUTATED-ROW"


class _ColorStrEnum(StrEnum):
    RED = "red"


class _PriorityIntEnum(IntEnum):
    LOW = 1


@pytest.mark.parametrize(
    ("mutator", "match"),
    [
        (lambda envelope: {**envelope, "extra_key": "x"}, "invalid model input envelope keys"),
        (
            lambda envelope: {k: v for k, v in envelope.items() if k != "messages_hash"},
            "invalid model input envelope keys",
        ),
        (
            lambda envelope: {
                **envelope,
                "messages": [
                    {**envelope["messages"][0], "extra_key": "x"},
                    *envelope["messages"][1:],
                ],
            },
            "invalid model input message keys",
        ),
        (
            lambda envelope: {
                **envelope,
                "messages": [
                    {k: v for k, v in envelope["messages"][0].items() if k != "name"},
                    *envelope["messages"][1:],
                ],
            },
            "invalid model input message keys",
        ),
        (lambda envelope: {**envelope, "messages_hash": "short"}, "invalid model input envelope messages_hash"),
        (
            lambda envelope: {**envelope, "messages_hash": "A" + envelope["messages_hash"][1:]},
            "invalid model input envelope messages_hash",
        ),
        (
            lambda envelope: {
                **envelope,
                "messages": [
                    {**envelope["messages"][2], "tool_calls": ("not-a-list",)},
                    *envelope["messages"][:2],
                    *envelope["messages"][3:],
                ],
            },
            "invalid model input message tool_calls",
        ),
        (
            lambda envelope: {
                **envelope,
                "messages": [
                    {
                        **envelope["messages"][2],
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {"name": "search", "arguments": "{}"},
                            }
                        ],
                    },
                    *envelope["messages"][:2],
                    *envelope["messages"][3:],
                ],
            },
            "hash mismatch",
        ),
    ],
)
def test_model_input_envelope_strict_contract_rejects_invalid_shapes(
    mutator,
    match: str,
) -> None:
    envelope = build_model_input_messages_envelope(_structured_round_trip_messages())
    tampered = mutator(envelope)
    with pytest.raises(ValueError, match=match):
        model_input_messages_from_envelope(tampered)


def test_model_input_envelope_rejects_non_dict_tool_calls_row() -> None:
    with pytest.raises(ValueError, match="tool_calls must contain only dict rows"):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=[("not-a-dict",)],
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


def test_model_input_envelope_rejects_tuple_tool_calls() -> None:
    with pytest.raises(ValueError):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=({"id": "c1", "type": "function", "function": {"name": "x", "arguments": "{}"}},),
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


def test_model_input_envelope_rejects_str_enum_in_nested_tool_calls() -> None:
    with pytest.raises(ValueError, match="enum value in tool_calls"):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": _ColorStrEnum.RED, "arguments": "{}"},
                        }
                    ],
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


def test_model_input_envelope_rejects_int_enum_in_nested_tool_calls() -> None:
    with pytest.raises(ValueError, match="enum value in tool_calls"):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=[
                        {
                            "id": "c1",
                            "type": "function",
                            "function": {"name": "x", "arguments": "{}"},
                            "priority": _PriorityIntEnum.LOW,
                        }
                    ],
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


def test_model_input_envelope_rejects_custom_object_in_tool_calls() -> None:
    with pytest.raises(ValueError, match="non-json-safe value in tool_calls"):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=[{"id": object(), "type": "function", "function": {"name": "x", "arguments": "{}"}}],
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


def test_model_input_envelope_rejects_non_string_dict_key() -> None:
    with pytest.raises(ValueError, match="non-string key in tool_calls"):
        build_model_input_messages_envelope(
            [
                ChatMessage(
                    role="assistant",
                    content="x",
                    entry_id="a1",
                    tool_calls=[{1: "bad", "type": "function", "function": {"name": "x", "arguments": "{}"}}],
                ),
                ChatMessage(role="user", content="final", entry_id="u1"),
            ]
        )


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        (None, "model input messages must be a sequence of ChatMessage"),
        ("messages", "model input messages must be a sequence of ChatMessage"),
        (b"messages", "model input messages must be a sequence of ChatMessage"),
        (object(), "model input messages must be a sequence of ChatMessage"),
        ([object()], "model input messages must contain only ChatMessage instances"),
        ([{}], "model input messages must contain only ChatMessage instances"),
        (["message"], "model input messages must contain only ChatMessage instances"),
    ],
)
def test_build_model_input_messages_envelope_rejects_malformed_outer_sequence(
    messages: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_model_input_messages_envelope(messages)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "messages",
    [
        None,
        "messages",
        [object()],
    ],
)
def test_copy_model_input_messages_rejects_malformed_outer_sequence(messages: object) -> None:
    with pytest.raises(ValueError):
        copy_model_input_messages(messages)  # type: ignore[arg-type]


def test_replace_final_user_message_rejects_malformed_outer_sequence() -> None:
    with pytest.raises(ValueError, match="model input messages must be a sequence of ChatMessage"):
        replace_final_user_message(None, "prompt")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("message", "match"),
    [
        (
            ChatMessage(role="user", content="x", entry_id=[]),  # type: ignore[arg-type]
            "invalid model input message entry_id",
        ),
        (
            ChatMessage(role=[], content="x", entry_id="id-1"),  # type: ignore[arg-type]
            "invalid model input message role",
        ),
    ],
)
def test_build_model_input_messages_envelope_rejects_runtime_invalid_chat_message_fields(
    message: ChatMessage,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_model_input_messages_envelope([message])


@pytest.mark.parametrize(
    ("role", "match"),
    [
        ({}, "invalid model input message role"),
        (_ColorStrEnum.RED, "invalid model input message role"),
    ],
)
def test_build_model_input_messages_envelope_rejects_invalid_role_container(
    role: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_model_input_messages_envelope(
            [
                ChatMessage(role=role, content="x", entry_id="id-1"),  # type: ignore[arg-type]
            ]
        )


@pytest.mark.parametrize(
    ("entry_id", "match"),
    [
        ({}, "invalid model input message entry_id"),
        ([], "invalid model input message entry_id"),
    ],
)
def test_build_model_input_messages_envelope_rejects_invalid_entry_id_container(
    entry_id: object,
    match: str,
) -> None:
    with pytest.raises(ValueError, match=match):
        build_model_input_messages_envelope(
            [
                ChatMessage(role="user", content="x", entry_id=entry_id),  # type: ignore[arg-type]
            ]
        )


@pytest.mark.parametrize(
    "role",
    [
        [],
        {},
        set(),
        _ColorStrEnum.RED,
    ],
)
def test_model_input_envelope_parser_rejects_malformed_role(role: object) -> None:
    envelope = build_model_input_messages_envelope([ChatMessage(role="user", content="x", entry_id="id-1")])
    rows = envelope["messages"]
    assert isinstance(rows, list)
    first_row = rows[0]
    assert isinstance(first_row, dict)
    tampered_row = dict(first_row)
    tampered_row["role"] = role
    tampered = dict(envelope)
    tampered["messages"] = [tampered_row]
    with pytest.raises(ValueError, match="invalid model input message role"):
        model_input_messages_from_envelope(tampered)


class _ModelInputVersion(StrEnum):
    V1 = "model_input_messages.v1"


def test_model_input_envelope_parser_rejects_str_enum_schema_version() -> None:
    envelope = build_model_input_messages_envelope([ChatMessage(role="user", content="x", entry_id="id-1")])
    envelope["schema_version"] = _ModelInputVersion.V1
    with pytest.raises(ValueError, match="invalid model input envelope schema_version"):
        model_input_messages_from_envelope(envelope)


@pytest.mark.parametrize(
    "schema_version",
    [
        [],
        {},
        None,
    ],
)
def test_model_input_envelope_parser_rejects_malformed_schema_version(
    schema_version: object,
) -> None:
    envelope = build_model_input_messages_envelope([ChatMessage(role="user", content="x", entry_id="id-1")])
    envelope["schema_version"] = schema_version
    with pytest.raises(ValueError, match="invalid model input envelope schema_version"):
        model_input_messages_from_envelope(envelope)

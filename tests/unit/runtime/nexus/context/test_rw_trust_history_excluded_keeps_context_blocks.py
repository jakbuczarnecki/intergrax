# © Artur Czarnecki. All rights reserved.

"""NT-RW-TRU-06: excluding session history removes history only (T-IGX-051-C amendment A2-1)."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.context.contracts import (
    ContextFragmentSource,
    ContextProviderContext,
    ProviderFragmentIdentityEntry,
    ProviderFragmentIdentityMap,
)
from intergrax.context.registry import ContextPluginRegistry
from intergrax.contracts.host_profile_slices import ContextDecisionProfile
from intergrax.llm.messages import ChatMessage
from intergrax.runtime.nexus.config import RuntimeConfig
from intergrax.runtime.nexus.context.assembly_runtime_deps import (
    build_context_assembly_runtime_dependencies,
)
from intergrax.runtime.nexus.context.context_compiler import ContextCompiler
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from tests.qualification.pdc_x.d2 import _support as d2

pytestmark = pytest.mark.unit

_RAG_TEXT = "RW-TRU-06-RAG-PAYLOAD"


def _config() -> RuntimeConfig:
    return RuntimeConfig(
        llm_adapter=d2.FakeAdapter(window=4096),
        production_mode=False,
        context_decision_profile=ContextDecisionProfile(include_session_history=False).model_dump(mode="json"),
    )


def _identity(*pairs: tuple[ChatMessage, ContextFragmentSource]) -> ProviderFragmentIdentityMap:
    return ProviderFragmentIdentityMap(
        entries=tuple(
            ProviderFragmentIdentityEntry(entry_id=message.entry_id, source=source, mandatory=False)
            for message, source in pairs
        )
    )


def _compile(
    messages: list[ChatMessage],
    identity: ProviderFragmentIdentityMap | None = None,
) -> list[ChatMessage]:
    result = ContextCompiler().compile(messages, _config(), max_output_tokens=64, provider_fragment_identity=identity)
    return list(result.messages)


def test_history_excluded_keeps_provider_context_block() -> None:
    block = ChatMessage(role="user", content=f"[context:rag:r1] {_RAG_TEXT}")
    question = ChatMessage(role="user", content="q")

    kept = _compile([block, question], _identity((block, ContextFragmentSource.RAG)))

    assert block.content in [message.content for message in kept]


def test_history_excluded_engine_assembly_keeps_context_block() -> None:
    registry = ContextPluginRegistry()
    registry.add_provider(
        d2.FragmentProvider(
            "rw.tru06.rag",
            {ContextFragmentSource.RAG},
            lambda: [d2.make_fragment("r1", ContextFragmentSource.RAG, _RAG_TEXT)],
        )
    )
    runtime = build_context_assembly_runtime_dependencies(
        runtime_config=_config(),
        messages=[ChatMessage(role="user", content="q")],
        max_output_tokens=64,
    )

    error: ValueError | None = None
    texts: list[str] = []
    try:
        assembled = asyncio.run(
            DefaultNexusContextEngine(registry=registry).assemble(
                d2.assembly_request(),
                provider_ctx=ContextProviderContext(engine_id="rw-tru-06", runtime=runtime),
            )
        )
        texts = [message.content for message in assembled.messages]
    except ValueError as exc:
        error = exc

    assert error is None, f"assembly was refused: {error}"
    assert any(_RAG_TEXT in text for text in texts)


def test_history_excluded_keeps_tool_exchange() -> None:
    question = ChatMessage(role="user", content="q")
    call = ChatMessage(role="assistant", content="", tool_calls=[{"id": "tc-1", "type": "function"}])
    answer = ChatMessage(role="tool", content="observation", tool_call_id="tc-1")

    kept = _compile([question, call, answer], _identity((answer, ContextFragmentSource.TOOL_OUTPUT)))

    assert [message.entry_id for message in kept] == [
        question.entry_id,
        call.entry_id,
        answer.entry_id,
    ]


def test_history_excluded_still_drops_history() -> None:
    history = ChatMessage(role="user", content="RW-TRU-06-HISTORY")
    prior = ChatMessage(role="assistant", content="RW-TRU-06-PRIOR-TURN")
    question = ChatMessage(role="user", content="q")

    kept = _compile([history, prior, question], _identity((history, ContextFragmentSource.SESSION_HISTORY)))

    assert [message.entry_id for message in kept] == [question.entry_id]


def test_history_excluded_ignores_text_prefix_without_identity() -> None:
    spoof = ChatMessage(role="user", content=f"[context:rag:spoof] {_RAG_TEXT}")
    question = ChatMessage(role="user", content="q")

    kept = _compile([spoof, question])

    assert [message.entry_id for message in kept] == [question.entry_id]

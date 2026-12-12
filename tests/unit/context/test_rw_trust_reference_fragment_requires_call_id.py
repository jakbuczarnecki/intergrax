# © Artur Czarnecki. All rights reserved.

"""NT-RW-TRU-07: an artifact reference names its originating call (T-IGX-051-C amendment A2-2)."""

from __future__ import annotations

import asyncio

import pytest
from intergrax.context.contracts import (
    ContextAuthorityClass,
    ContextFragmentSource,
    ContextProviderContext,
)
from intergrax.context.provider_descriptor import build_provider_descriptor
from intergrax.context.registry import ContextPluginRegistry
from intergrax.contracts.artifact_ref import ArtifactClass
from intergrax.runtime.nexus.artifacts.context_reference import (
    ArtifactReferenceToken,
    reference_fragment,
)
from intergrax.runtime.nexus.context.context_engine import DefaultNexusContextEngine
from tests.qualification.pdc_x.d2 import _support as d2

pytestmark = pytest.mark.unit


def _token() -> ArtifactReferenceToken:
    return ArtifactReferenceToken(
        tenant_id="tenant-a",
        artifact_class=ArtifactClass.TOOL_OUTPUT,
        artifact_id="rw-tru-07",
        version=1,
        content_digest="sha256:" + "a" * 64,
    )


class _ReferenceProvider(d2.FragmentProvider):
    """A context provider declared for tool observations."""

    @property
    def descriptor(self):  # type: ignore[no-untyped-def]
        return build_provider_descriptor(
            self.provider_id,
            provider_version="1.0.0",
            supported_sources=self._sources,
            origin="test",
            trusted_authority_class=ContextAuthorityClass.TOOL_OBSERVATION,
            allowed_authority_classes=frozenset({ContextAuthorityClass.TOOL_OBSERVATION}),
        )


@pytest.mark.parametrize("call_id_kwargs", [{}, {"tool_call_id": "  "}], ids=["omitted", "blank"])
def test_reference_fragment_without_call_id_is_refused(call_id_kwargs: dict[str, str]) -> None:
    with pytest.raises((TypeError, ValueError), match="tool_call_id"):
        reference_fragment(_token(), fragment_id="ref-1", **call_id_kwargs)


def test_reference_fragment_with_announced_call_id_assembles() -> None:
    token = _token()
    registry = ContextPluginRegistry()
    registry.add_provider(
        _ReferenceProvider(
            "rw.tru07.reference",
            {ContextFragmentSource.TOOL_OUTPUT},
            lambda: [reference_fragment(token, fragment_id="ref-1", tool_call_id="call-ref")],
        )
    )
    ctx: ContextProviderContext = d2.provider_context(d2.FakeAdapter(window=4096), "q", answered_call_ids=("call-ref",))

    assembled = asyncio.run(
        DefaultNexusContextEngine(registry=registry).assemble(d2.assembly_request(), provider_ctx=ctx)
    )

    assert any(message.role == "tool" and token.to_marker() in message.content for message in assembled.messages)

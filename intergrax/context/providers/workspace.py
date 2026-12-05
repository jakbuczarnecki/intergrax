# © Artur Czarnecki. All rights reserved.

"""Workspace context provider (CE-7.2)."""

from __future__ import annotations

from intergrax.context.contracts import (
    BUILTIN_PROVIDER_VERSION,
    ContextAssemblyRequest,
    ContextFragment,
    ContextFragmentSource,
    ContextProviderContext,
    ContextProviderDescriptor,
    content_hash_for_text,
)
from intergrax.context.provider_descriptor import build_provider_descriptor
from intergrax.context.providers.workspace_index import WorkspaceIndexResult, build_workspace_index
from intergrax.contracts.data_classification import DataClassification


class WorkspaceContextProvider:
    """Collects workspace file chunks under budget."""

    provider_id = "builtin.workspace"
    _PROVIDER_VERSION = BUILTIN_PROVIDER_VERSION

    @property
    def supported_sources(self) -> frozenset[ContextFragmentSource]:
        return frozenset({ContextFragmentSource.WORKSPACE})

    @property
    def descriptor(self) -> ContextProviderDescriptor:
        return build_provider_descriptor(
            self.provider_id,
            provider_version=self._PROVIDER_VERSION,
            supported_sources=self.supported_sources,
            origin="builtin",
        )

    async def collect(
        self,
        request: ContextAssemblyRequest,
        ctx: ContextProviderContext,
    ) -> list[ContextFragment]:
        files = ctx.handles.get("workspace_files")
        if not isinstance(files, dict) or not files:
            return []
        index: WorkspaceIndexResult = build_workspace_index({str(k): str(v) for k, v in files.items()})
        max_chunks = int(ctx.handles.get("workspace_max_chunks") or 32)
        fragments: list[ContextFragment] = []
        for chunk in index.chunks[:max_chunks]:
            header = f"{chunk.path}:{chunk.start_line}-{chunk.end_line}\n"
            body = chunk.content or ""
            text = header + body
            fragments.append(
                ContextFragment(
                    fragment_id=f"ws-{chunk.path}-{chunk.start_line}",
                    source=ContextFragmentSource.WORKSPACE,
                    source_id=chunk.path,
                    content=text,
                    token_estimate=max(1, len(text) // 4),
                    relevance_score=0.8,
                    freshness_score=0.9,
                    confidence_score=0.85,
                    mandatory=False,
                    metadata={
                        "merkle_root": index.root_merkle,
                        "content_hash": chunk.content_hash,
                    },
                    content_hash=content_hash_for_text(text),
                    sensitivity=DataClassification.INTERNAL,
                )
            )
        return fragments

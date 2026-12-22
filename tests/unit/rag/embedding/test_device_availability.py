"""The CUDA probe reports a missing runtime, an unusable build and a usable one."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest
from intergrax.rag.embedding.providers.device_availability import (
    CudaAvailability,
    probe_cuda_availability,
)

pytestmark = pytest.mark.unit


def test_missing_torch_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "torch", None)

    assert probe_cuda_availability() is CudaAvailability.RUNTIME_NOT_INSTALLED


@pytest.mark.parametrize(
    ("cuda", "expected"),
    [(True, CudaAvailability.AVAILABLE), (False, CudaAvailability.UNAVAILABLE)],
)
def test_torch_build_answers_the_probe(
    monkeypatch: pytest.MonkeyPatch,
    cuda: bool,
    expected: CudaAvailability,
) -> None:
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda))
    monkeypatch.setitem(sys.modules, "torch", torch)

    assert probe_cuda_availability() is expected

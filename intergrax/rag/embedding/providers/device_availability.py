# © Artur Czarnecki. All rights reserved.

"""Accelerator availability of the local embedding runtime."""

from __future__ import annotations

from enum import StrEnum


class CudaAvailability(StrEnum):
    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    RUNTIME_NOT_INSTALLED = "runtime_not_installed"


def probe_cuda_availability() -> CudaAvailability:
    """Ask the installed torch build whether it can use CUDA; torch is optional."""
    try:
        import torch
    except ImportError:
        return CudaAvailability.RUNTIME_NOT_INSTALLED
    if torch.cuda.is_available():
        return CudaAvailability.AVAILABLE
    return CudaAvailability.UNAVAILABLE

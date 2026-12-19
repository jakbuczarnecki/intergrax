# © Artur Czarnecki. All rights reserved.

from __future__ import annotations

from intergrax.model_inference.contracts import (
    VisionDetection,
    VisionOcrRegion,
    VisionResultProvenance,
    VisionSegment,
)
from pydantic import BaseModel, Field


class VisionDetectInput(BaseModel):
    media_uri: str
    artifact_id: str = "vision.opencv.onnx"
    adapter_slug: str = "onnxruntime"
    top_k: int = Field(default=5, ge=1, le=100)


class VisionDetectOutput(BaseModel):
    request_id: str
    detections: list[VisionDetection] = Field(default_factory=list)
    provenance: VisionResultProvenance


class VisionSegmentInput(BaseModel):
    media_uri: str
    artifact_id: str = "vision.opencv.onnx"
    adapter_slug: str = "onnxruntime"
    top_k: int = Field(default=5, ge=1, le=100)


class VisionSegmentOutput(BaseModel):
    request_id: str
    segments: list[VisionSegment] = Field(default_factory=list)
    provenance: VisionResultProvenance


class VisionOcrRegionsInput(BaseModel):
    media_uri: str
    artifact_id: str = "vision.opencv.onnx"
    adapter_slug: str = "onnxruntime"
    top_k: int = Field(default=5, ge=1, le=100)


class VisionOcrRegionsOutput(BaseModel):
    request_id: str
    regions: list[VisionOcrRegion] = Field(default_factory=list)
    provenance: VisionResultProvenance

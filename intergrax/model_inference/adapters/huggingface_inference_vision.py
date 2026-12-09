# © Artur Czarnecki. All rights reserved.

"""Hugging Face Inference API vision adapter (Phase W-ML.4)."""

from __future__ import annotations

import os
from typing import Any

import httpx  # noqa: F401 - module attribute patched by tests

from intergrax.model_inference.contracts import (
    MediaAuthorizationError,
    ModelArtifact,
    VisionBackendUnconfiguredError,
    VisionBoundingBox,
    VisionDetection,
    VisionInferenceAdapter,
    VisionInferenceRequest,
    VisionInferenceResult,
    VisionResultProvenance,
)
from intergrax.model_inference.media_boundary import require_remote_egress_bytes
from intergrax.utils.egress_http_clients import build_egress_client


class HuggingFaceInferenceVisionAdapter(VisionInferenceAdapter):
    """Object-detection via Hugging Face Inference Providers API."""

    slug = "huggingface_inference"
    ENV_API_KEY = "HUGGINGFACE_API_KEY"
    ENV_MODEL = "INTERGRAX_HF_VISION_MODEL"
    DEFAULT_MODEL = "facebook/detr-resnet-50"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model_id: str | None = None,
        timeout: float = 60.0,
        fallback: VisionInferenceAdapter | None = None,
    ) -> None:
        resolved_key = (api_key or os.getenv(self.ENV_API_KEY) or "").strip()
        self._api_key = resolved_key
        self._model_id = (model_id or os.getenv(self.ENV_MODEL) or self.DEFAULT_MODEL).strip()
        self._timeout = timeout
        self._fallback = fallback

    def detect(self, request: VisionInferenceRequest, *, artifact: ModelArtifact) -> VisionInferenceResult:
        if not self._api_key:
            if self._fallback is not None:
                return self._fallback.detect(request, artifact=artifact)
            raise VisionBackendUnconfiguredError(
                f"{self.slug!r} is not configured (set {self.ENV_API_KEY} or pass api_key=)"
            )
        try:
            raw = require_remote_egress_bytes(request)
        except MediaAuthorizationError:
            raise
        url = f"https://api-inference.huggingface.co/models/{self._model_id}"
        headers = {"Authorization": f"Bearer {self._api_key}"}
        with build_egress_client(timeout=self._timeout) as client:
            response = client.post(url, headers=headers, content=raw)
            response.raise_for_status()
            body = response.json()
        detections = _parse_hf_detections(body, top_k=request.top_k)
        if not detections:
            return VisionInferenceResult(
                request_id=request.request_id,
                artifact_id=artifact.artifact_id,
                detections=[],
                provenance=VisionResultProvenance.ENGINE,
            )
        return VisionInferenceResult(
            request_id=request.request_id,
            artifact_id=artifact.artifact_id,
            detections=detections,
            provenance=VisionResultProvenance.ENGINE,
        )


def _parse_hf_detections(body: Any, *, top_k: int) -> list[VisionDetection]:
    rows: list[Any]
    if isinstance(body, list):
        rows = body
    elif isinstance(body, dict) and isinstance(body.get("predictions"), list):
        rows = body["predictions"]
    else:
        return []
    detections: list[VisionDetection] = []
    for row in rows[:top_k]:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or row.get("class") or "hf.detection")
        confidence = float(row.get("score", row.get("confidence", 0.9)))
        box = row.get("box") if isinstance(row.get("box"), dict) else row
        if isinstance(box, dict):
            bbox = VisionBoundingBox(
                x_min=float(box.get("xmin", box.get("x_min", 0.0))) / 1000.0,
                y_min=float(box.get("ymin", box.get("y_min", 0.0))) / 1000.0,
                x_max=float(box.get("xmax", box.get("x_max", 1.0))) / 1000.0,
                y_max=float(box.get("ymax", box.get("y_max", 1.0))) / 1000.0,
            )
        else:
            bbox = VisionBoundingBox(x_min=0.0, y_min=0.0, x_max=1.0, y_max=1.0)
        detections.append(VisionDetection(label=label, confidence=confidence, bbox=bbox))
    return detections

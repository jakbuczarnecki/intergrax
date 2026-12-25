# © Artur Czarnecki. All rights reserved.

"""Speech adapter factory and runtime extra keys for speech tools."""

from __future__ import annotations

from intergrax.speech_adapters import SpeechAdapter, SpeechProfile, speech_profile_from_env


def build_speech_backend(*, profile: SpeechProfile | None = None) -> SpeechAdapter:
    resolved = profile or speech_profile_from_env()
    return resolved.create_adapter()


SPEECH_BACKEND_EXTRA_KEY = "speech_backend"
MODEL_INFERENCE_REGISTRY_EXTRA_KEY = "model_inference_registry"

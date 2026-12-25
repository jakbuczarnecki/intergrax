# © Artur Czarnecki. All rights reserved.

"""Remote serving adapter placeholder."""

from intergrax.model_inference.adapters.stub_ml import StubModelInferenceAdapter


# Legacy slug used in early harness registry wiring.
class MlInferenceHostAdapter(StubModelInferenceAdapter):
    """Placeholder slug for remote classical ML hosts (delegates to stub classifier)."""

    slug = "ml_inference_host"

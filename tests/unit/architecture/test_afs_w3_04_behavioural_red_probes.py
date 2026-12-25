"""AFS-W3-04 behavioural red-first probes for A4-030, A4-032b and WP2-OBS-03.

The fix commits added symbols (error classes, enum members) that their own tests import, so at the
parent of each fix those tests fail at collection, not on the defect. These probes import no
post-fix symbol: they drive the public wiring or adapter entry point and assert the safe outcome
(a refusal, or the absence of an ephemeral or fabricated result), so at the parent they fail on the
unsafe behaviour itself and at HEAD they pass.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytestmark = [pytest.mark.unit, pytest.mark.gate]


# --- A4-030: memory organization store and session storage admission ------------------------------


def _product_env(memory):
    from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
    from intergrax.integrations.registry.profile import IntegrationProfile

    env = ApplicationEnvironmentProfile.product_defaults(profile_id="afs.w304.mem")
    env.integration_profile = IntegrationProfile()
    env.memory_profile = memory
    return env


def test_a4_030_product_org_memory_without_store_must_not_be_silently_skipped() -> None:
    from intergrax.applications._shared.memory_wiring import resolve_memory_platform_wiring
    from intergrax.applications.contracts.environment_profile import MemoryProfile

    env = _product_env(MemoryProfile(enable_org_memory=True))
    try:
        wiring = resolve_memory_platform_wiring(env, tenant_id="tenant-afs")
    except Exception:  # noqa: BLE001 - any refusal is the safe outcome
        return
    assert wiring.organization_profile_store is not None, (
        "A4-030: PRODUCT composed with organization memory enabled but no organization store; "
        "the requirement was silently skipped"
    )


def test_a4_030_product_org_memory_on_document_store_must_not_use_in_memory_store() -> None:
    from intergrax.applications._shared.memory_wiring import resolve_memory_platform_wiring
    from intergrax.applications.contracts.environment_profile import MemoryProfile
    from intergrax.integrations.contracts.binding import IntegrationBinding
    from intergrax.integrations.providers.document_store.mongodb.manifest import MANIFEST
    from intergrax.integrations.registry.profile import IntegrationProfile
    from intergrax.runtime.organization.stores.in_memory_organization_profile_store import (
        InMemoryOrganizationProfileStore,
    )
    from tests.unit.integrations.providers.document_store.test_mongodb import _collection_factory

    factory, _ = _collection_factory()
    profile = IntegrationProfile(document_store=IntegrationBinding.from_manifest(MANIFEST))
    profile.options = {
        **(profile.options or {}),
        "mongodb": {
            "uri": "mongodb://localhost:27017",
            "database": "intergrax_test",
            "collection_name": "user_profiles",
            "collection_factory": factory,
        },
    }
    env = _product_env(MemoryProfile(enable_org_memory=True))
    env.integration_profile = profile
    try:
        wiring = resolve_memory_platform_wiring(env, tenant_id="tenant-afs")
    except Exception:  # noqa: BLE001
        return
    assert not isinstance(wiring.organization_profile_store, InMemoryOrganizationProfileStore), (
        "A4-030: PRODUCT composed an ephemeral in-memory organization store"
    )


def test_a4_030_product_persistent_memory_must_not_compose_in_memory_session_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from intergrax.applications._shared import memory_wiring as memory_wiring_module
    from intergrax.applications.contracts.environment_profile import MemoryProfile
    from intergrax.runtime.nexus.session.in_memory_session_storage import InMemorySessionStorage

    # The user-profile-store admission is isolated away so that only the session storage is judged.
    monkeypatch.setattr(memory_wiring_module, "validate_memory_platform_wiring_admission", lambda *a, **k: None)
    env = _product_env(MemoryProfile(enable_user_memory=True, enable_long_term_memory=True))
    try:
        wiring = memory_wiring_module.resolve_memory_platform_wiring(env, tenant_id="tenant-afs")
    except Exception:  # noqa: BLE001
        return
    assert not isinstance(wiring.session_storage, InMemorySessionStorage), (
        "A4-030: PRODUCT with persistent memory required composed ephemeral in-memory session storage"
    )


# --- A4-032b: sandbox root and isolation ----------------------------------------------------------


def _sandbox_env(sandbox):
    from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile

    base = ApplicationEnvironmentProfile.product_defaults(tool_ids=["sandbox.exec", "workspace.write_file"])
    return base.model_copy(update={"sandbox": sandbox})


def test_a4_032b_product_side_effect_tools_without_explicit_sandbox_root_must_not_compose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intergrax.applications._shared.sandbox_wiring import wire_sandbox_sessions
    from intergrax.applications.contracts.environment_profile import SandboxProfile
    from intergrax.runtime.sandbox.manager import ENV_SANDBOX_ROOT

    monkeypatch.delenv(ENV_SANDBOX_ROOT, raising=False)
    monkeypatch.chdir(tmp_path)
    env = _sandbox_env(SandboxProfile(root=None, enable_exec_tool=True))
    try:
        manager = wire_sandbox_sessions(env)
    except Exception:  # noqa: BLE001
        assert not (tmp_path / "build").exists()
        return
    pytest.fail(
        f"A4-032b: side-effect tools composed a sandbox without an explicit root (root={manager.root}); "
        f"cwd-relative default directory created: {(tmp_path / 'build').exists()}"
    )


def test_a4_032b_product_side_effect_tools_without_sandbox_profile_must_not_compose_without_isolation() -> None:
    from intergrax.applications._shared.sandbox_wiring import wire_sandbox_sessions

    env = _sandbox_env(None)
    try:
        manager = wire_sandbox_sessions(env)
    except Exception:  # noqa: BLE001
        return
    assert manager is not None, "A4-032b: side-effect tools composed with no sandbox isolation at all"


# --- WP2-OBS-03: vision stub substitution ---------------------------------------------------------


def _vision_fixture(tmp_path: Path):
    from intergrax.model_inference.contracts import ModelArtifact, ModelArtifactFormat, VisionInferenceRequest

    artifact = ModelArtifact(artifact_id="vision.test", slug="vision_serving", format=ModelArtifactFormat.REMOTE)
    image = tmp_path / "x.png"
    image.write_bytes(b"\x89PNG\r\n\x1a\n")
    request = VisionInferenceRequest(
        request_id="r1",
        artifact_id=artifact.artifact_id,
        media_uri=image.resolve().as_uri(),
    )
    return artifact, request


def test_wp2_obs_03_unconfigured_triton_must_not_return_stub_detections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intergrax.model_inference.adapters.triton_vision import TritonVisionServingAdapter

    monkeypatch.delenv(TritonVisionServingAdapter.ENV_URL, raising=False)
    artifact, request = _vision_fixture(tmp_path)
    try:
        result = TritonVisionServingAdapter(base_url="").detect(request, artifact=artifact)
    except Exception:  # noqa: BLE001
        return
    assert not result.detections, (
        f"WP2-OBS-03: unconfigured Triton backend fabricated {len(result.detections)} stub detection(s)"
    )


def test_wp2_obs_03_unconfigured_huggingface_must_not_return_stub_detections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from intergrax.model_inference.adapters.huggingface_inference_vision import HuggingFaceInferenceVisionAdapter

    for name in ("HUGGINGFACE_API_KEY",):
        monkeypatch.delenv(name, raising=False)
    artifact, request = _vision_fixture(tmp_path)
    try:
        result = HuggingFaceInferenceVisionAdapter(api_key="").detect(request, artifact=artifact)
    except Exception:  # noqa: BLE001
        return
    assert not result.detections, (
        f"WP2-OBS-03: unconfigured Hugging Face backend fabricated {len(result.detections)} stub detection(s)"
    )


def test_wp2_obs_03_stub_adapter_must_not_masquerade_as_a_real_engine_slug() -> None:
    from intergrax.model_inference.adapters.stub_vision import StubVisionInferenceAdapter

    assert StubVisionInferenceAdapter.slug != "yolo_ultralytics", (
        "WP2-OBS-03: the stub vision adapter reports the slug of the real ultralytics engine"
    )

# © Artur Czarnecki. All rights reserved.

"""APP-EVOL-7 — ApplicationPackage wiring."""

from __future__ import annotations

import pytest
from intergrax.applications._shared.environment_wiring import wire_application_environment
from intergrax.applications._shared.package_wiring import (
    PACKAGE_GATE_TENANT_ID,
    _validate_graph_spec_capabilities,
    build_application_package,
    collect_application_dependencies,
    compute_package_checksum,
    package_gate_memory_admission_evidence,
    package_gate_qualification,
    package_id_for_app,
    validate_application_package_closure,
)
from intergrax.applications._shared.product_manifest_registry import iter_strict_product_manifests
from intergrax.applications._shared.roster_agent_contract_authority import (
    StrictAgentContractAuthorityError,
    materialize_manifest_contract_authority_lab_compat,
)
from intergrax.applications._shared.strict_product_manifest_ci_gates import (
    manifest_ci_contract_authority,
)
from intergrax.applications.contracts.application_package import ApplicationDependencyKind
from intergrax.applications.contracts.environment_profile import ApplicationEnvironmentProfile
from intergrax.applications.contracts.graph_spec import ApplicationGraphSpec, GraphNode
from intergrax.applications.contracts.manifest import AgentBinding, ApplicationManifest

from echo.echo_agent import EchoAgent

pytestmark = [pytest.mark.unit, pytest.mark.gate]


@pytest.fixture(autouse=True)
def _explicit_gate_embedding_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    # Package-gate wiring fails closed without an explicit embedding binding (CFG R8, AFS-W7-05 C-1).
    monkeypatch.setenv("INTERGRAX_INTEGRATION_EMBEDDING_PROVIDER", "ollama")


def test_package_id_for_app() -> None:
    assert package_id_for_app("legal") == "com.intergrax.legal"


def test_collect_dependencies_includes_agent_and_profile() -> None:
    manifest = ApplicationManifest.lab(
        app_id="pkg_demo",
        name="Pkg Demo",
        route_prefix="/v1/pkg_demo",
        env_prefix="PKG_DEMO_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="pkg_demo.scaffold")
    deps = collect_application_dependencies(
        manifest,
        env,
        contract_authority=manifest_ci_contract_authority(manifest),
    )
    kinds = {dep.kind for dep in deps}
    assert ApplicationDependencyKind.AGENT in kinds
    assert ApplicationDependencyKind.PROFILE_FRAGMENT in kinds


@pytest.mark.no_ci
def test_strict_product_package_closure_passes() -> None:
    product_id, manifest = next(iter(iter_strict_product_manifests()))
    authority = manifest_ci_contract_authority(manifest)
    # STRICT hosts are wired only through the package-gate composition (explicit bindings).
    with package_gate_qualification(manifest.resolved_environment()) as run:
        wiring = wire_application_environment(
            manifest,
            run.composition_env,
            conformance_check=False,
            tenant_id=PACKAGE_GATE_TENANT_ID,
            memory_admission_evidence=package_gate_memory_admission_evidence(),
        )
        package = build_application_package(
            manifest,
            run.metadata_env,
            contract_authority=authority,
        )
        violations = validate_application_package_closure(
            package,
            manifest,
            run.metadata_env,
            wiring.registry_snapshot,
            capability_graph=wiring.capability_graph,
            contract_authority=authority,
        )
    assert violations == [], f"{product_id}: {violations}"


def test_graph_trigger_capability_not_required_on_roster() -> None:
    graph = ApplicationGraphSpec(
        nodes=[GraphNode(agent_id="EchoAgent")],
        trigger_capabilities=["echo.orchestration.pipeline"],
    )
    manifest = ApplicationManifest.lab(
        app_id="graph_trigger_demo",
        name="Graph Trigger Demo",
        route_prefix="/v1/graph_trigger_demo",
        env_prefix="GRAPH_TRIGGER_DEMO_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="graph_trigger_demo.scaffold").model_copy(
        update={"graph_spec": graph},
    )
    assert _validate_graph_spec_capabilities(manifest, env) == []


def test_graph_invalid_node_still_fails_closure() -> None:
    graph = ApplicationGraphSpec(
        nodes=[GraphNode(agent_id="missing_agent")],
        trigger_capabilities=["echo.orchestration.pipeline"],
    )
    manifest = ApplicationManifest.lab(
        app_id="graph_invalid_node_demo",
        name="Graph Invalid Node Demo",
        route_prefix="/v1/graph_invalid_node_demo",
        env_prefix="GRAPH_INVALID_NODE_DEMO_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo", capabilities=["echo.basic"])],
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="graph_invalid_node_demo.scaffold").model_copy(
        update={"graph_spec": graph},
    )
    violations = _validate_graph_spec_capabilities(manifest, env)
    assert any("not found on manifest roster" in violation for violation in violations)


def test_collect_dependencies_fail_closed_without_authority() -> None:
    manifest = ApplicationManifest.lab(
        app_id="no_authority_demo",
        name="No Authority Demo",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo")],
    )
    env = ApplicationEnvironmentProfile.product_defaults(profile_id="no_authority_demo.scaffold")
    with pytest.raises(StrictAgentContractAuthorityError):
        collect_application_dependencies(manifest, env, contract_authority=None)


def test_package_checksum_is_stable() -> None:
    manifest = ApplicationManifest.lab(
        app_id="checksum_demo",
        name="Checksum Demo",
        route_prefix="/v1/checksum_demo",
        env_prefix="CHECKSUM_DEMO_",
        agents=[AgentBinding.mount(EchoAgent, contract_id="echo")],
    )
    env = ApplicationEnvironmentProfile.lab_defaults(profile_id="checksum_demo.scaffold")
    package = build_application_package(
        manifest,
        env,
        contract_authority=materialize_manifest_contract_authority_lab_compat(manifest),
    )
    assert package.distribution.checksum == compute_package_checksum(
        package.model_copy(
            update={
                "distribution": package.distribution.model_copy(update={"checksum": ""}),
            },
        ),
    )

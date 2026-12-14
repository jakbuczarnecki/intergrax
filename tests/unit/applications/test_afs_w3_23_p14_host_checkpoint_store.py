# © Artur Czarnecki. All rights reserved.

"""AFS-W3-23-P14: every host opens one task checkpoint store and gives it to runtime, scheduler, task control."""

from __future__ import annotations

import ast
import inspect
from types import ModuleType

import pytest
from intergrax.scaffold import new_application, new_application_product
from intergrax.scaffold.application_names import ScaffoldApplicationNames

pytestmark = [pytest.mark.unit, pytest.mark.gate]

_HOST_FACTORIES = (
    "legal_application.host.factory",
    "research_application.host.factory",
    "dispute_sim_application.host.factory",
    "governed_contractor_application.host.factory",
    "intergrax_assistant_application.host.factory",
    "poc_template_application.host.factory",
    "attestation_demo.host.factory",
)


def _load(module_name: str) -> ModuleType:
    import importlib

    return importlib.import_module(module_name)


def _assert_shared_store_source(source: str, *, scheduler_expected: bool = True) -> None:
    tree = ast.parse(source)
    opened: list[int] = []
    consumers: dict[str, list[int]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            func = node.value.func
            if (
                isinstance(func, ast.Name)
                and func.id == "open_default_task_checkpoint_persistence"
                and any(isinstance(t, ast.Name) and t.id == "checkpoint_store" for t in node.targets)
            ):
                opened.append(node.lineno)
        if isinstance(node, ast.Call):
            name = node.func.id if isinstance(node.func, ast.Name) else None
            if name in {
                "build_harness_host_runtime",
                "wire_harness_host_long_running_scheduler",
                "wire_harness_task_control",
            } and any(
                kw.arg == "checkpoint_store" and isinstance(kw.value, ast.Name) and kw.value.id == "checkpoint_store"
                for kw in node.keywords
            ):
                consumers.setdefault(name, []).append(node.lineno)
    assert len(opened) == 1, "the host opens exactly one task checkpoint store"
    required = {"build_harness_host_runtime", "wire_harness_task_control"}
    if scheduler_expected:
        required.add("wire_harness_host_long_running_scheduler")
    assert required <= set(consumers)
    assert opened[0] < consumers["build_harness_host_runtime"][0], "the store is opened before the runtime is built"


@pytest.mark.parametrize("module_name", _HOST_FACTORIES)
def test_host_factory_shares_one_checkpoint_store_with_runtime_scheduler_and_task_control(module_name: str) -> None:
    # The attestation demo composes no scheduler; its other consumers still share the one store.
    _assert_shared_store_source(
        inspect.getsource(_load(module_name)),
        scheduler_expected=not module_name.startswith("attestation_demo"),
    )


@pytest.mark.parametrize(
    "factory_source",
    [new_application._factory_py, new_application_product.factory_py],
    ids=["lab", "product"],
)
def test_scaffolded_factory_shares_one_checkpoint_store(factory_source) -> None:
    names = ScaffoldApplicationNames.resolve("example_application")
    source = factory_source(names)
    runtime_call = source.split("runtime = build_harness_host_runtime(", 1)[1].split("host_execution = ", 1)[0]
    assert "checkpoint_store=checkpoint_store," in runtime_call
    assert source.index("checkpoint_store = open_default_task_checkpoint_persistence(") < source.index(
        "runtime = build_harness_host_runtime("
    )
    assert source.count("checkpoint_store = open_default_task_checkpoint_persistence(") == 1

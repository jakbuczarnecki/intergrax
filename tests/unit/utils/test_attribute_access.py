# © Artur Czarnecki. All rights reserved.

"""The attribute-access bridge resolves names exactly like ``getattr``."""

from __future__ import annotations

import types

import pytest
from intergrax.utils.attribute_access import is_callable_attr, optional, optional_bool, optional_str


class _Base:
    inherited = "from-base"


class _Sample(_Base):
    flag = True

    def method(self) -> str:
        return "called"

    @property
    def broken(self) -> str:
        raise AttributeError("broken")

    @property
    def failing(self) -> str:
        raise RuntimeError("failing")


class _Dynamic:
    def __getattr__(self, name: str) -> str:
        if name.startswith("dyn_"):
            return name
        raise AttributeError(name)


@pytest.mark.unit
def test_class_attributes_including_inherited_are_visible() -> None:
    assert optional(_Sample, "inherited") == "from-base"
    assert optional(_Sample, "__name__") == "_Sample"
    assert optional_bool(_Sample, "flag") is True
    assert is_callable_attr(_Sample, "method") is True


@pytest.mark.unit
def test_module_attributes_and_module_getattr_are_visible() -> None:
    module = types.ModuleType("sample_module")
    module.value = 3

    def _module_getattr(name: str) -> str:
        if name == "lazy":
            return "loaded"
        raise AttributeError(name)

    module.__getattr__ = _module_getattr

    assert optional(module, "value") == 3
    assert optional_str(module, "lazy") == "loaded"
    assert optional(module, "absent", None) is None


@pytest.mark.unit
def test_instance_getattr_hook_and_defaults() -> None:
    assert optional(_Dynamic(), "dyn_name") == "dyn_name"
    assert optional_str(_Dynamic(), "other", default="d") == "d"
    assert optional_bool(_Sample(), "absent", default=True) is True
    assert is_callable_attr(_Sample(), "absent") is False


@pytest.mark.unit
def test_missing_attribute_without_default_raises() -> None:
    with pytest.raises(AttributeError):
        optional(_Sample(), "absent")


@pytest.mark.unit
def test_only_attribute_error_selects_the_default() -> None:
    assert optional(_Sample(), "broken", "fallback") == "fallback"
    with pytest.raises(RuntimeError):
        optional(_Sample(), "failing", "fallback")

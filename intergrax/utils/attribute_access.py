# © Artur Czarnecki. All rights reserved.

"""Centralized dynamic attribute access for vendor/SDK boundaries (no getattr at call sites)."""

from __future__ import annotations

from typing import overload

_MISSING = object()


@overload
def optional(obj: object, name: str) -> object: ...


@overload
def optional[T](obj: object, name: str, default: T) -> object | T: ...


def optional(obj: object, name: str, default: object = _MISSING) -> object:
    try:
        return getattr(obj, name)
    except AttributeError:
        if default is _MISSING:
            raise
        return default


def optional_bool(obj: object, name: str, *, default: bool = False) -> bool:
    try:
        return bool(getattr(obj, name))
    except AttributeError:
        return default


def optional_str(obj: object, name: str, *, default: str = "") -> str:
    try:
        value = getattr(obj, name)
    except AttributeError:
        return default
    if value is None:
        return default
    return str(value)


def is_callable_attr(obj: object, name: str) -> bool:
    try:
        value = getattr(obj, name)
    except AttributeError:
        return False
    return callable(value)

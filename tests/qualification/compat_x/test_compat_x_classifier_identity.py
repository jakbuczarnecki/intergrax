# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-CLX (S2-F7): the classifier sources, with their helpers, are pinned and checked."""

from __future__ import annotations

import pytest
from tests.qualification.compat_x import _compat_x_classifier_identity as identity

_HELPER = "testing_support/relocated_application_modules.py"


def test_the_live_classifier_sources_equal_the_pins() -> None:
    assert identity.identity_violations() == []


def test_the_relocated_modules_helper_is_part_of_the_identity() -> None:
    assert _HELPER in identity.CLASSIFIER_SOURCE_BLOBS


@pytest.mark.parametrize("changed", sorted(identity.CLASSIFIER_SOURCE_BLOBS))
def test_negative_a_changed_source_is_red(changed: str) -> None:
    def read(path: str) -> bytes:
        data = identity.read_source_bytes(path)
        return data + b"# seeded change\n" if path == changed else data

    assert identity.identity_violations(read_bytes=read) == [f"changed_without_re_pin:{changed}"]


def test_negative_a_helper_outside_the_pins_is_red() -> None:
    pins = {path: blob for path, blob in identity.CLASSIFIER_SOURCE_BLOBS.items() if path != _HELPER}
    assert identity.identity_violations(pins=pins) == [f"unpinned_dependency:{_HELPER}"]


def test_negative_a_missing_source_is_red() -> None:
    pins = {**identity.CLASSIFIER_SOURCE_BLOBS, "testing_support/no_such_classifier_helper.py": "0" * 40}
    assert identity.identity_violations(pins=pins) == ["missing_source:testing_support/no_such_classifier_helper.py"]


def test_the_blob_id_is_the_git_one() -> None:
    assert identity.blob_id(_HELPER, b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"

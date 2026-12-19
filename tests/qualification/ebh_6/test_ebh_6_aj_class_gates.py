# © Artur Czarnecki. All rights reserved.

"""T-CLS-A..J parametrized class gates — one pytest node per applicable layer×class."""

from __future__ import annotations

import pytest
from tests.qualification.ebh_6._aj_class_gate_scan import (
    assert_no_forbidden_vendor_literals_in_text,
    assert_no_shadow_selector_markers,
    assert_no_vendor_sdk_imports_in_text,
    class_g_violates_non_authority,
    iter_applicable_layer_class_pairs,
    run_class_gate_scan,
)

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_PAIRS = iter_applicable_layer_class_pairs()
_PAIR_IDS = [f"{layer}-{cls}" for layer, cls in _PAIRS]


@pytest.mark.parametrize(("layer", "detection_class"), _PAIRS, ids=_PAIR_IDS)
def test_ebh6_aj_class_gate(layer: str, detection_class: str) -> None:
    run_class_gate_scan(layer, detection_class)


def test_ebh6_aj_negative_class_a_vendor_sdk_import() -> None:
    bad = "import openai\n"
    with pytest.raises(AssertionError, match="vendor SDK"):
        assert_no_vendor_sdk_imports_in_text(bad, "fake/layer/module.py", skip_provider_tree=False)


def test_ebh6_aj_negative_class_d_shadow_selector() -> None:
    bad = "graph_store_backend = object()\n"
    with pytest.raises(AssertionError, match="shadow selector"):
        assert_no_shadow_selector_markers(bad, "fake/shadow.py")


def test_ebh6_aj_negative_class_b_hardcoding_literal() -> None:
    with pytest.raises(AssertionError, match="forbidden vendor literal"):
        assert_no_forbidden_vendor_literals_in_text('x = "openai"\n', "fake/layer.py")


def test_ebh6_aj_class_g_prose_claiming_metrics_authoritative_is_flagged() -> None:
    text = "# metrics are authoritative for task state\n"
    assert class_g_violates_non_authority(text, "intergrax/runtime/x.py")


def test_ebh6_aj_class_g_identifier_only_authoritative_is_not_flagged() -> None:
    text = "metrics = 1\nauthoritative_decision_exposure = None\ntask_result_authoritative_exposure_defaults()\n"
    assert not class_g_violates_non_authority(text, "intergrax/runtime/x.py")


def test_ebh6_aj_class_g_non_authoritative_exemption_is_kept() -> None:
    text = "# metrics are authoritative here, but this is non-authoritative output\n"
    assert not class_g_violates_non_authority(text, "intergrax/runtime/x.py")
    assert not class_g_violates_non_authority("metrics authoritative", "intergrax/observability/x.py")

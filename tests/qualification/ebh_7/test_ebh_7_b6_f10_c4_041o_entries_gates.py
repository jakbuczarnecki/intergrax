# © Artur Czarnecki. All rights reserved.

"""B6-F10 C4 classifier entries for three paths that the P8 repair loop made UNKNOWN (T-IGX-041-O).

PR 584 (T-IGX-041-M) and PR 583 (T-IGX-041-N) changed three paths that no rule classified. Each now has one exact-path
rule. The default classification is unchanged: a path under no rule is still ``UNKNOWN`` and still blocks
``C4-UNCLASSIFIED``. All checks run on identity-neutral canonical inputs, as in the T-IGX-041-K gates.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
from tests.qualification.ebh_7._ebh7_f10_canonical_inputs import (
    C4_RULES,
    F10Inputs,
    cached_canonical_f10_inputs,
)
from tests.qualification.ebh_7._ebh7_f10_ecap_normative_matrix import (
    certify_f10,
    classify_change,
)
from tests.qualification.ebh_7._ebh7_f10_types import (
    ChangeClass,
    EcapGate,
    GateVerdict,
    QualificationResult,
    ResultStatus,
)
from tests.qualification.ebh_7._ebh7_l3_profile_coverage import argv_covers_pytest_node

pytestmark = [pytest.mark.unit, pytest.mark.gate, pytest.mark.qualification]

_CLIENTS = "intergrax/integrations/_shared/p3/clients.py"
_COMPOSITION = "platform_proofs/scenarios/ai_incident_investigation/application/runtime_composition.py"
_DESCRIPTOR = "platform_proofs/scenarios/indirect_prompt_injection/proof.json"

_EXPECTED: dict[str, tuple[ChangeClass, ...]] = {
    _CLIENTS: (ChangeClass.VENDOR_BACKEND, ChangeClass.SECURITY_GOVERNANCE_TENANT),
    _COMPOSITION: (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
    _DESCRIPTOR: (ChangeClass.QUALIFICATION_INFRASTRUCTURE,),
}
# Since the per-component rules (AFS-W3-22-P71) only the composition entry is the sole rule of its path: the
# siblings of the p3 clients and of the injection descriptor are classified by the component rules
# `intergrax/integrations/_shared/` and `platform_proofs/scenarios/indirect_prompt_injection/`.
_ONLY_EXACT: tuple[str, ...] = (_COMPOSITION,)
_COVERED_BY_COMPONENT_RULE: tuple[str, ...] = (_CLIENTS, _DESCRIPTOR)
_SIBLING_PATHS = (
    "platform_proofs/scenarios/ai_incident_investigation/application/zz_unclassified.py",
    "platform_proofs/scenarios/zz_unclassified/proof.json",
)


def _neutral() -> F10Inputs:
    """Canonical inputs of the pinned range with the (intentionally broken until re-pin) tree identity neutralised."""
    return replace(cached_canonical_f10_inputs(), identity_violations=())


def _result(inputs: F10Inputs, obligation_id: str) -> QualificationResult:
    cert = certify_f10(inputs)
    return next(r for r in cert.results if r.obligation.obligation_id == obligation_id)


def _without_entries(inputs: F10Inputs) -> F10Inputs:
    return replace(inputs, c4_rules=tuple(rule for rule in inputs.c4_rules if rule.prefix not in _EXPECTED))


def _with_paths(base: F10Inputs, paths: tuple[str, ...]) -> tuple[str, ...]:
    """Changed paths of ``base`` plus the given paths that the range does not already hold (never a duplicate)."""
    return (*base.changed_paths, *(path for path in paths if path not in base.changed_paths))


# --- negatives: the default is unchanged ------------------------------------------------------------------------


@pytest.mark.parametrize("path", _SIBLING_PATHS)
def test_f10_c4_041o_sibling_of_an_entry_stays_unknown_and_blocks(path: str) -> None:
    base = _neutral()
    assert classify_change(path, base) == (ChangeClass.UNKNOWN,)
    inputs = replace(base, changed_paths=(*base.changed_paths, path))
    result = _result(inputs, "C4-UNCLASSIFIED")
    assert result.status is ResultStatus.FAIL
    assert any(f"unclassified change {path}" in reason for reason in result.reasons), result.reasons
    assert certify_f10(inputs).verdict(EcapGate.C4).verdict is GateVerdict.BLOCKED


def test_f10_c4_041o_default_is_unknown_and_no_rule_carries_unknown() -> None:
    inputs = _neutral()
    assert classify_change("zz_041o_no_rule/x.py", inputs) == (ChangeClass.UNKNOWN,)
    assert all(ChangeClass.UNKNOWN not in rule.classes for rule in inputs.c4_rules)


def test_f10_c4_041o_each_entry_occurs_exactly_once() -> None:
    prefixes = [rule.prefix for rule in C4_RULES]
    for path in _EXPECTED:
        assert prefixes.count(path) == 1, path


def test_f10_c4_041o_removing_the_entries_reopens_exactly_the_exact_only_path() -> None:
    base = _neutral()
    paths = _ONLY_EXACT
    closed = replace(base, changed_paths=_with_paths(base, paths))
    assert _result(closed, "C4-UNCLASSIFIED").status is ResultStatus.PASS
    assert certify_f10(closed).verdict(EcapGate.C4).verdict is GateVerdict.PASS

    reopened = _without_entries(closed)
    result = _result(reopened, "C4-UNCLASSIFIED")
    assert result.status is ResultStatus.FAIL
    for path in paths:
        assert sum(1 for reason in result.reasons if reason == f"unclassified change {path}") == 1, result.reasons
    assert len(result.reasons) == len(paths), result.reasons
    assert certify_f10(reopened).verdict(EcapGate.C4).verdict is GateVerdict.BLOCKED


@pytest.mark.parametrize("path", sorted(_ONLY_EXACT))
def test_f10_c4_041o_removing_one_entry_reopens_exactly_that_path(path: str) -> None:
    base = _neutral()
    closed = replace(base, changed_paths=_with_paths(base, _ONLY_EXACT))
    assert _result(closed, "C4-UNCLASSIFIED").status is ResultStatus.PASS

    reopened = replace(closed, c4_rules=tuple(rule for rule in closed.c4_rules if rule.prefix != path))
    result = _result(reopened, "C4-UNCLASSIFIED")
    assert result.status is ResultStatus.FAIL
    assert list(result.reasons) == [f"unclassified change {path}"], result.reasons
    assert certify_f10(reopened).verdict(EcapGate.C4).verdict is GateVerdict.BLOCKED


def test_f10_c4_041o_reopen_check_does_not_depend_on_the_paths_being_in_the_range() -> None:
    base = _neutral()
    paths = _ONLY_EXACT
    without = replace(base, changed_paths=tuple(p for p in base.changed_paths if p not in _ONLY_EXACT))
    assert not any(path in without.changed_paths for path in paths)
    closed = replace(without, changed_paths=_with_paths(without, paths))
    assert _result(closed, "C4-UNCLASSIFIED").status is ResultStatus.PASS

    reopened = _without_entries(closed)
    result = _result(reopened, "C4-UNCLASSIFIED")
    assert result.status is ResultStatus.FAIL
    for path in paths:
        assert sum(1 for reason in result.reasons if reason == f"unclassified change {path}") == 1, result.reasons
    assert len(result.reasons) == len(paths), result.reasons
    assert certify_f10(reopened).verdict(EcapGate.C4).verdict is GateVerdict.BLOCKED


@pytest.mark.parametrize("path", sorted(_COVERED_BY_COMPONENT_RULE))
def test_f10_c4_041o_removing_the_exact_entry_leaves_the_component_rule(path: str) -> None:
    base = _neutral()
    without = tuple(rule for rule in base.c4_rules if rule.prefix != path)
    reduced = replace(base, c4_rules=without)
    classes = classify_change(path, reduced)
    assert classes != (ChangeClass.UNKNOWN,), path
    assert set(classes) <= set(_EXPECTED[path]), (path, classes)


def test_f10_c4_041o_with_paths_appends_only_missing_paths() -> None:
    base = _neutral()
    paths = tuple(_EXPECTED)
    first, *others = paths
    synthetic = replace(base, changed_paths=("zz_q/a.py", first))
    assert _with_paths(synthetic, paths) == ("zz_q/a.py", first, *others)

    present = tuple(path for path in paths if path in base.changed_paths)
    assert _with_paths(base, present) == base.changed_paths


# --- positives: the three entries -------------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(_EXPECTED))
def test_f10_c4_041o_path_is_classified_as_documented(path: str) -> None:
    assert classify_change(path, _neutral()) == _EXPECTED[path]


@pytest.mark.parametrize("path", sorted(_EXPECTED))
def test_f10_c4_041o_entry_is_an_exact_path_with_a_reason(path: str) -> None:
    rules = [rule for rule in C4_RULES if rule.prefix == path]
    assert len(rules) == 1, path
    assert not path.endswith("/")
    assert rules[0].reason.strip()
    assert rules[0].classes == _EXPECTED[path]


def test_f10_c4_041o_classes_have_regression_nodes_bound_to_the_replay_profile() -> None:
    inputs = _neutral()
    unbound: list[str] = []
    for change_class in {c for classes in _EXPECTED.values() for c in classes}:
        nodes = inputs.c4_class_regressions.get(change_class, ())
        assert nodes, f"class {change_class.value} has no regression nodes"
        unbound += [f"{change_class.value}: {n}" for n in nodes if not argv_covers_pytest_node(n, inputs.profile_argv)]
    assert unbound == []

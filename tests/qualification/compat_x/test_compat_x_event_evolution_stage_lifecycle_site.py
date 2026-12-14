# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01-RP9 - the ADAS stage-lifecycle bus sink is a classified non-persisted construction site.

``RuntimeBusStageEventSink.emit`` builds a fresh canonical ``RuntimeEvent`` from a live
``AgentDesignEvent`` (default ``schema_version``, no stored or wire data) and hands it to
``RuntimeEventBus.record``, which persists through its validating port. The positive tests pin the
classification; the negative tests pin that the rule is narrow (path + enclosing function) and that
wire-shaped construction in the same function is still refused.
"""

from __future__ import annotations

import ast

from tests.qualification.compat_x._compat_x_event_evolution_r3_r1 import (
    RuntimeEventReaderClassificationEvidence,
    RuntimeEventReaderDisposition,
    RuntimeEventReaderSite,
    classify_runtime_event_constructor_site,
    collect_event_evolution_r3_r1_violations,
    discover_runtime_event_reader_sites,
    validate_constructor_positive_evidence_rule_integrity,
)

_SINK = "intergrax/runtime/adaptive/agent_design_search/stage_lifecycle.py"
_EVIDENCE = RuntimeEventReaderClassificationEvidence.ADAS_STAGE_LIFECYCLE_BUS_SINK_EVENT_EMISSION
_UNCLASSIFIED = RuntimeEventReaderDisposition.UNCLASSIFIED


def _sink_sites() -> tuple[RuntimeEventReaderSite, ...]:
    return tuple(
        s
        for s in discover_runtime_event_reader_sites()
        if s.module_path == _SINK and s.operation == "RuntimeEvent(...)"
    )


def test_stage_sink_constructor_site_is_discovered_once_and_non_persisted() -> None:
    sites = _sink_sites()
    assert len(sites) == 1
    assert sites[0].qualname == "emit"
    assert sites[0].disposition is RuntimeEventReaderDisposition.NON_PERSISTED_CONSTRUCTION
    assert sites[0].classification_evidence is _EVIDENCE


def test_stage_sink_rule_integrity_is_clean_and_no_violation_names_the_site() -> None:
    assert validate_constructor_positive_evidence_rule_integrity() == ()
    assert not [v for v in collect_event_evolution_r3_r1_violations() if _SINK in v]


def test_stage_sink_rule_requires_exact_function() -> None:
    assert classify_runtime_event_constructor_site(_SINK, "emit") == (
        RuntimeEventReaderDisposition.NON_PERSISTED_CONSTRUCTION,
        _EVIDENCE,
    )
    # another function in the same module
    assert classify_runtime_event_constructor_site(_SINK, "_emit")[0] is _UNCLASSIFIED
    assert classify_runtime_event_constructor_site(_SINK, "RuntimeBusStageEventSink.emit")[0] is _UNCLASSIFIED


def test_stage_sink_rule_requires_exact_module() -> None:
    other = "intergrax/runtime/adaptive/agent_design_search/other_lifecycle.py"
    assert classify_runtime_event_constructor_site(other, "emit")[0] is _UNCLASSIFIED


def test_stage_sink_rule_rejects_wire_shaped_construction_in_the_same_function() -> None:
    for source in (
        "RuntimeEvent(**payload)",
        "RuntimeEvent(**json.loads(text))",
        "RuntimeEvent(schema_version=data['schema_version'])",
    ):
        call = ast.parse(source).body[0].value  # type: ignore[attr-defined]
        assert isinstance(call, ast.Call)
        assert classify_runtime_event_constructor_site(_SINK, "emit", call_node=call)[0] is _UNCLASSIFIED, source
    assert classify_runtime_event_constructor_site(_SINK, "emit", force_persisted_reconstruction=True)[0] is (
        _UNCLASSIFIED
    )


def test_stage_sink_unclassified_site_still_fails_the_r3_r1_gate() -> None:
    site = RuntimeEventReaderSite(
        module_path=_SINK,
        line=1,
        qualname="_emit",
        operation="RuntimeEvent(...)",
        disposition=_UNCLASSIFIED,
        classification_evidence=RuntimeEventReaderClassificationEvidence.UNSPECIFIED,
    )
    injected = collect_event_evolution_r3_r1_violations(extra_reader_sites=(site,))
    assert [v for v in injected if _SINK in v and "unclassified" in v]

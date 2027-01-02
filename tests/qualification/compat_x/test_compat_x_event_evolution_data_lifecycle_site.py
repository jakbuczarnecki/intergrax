# © Artur Czarnecki. All rights reserved.

"""AHS-W7-02 - the ADAS data-lifecycle bus sink is a classified non-persisted construction site.

``RuntimeBusDataLifecycleEventSink.emit`` builds a fresh canonical ``RuntimeEvent`` from a live
``AdasDataLifecycleEvent`` (default ``schema_version``, no stored or wire data) and hands it to
``RuntimeEventBus.record``. The positive test pins the classification; the negative tests pin that
the rule is narrow (path + enclosing function) and that wire-shaped construction is still refused.
"""

from __future__ import annotations

import ast

import pytest
from tests.qualification.compat_x._compat_x_event_evolution_r3_r1 import (
    RuntimeEventReaderClassificationEvidence,
    RuntimeEventReaderDisposition,
    classify_runtime_event_constructor_site,
    discover_runtime_event_reader_sites,
)

pytestmark = pytest.mark.unit

_SINK = "intergrax/runtime/adaptive/agent_design_search/data_lifecycle.py"
_EVIDENCE = RuntimeEventReaderClassificationEvidence.ADAS_DATA_LIFECYCLE_BUS_SINK_EVENT_EMISSION
_UNCLASSIFIED = RuntimeEventReaderDisposition.UNCLASSIFIED


def test_data_sink_constructor_site_is_discovered_once_and_non_persisted() -> None:
    sites = [
        s
        for s in discover_runtime_event_reader_sites()
        if s.module_path == _SINK and s.operation == "RuntimeEvent(...)"
    ]
    assert len(sites) == 1
    assert sites[0].qualname == "emit"
    assert sites[0].disposition is RuntimeEventReaderDisposition.NON_PERSISTED_CONSTRUCTION
    assert sites[0].classification_evidence is _EVIDENCE


def test_data_sink_rule_requires_exact_module_and_function() -> None:
    other = "intergrax/runtime/adaptive/agent_design_search/other_lifecycle.py"
    assert classify_runtime_event_constructor_site(other, "emit")[0] is _UNCLASSIFIED
    assert classify_runtime_event_constructor_site(_SINK, "_emit")[0] is _UNCLASSIFIED


@pytest.mark.parametrize(
    "source",
    [
        "RuntimeEvent(**payload)",
        "RuntimeEvent(**json.loads(text))",
        "RuntimeEvent(schema_version=data['schema_version'])",
    ],
)
def test_data_sink_rule_rejects_wire_shaped_construction(source: str) -> None:
    call = ast.parse(source).body[0].value  # type: ignore[attr-defined]
    assert isinstance(call, ast.Call)
    assert classify_runtime_event_constructor_site(_SINK, "emit", call_node=call)[0] is _UNCLASSIFIED

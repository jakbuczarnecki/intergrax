# © Artur Czarnecki. All rights reserved.

"""ECS-S2-01 F1 - the skill host lifecycle evidence append is a classified COMPAT-X persistence site.

``SecurityAuditSkillLifecycleEvidence.record`` delegates to an injected ``SecurityAuditSink`` (the
evidence-plane trail normalizes its port through the validating wrapper; the in-memory trail persists
nothing). The classification is bound to exact path, qualname and callee; the same callee elsewhere,
or another function in the same module, stays UNCLASSIFIED.
"""

from __future__ import annotations

from tests.qualification.compat_x._compat_x_event_evolution_inventory import (
    RuntimeEventCallSiteClassificationEvidence,
    RuntimeEventPersistenceCallSite,
    RuntimeEventWritePathDisposition,
    classify_runtime_event_append_call_site,
    collect_event_evolution_r3_p0_gate_violations,
    discover_runtime_event_persistence_call_sites,
)

_MODULE = "intergrax/skills/host_lifecycle.py"
_QUALNAME = "record"
_CALLEE = "self.trail.append"
_UNCLASSIFIED = RuntimeEventWritePathDisposition.UNCLASSIFIED


def test_ecs_s2_01_f1_skill_lifecycle_site_is_discovered_and_classified() -> None:
    sites = [s for s in discover_runtime_event_persistence_call_sites() if s.module_path == _MODULE]
    assert [(s.qualname, s.callee_expr) for s in sites] == [(_QUALNAME, _CALLEE)]
    assert sites[0].disposition is RuntimeEventWritePathDisposition.NON_EVENT_APPEND
    assert (
        sites[0].classification_evidence
        is RuntimeEventCallSiteClassificationEvidence.SKILL_HOST_LIFECYCLE_EVIDENCE_SINK
    )
    assert collect_event_evolution_r3_p0_gate_violations() == ()


def test_ecs_s2_01_f1_rule_requires_exact_path_qualname_and_callee() -> None:
    assert classify_runtime_event_append_call_site(_MODULE, _QUALNAME, _CALLEE).disposition is (
        RuntimeEventWritePathDisposition.NON_EVENT_APPEND
    )
    # same callee in another path
    assert classify_runtime_event_append_call_site("intergrax/skills/other.py", _QUALNAME, _CALLEE).disposition is (
        _UNCLASSIFIED
    )
    # same callee in another function or class of the same module
    assert classify_runtime_event_append_call_site(_MODULE, "record_evidence", _CALLEE).disposition is (_UNCLASSIFIED)
    assert classify_runtime_event_append_call_site(_MODULE, "<module>", _CALLEE).disposition is _UNCLASSIFIED
    # another callee (a raw backend handle) in the classified function
    assert classify_runtime_event_append_call_site(_MODULE, _QUALNAME, "self._store.append").disposition is (
        _UNCLASSIFIED
    )


def test_ecs_s2_01_f1_unclassified_twin_site_still_fails_the_p0_gate() -> None:
    site = RuntimeEventPersistenceCallSite(
        module_path="intergrax/skills/other.py",
        lineno=1,
        qualname=_QUALNAME,
        callee_expr=_CALLEE,
        disposition=_UNCLASSIFIED,
    )
    violations = collect_event_evolution_r3_p0_gate_violations(extra_persistence_call_sites=(site,))
    assert any(v.startswith("unclassified persistence append") for v in violations)

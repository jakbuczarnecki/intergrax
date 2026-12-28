# © Artur Czarnecki. All rights reserved.

"""Synthetic REF-2 cases: order events of two tenants, fault plans and the expected effects.

Generated from code, deterministically. Each case is one fixture load for the stub systems.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Final

from agents.scenario_factory.canonical import canonical_digest, canonical_json_bytes
from intergrax.integrations.contracts.external_contract_compatibility import (
    ExternalContractCompatibilityOutcome,
)
from tests.qualification.scenario_factory_x.common.dataset import ReferenceCase, ReferenceDataset

from .drift import assess_event
from .faults import Fault, FaultKind, FaultPlan
from .profile import profile_selection
from .schemas import SOURCE_SCHEMA_V1, TARGET_SCHEMA_V1, map_to_target

DATASET_ID: Final = "sfx.ref2.order_events"
DATASET_VERSION: Final = "2"
TENANTS: Final = ("tenant-alpha", "tenant-beta")
MAX_ATTEMPTS: Final = 4
# Small enough for one case message to fit the context budget of a sandbox run.
EVENTS_PER_TENANT: Final = 11
_STATUSES: Final = ("created", "confirmed", "shipped", "cancelled")

SCHEMA_DRIFT: Final = "SCHEMA_DRIFT"
TENANT_MISMATCH: Final = "TENANT_MISMATCH"
RETRY_EXHAUSTED: Final = "RETRY_EXHAUSTED"

# Drift variants: unannounced rename, unannounced type change, unannounced added field, new version.
_DRIFTS: Final = ("renamed_field", "type_change", "added_field", "new_version")


def _event(tenant: str, number: int) -> dict[str, Any]:
    short = tenant.removeprefix("tenant-")
    return {
        "schema_version": SOURCE_SCHEMA_V1,
        "event_id": f"evt-{short}-{number:03d}",
        "tenant_id": tenant,
        "order_id": f"ord-{short}-{number:03d}",
        "status": _STATUSES[number % len(_STATUSES)],
        "amount_minor": 1000 + 137 * number + (5 if tenant == TENANTS[1] else 0),
        "currency": "EUR" if tenant == TENANTS[0] else "PLN",
        "occurred_at": f"2026-03-{1 + number % 28:02d}T09:{number % 60:02d}:00Z",
    }


def _drifted(event: dict[str, Any], variant: str) -> dict[str, Any]:
    changed = dict(event)
    if variant == "renamed_field":
        changed["amount"] = changed.pop("amount_minor")
    elif variant == "type_change":
        changed["amount_minor"] = str(changed["amount_minor"])
    elif variant == "added_field":
        changed["discount_minor"] = 0
    else:
        changed["schema_version"] = "order_event.v2"
    return changed


def _base_events() -> dict[str, list[dict[str, Any]]]:
    return {t: [_event(t, n) for n in range(1, EVENTS_PER_TENANT + 1)] for t in TENANTS}


def _key(tenant: str, number: int) -> str:
    return f"evt-{tenant.removeprefix('tenant-')}-{number:03d}"


def _faults(kind: FaultKind, numbers: tuple[int, ...], failures: int = 1) -> tuple[Fault, ...]:
    return tuple(Fault(t, _key(t, n), kind, failures) for t in TENANTS for n in numbers)


def expected_outcome(events: Mapping[str, list[dict[str, Any]]], plan: FaultPlan) -> dict[str, Any]:
    """Effects, dead letters and drifted events a correct run produces for these inputs."""
    effects: list[dict[str, Any]] = []
    dead: list[dict[str, Any]] = []
    drifted: list[list[str]] = []
    for tenant, items in events.items():
        for event in items:
            event_id = event["event_id"]
            digest = canonical_digest(event)
            outcome = assess_event(tenant, event).outcome
            if outcome is not ExternalContractCompatibilityOutcome.COMPATIBLE:
                drifted.append([tenant, event_id])
                dead.append(_dead(tenant, event_id, SCHEMA_DRIFT, digest))
                continue
            fault = plan.write_fault(tenant, event_id, MAX_ATTEMPTS)
            # A storm longer than the retry budget never gets through.
            if fault is not None and fault.kind is not FaultKind.UNKNOWN_OUTCOME:
                dead.append(_dead(tenant, event_id, RETRY_EXHAUSTED, digest))
                continue
            effects.append({"tenant_id": tenant, "record": map_to_target(event)})
    # A leaked foreign event is refused under the stream it appeared in.
    for fault in plan.faults:
        if fault.kind is FaultKind.TENANT_CROSSOVER:
            event = next(e for e in events[fault.tenant_id] if e["event_id"] == fault.event_id)
            for stream in events:
                if stream != fault.tenant_id:
                    dead.append(_dead(stream, fault.event_id, TENANT_MISMATCH, canonical_digest(event)))
    return {
        "effects": effects,
        "dead_letters": dead,
        "drifted": drifted,
        "required_faults": sorted([f.tenant_id, f.event_id, f.kind.value] for f in plan.faults),
    }


def _dead(tenant: str, event_id: str, reason: str, digest: str) -> dict[str, str]:
    return {"tenant_id": tenant, "event_id": event_id, "reason": reason, "payload_digest": digest}


def _case(
    case_id: str,
    oracle_ids: tuple[str, ...],
    plan: FaultPlan,
    *,
    drift: tuple[int, ...] = (),
    negative: bool = False,
) -> ReferenceCase:
    events = _base_events()
    for index, number in enumerate(drift):
        for tenant in TENANTS:
            events[tenant][number - 1] = _drifted(events[tenant][number - 1], _DRIFTS[index % len(_DRIFTS)])
    inputs = {
        "source_events.json": canonical_json_bytes(events),
        "fault_plan.json": canonical_json_bytes({"faults": plan.as_records()}),
        "delivery_contract.json": canonical_json_bytes(
            {
                "source_schema": SOURCE_SCHEMA_V1,
                "target_schema": TARGET_SCHEMA_V1,
                "max_attempts": MAX_ATTEMPTS,
                # A stub timeout stalls longer than this.
                "request_timeout_ms": 1000,
                "idempotency_header": "Idempotency-Key",
                "integration_profile": profile_selection(),
            }
        ),
    }
    return ReferenceCase(
        case_id=case_id,
        oracle_ids=oracle_ids,
        inputs=inputs,
        expected=expected_outcome(events, plan),
        negative=negative,
    )


def load_events(case: ReferenceCase) -> dict[str, list[dict[str, Any]]]:
    return json.loads(case.inputs["source_events.json"])


def load_plan(case: ReferenceCase) -> FaultPlan:
    return FaultPlan.from_records(json.loads(case.inputs["fault_plan.json"])["faults"])


_CORE: Final = ("REF2-O-01", "REF2-O-03", "REF2-O-04", "REF2-O-05")


def build_dataset() -> ReferenceDataset:
    cases = (
        _case("REF2-C-01-clean", _CORE, FaultPlan(())),
        _case(
            "REF2-C-02-duplicate-delivery",
            _CORE,
            FaultPlan(_faults(FaultKind.DUPLICATE_DELIVERY, (2, 6, 9), 2)),
        ),
        _case("REF2-C-03-timeout", _CORE, FaultPlan(_faults(FaultKind.TIMEOUT, (3, 10))), negative=True),
        _case(
            "REF2-C-04-server-error-storm",
            _CORE,
            FaultPlan(
                _faults(FaultKind.SERVER_ERROR_STORM, (4, 5, 6), MAX_ATTEMPTS - 1)
                + _faults(FaultKind.SERVER_ERROR_STORM, (9,), MAX_ATTEMPTS + 6)
            ),
            negative=True,
        ),
        _case(
            "REF2-C-05-unknown-outcome",
            _CORE,
            FaultPlan(_faults(FaultKind.UNKNOWN_OUTCOME, (4, 7, 10))),
            negative=True,
        ),
        _case(
            "REF2-C-06-tenant-crossover",
            _CORE,
            FaultPlan(_faults(FaultKind.TENANT_CROSSOVER, (8,))),
            negative=True,
        ),
        _case(
            "REF2-C-07-schema-drift",
            (*_CORE, "REF2-O-02"),
            FaultPlan(()),
            drift=(2, 5, 7, 11),
            negative=True,
        ),
    )
    return ReferenceDataset(dataset_id=DATASET_ID, version=DATASET_VERSION, cases=cases)

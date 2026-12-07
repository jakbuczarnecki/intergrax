# T-IGX-190-A | FRZ-PRD-08: PIS CREATE provenance inventory (NT-PRD-08-2)

Mandate: governance/mandates/M-002.yaml
Implementer session: local_6d3db48d-bfe6-4d1e-87e9-433b1059ae84
History: preserve

## Scope

NT-PRD-08-2, left open by T-IGX-043-J: "A PIS-only CREATE without provenance fails the provenance inventory."

Delivered: a read-only inventory of `create_work` intents in the SQLite provider invocation store (PIS) that no
governed execution result and no CREATE follow-on record (F02) of the GCA store binds
(legacy CREATE compatibility decision 01, section 2). It writes nothing, adds no persisted schema and admits nothing:
exit 0 means no PIS-only row was found, not that the history is compatible.

Not delivered, runtime CREATE admission at `GovernedProviderInvocationDispatchGate`: history provenance authority
decision 02 (sections 3, 5 and 6) forbids production code for it until a trust anchor independent of the PIS and GCA
files is proven, and decision 03 gates D03-A (anchor backend and trust domain), D03-B (global PIS and dispatch) and
D03-C (continuity protocol) are open. FRZ-PRD-08 stays OPEN.

## Test contract

- `uv run pytest tests/unit/architecture/test_rw_gates_production_only_bypass.py` (NT-PRD-08-2 red before the change)

## Write set

- `scripts/qualification/pis_create_provenance_inventory.py`
- `tests/unit/architecture/test_rw_gates_production_only_bypass.py`
- `governance/tickets/T-IGX-190-A.md`

## Out of scope

Production admission code, any anchor backend or persisted evidence, `intergrax/runtime/events/`, the RW plan
ledger (T-IGX-073-E), FRZ promotion, merge.

## Lifecycle state

quality_gate

## Review

Independent review pending; the reviewer is not an implementer session of this ticket.

Review: PASS @ 6e30b6ac216d94a86e5005cd71120b70ced59f57
Reviewer session: local_3929cdf0-c485-48f5-b120-4db6cd822ddb

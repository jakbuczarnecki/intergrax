# DRAFT — OD-AF-12 RB-2 activation record for the final G2

**DRAFT — no outcome claimed.** Not a decision, not a signature, no activation. The authority fills it; no agent does.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W4-02 and section 1.8a rule 3 (OD-AF-12 is a reserved decision).

| Field | Value |
| --- | --- |
| Record ID | OD-AF-12-RB2-ACTIVATION-`<round>`-`<date>` (open) |
| Stage | ARCH-FREEZE AFS-W4-02 |
| G2 | open (40-hex) |
| Basis (verbatim question and answer) | open |
| Decided at (timestamp) | open |
| IIAC policy version | open (the last activation named `IIAC-2026-11-05.1`) |
| Transcribed by | open |

## Decision

OD-AF-12: RB-2 policy activation at G2 = `<G2>`: open.

## Scope bound

RB-2 policy activation at this G2 only. It ratifies no SHA, covers no R, FCS, M3, ENTRY or closure, accepts no RESIDUAL and claims no PASS.

## Evidence the decision rests on

| Item | Value |
| --- | --- |
| RB-2 round, session manifest | open |
| certifier and activation delegate are different identities (AFS-W4-02) | open |
| KR-08 EXPECTED-RED-UNTIL rows FIXED | open |
| `uv run python -m scripts.governance.verify_iiac_policy_activation --repo . --require-in-force` | open |

## Earlier record

[`OD-AF-12-RB2-ACTIVATION-G8-2026-12-25.md`](../operator_decisions/OD-AF-12-RB2-ACTIVATION-G8-2026-12-25.md) is bound to G2 `4b391807e539938e657ce26c9d7db6d03ec3a296`. It stays in history and is not transferred to another SHA (spec Part III).

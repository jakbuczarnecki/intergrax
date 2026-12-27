# DECISION - OD-AF-93 Operator accepts `host_tenant_refusal.py` as a COMPAT-X heuristic false hit

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-93-COMPAT-X-HOST-TENANT-REFUSAL-FALSE-HIT-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The orchestrator's question in chat, naming the path, and the Operator's answer. |
| **Date** | 2026-12-27T17:32:17Z (extracted by the orchestrator from the session transcript c1bf33ea), after the G2 candidate `c1868129e5` was pushed. |
| **Transcribed by** | goal item AFS-W7-05-P360, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (relayed by the orchestrator, session c1bf33ea; answer at 2026-12-27T17:32:17Z, extracted by the orchestrator from the session transcript c1bf33ea). Publication of this record is not evidence.

## The request

The orchestrator asked, naming the path, whether the Operator regards `intergrax/applications/_shared/host_tenant_refusal.py` as a false hit of the COMPAT-X heuristic. It stated that the hit is triggered only by the word "adapter" in the `ExecutionAdapter` import and the `execution_adapter` parameter, and that the file adds a tenant refusal at run admission and the HTTP 403 mapping, keeps no old API and translates nothing.

## The answer (translated)

"Yes, I do."

## Effect on the fixture

The fix author subsequently changed the COMPAT-X fixture row under `tests/` to cite this decision (commit `4998e71681`). That is a non-documentation change, so G2 is pinned again ([OD-AF-95](./OD-AF-95-G2-PIN-693689f7-2026-12-27.md)).

## Limits

- This one path only.
- Not `document_parser.py`, which stays pending.
- Not a PASS of any row.
- Not a ratification of any SHA.
- Not consent to any CI run.

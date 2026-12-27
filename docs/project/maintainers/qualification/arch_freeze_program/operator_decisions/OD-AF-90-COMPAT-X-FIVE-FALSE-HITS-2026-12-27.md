# DECISION - OD-AF-90 Operator accepts five named files as COMPAT-X heuristic false hits

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-90-COMPAT-X-FIVE-FALSE-HITS-2026-12-27 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The orchestrator's question in chat, listing the five paths by name, and the Operator's answer. |
| **Date** | 2026-12-27T15:36:49Z (extracted by the orchestrator from the session transcript c1bf33ea) |
| **Transcribed by** | goal item AFS-W7-05-P357, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT (relayed by the orchestrator, session c1bf33ea; answer at 2026-12-27T15:36:49Z, extracted by the orchestrator from the session transcript c1bf33ea). Publication of this record is not evidence.

## The request

The orchestrator listed these five paths by name:

- `intergrax/tools/providers/database/handlers.py`
- `intergrax/tools/providers/document/handlers.py`
- `intergrax/tools/providers/graph/handlers.py`
- `intergrax/tools/providers/rag/run_tenant.py`
- `intergrax/tools/providers/records/handlers.py`

It stated that they are ordinary tool handler files in which the fix added a tenant check, recommended treating them as COMPAT-X heuristic false hits, and asked (translated): "Do you accept these five files as false hits of the COMPAT-X heuristic?"

## The answer

"tak" ("yes").

## Limits

- These five paths only.
- Not a PASS for any row.
- The `document_parser.py` COMPAT-X entry stays pending.

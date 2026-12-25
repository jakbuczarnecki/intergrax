# DECISION - OD-AF-65 (AFS-W7-05) G2 delta, commit-gate residue

**Decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67).** The delegate took this decision first, under OD-AF-61.

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-65-G2-DELTA-COMMIT-GATE-RESIDUE-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (held delta `f8085e40f474460bf00fa8cc0357d539f4cecd53..4b391807e539938e657ce26c9d7db6d03ec3a296`) |
| **Basis** | OD-AF-61 (delegation of decisions). Precedent of the same kind: OD-AF-54. |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P207 recorder, on the instruction of the delegate. |

## Status

RATIFIED: decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67) ([record](./OD-AF-67-OPERATOR-RATIFICATION-2026-12-25.md)). The delegate took this decision first, under OD-AF-61, on 2026-12-25. The Operator accepted it again, together with OD-AF-68, on 2026-12-25 (OD-AF-69) ([record](./OD-AF-69-OPERATOR-ACCEPTANCE-OD-AF-65-68-2026-12-25.md)). Publication of this record is not evidence.

## Finding

In the held delta the G2 pin delegate found 11 held paths whose remaining difference repairs no named finding. They were touched only by the FRZ-DEBT-03 F2 removal of `search_hit` (`088c969ddf`) and by its withdrawal under OD-AF-62 (`52e9ce5ed3`). What remains is lint and format residue that the commit gate (ruff check and format on whole staged files) produced: import order, type spelling, unused imports, one unused `as e`, with layout changes of the formatter. No behaviour change.

## Option taken

1. The 11 paths of the appendix are accepted as part of the delta of the new G2, attributed to FRZ-DEBT-03 F2 as commit-gate residue. They are not reverted.
2. Extra hunks of `86fa92ccf7` inside paths that are otherwise mapped are accepted as part of the same delta, stated as hunks that repair no named finding:
   - `intergrax/integrations/providers/search_provider/bing/__init__.py`: the lazy export `BingSearchProvider` returns the imported `_BingSearchProvider` instead of an undefined name (behaviour fix), with the `noqa` comments removed;
   - `intergrax/integrations/providers/search_provider/google_cse/__init__.py`: the same correction for `GoogleCSESearchProvider` and `_GoogleCSESearchProvider`;
   - `intergrax/integrations/registry/contract_spec.py`: the dead import of `IntegrationContractFactory` (shadowed by the alias assignment) is dropped, with its `noqa` comment.

## Reason

- Restoring the old bytes would move the candidate, need a new full CI run and be refused by the same commit gate.
- The hunks of point 2 are covered by the green `ci full @ 4b391807e539938e657ce26c9d7db6d03ec3a296` (workflow_dispatch run 51765087959), as the pin delegate's note reports it.

## Evidence

- The pin delegate's note `NOTE_S5.md`, `mapping_s5.txt` and `unmapped_s5.txt` (`.tmp/proof/final-pkg2/g2-pin/`, not committed).
- Recorder's read of `git diff f8085e40f4 4b391807e5` on four of the 11 paths, which agrees with the residue claim: `intergrax/integrations/_shared/p8/clients.py`, `intergrax/integrations/providers/search_provider/google_cse/web_client.py`, `intergrax/integrations/providers/search_provider/reddit/web_client.py`, `intergrax/websearch/schemas/web_document.py`. The other seven were not read by the recorder. This is not an audit.

## Scope

Exactly this list at exactly this delta. It ratifies no SHA, no PASS and no pin, waives no check, and widens no allowlist.

## Limits

- No technical criterion, required check, prepush, review, publication, guard or branch protection is bypassed or weakened.
- A security defect or a required test is never downgraded for speed.
- No PASS is stated before its positive run.
- The auditor's verdicts are not overridden.
- A merge that the merge guard reserves to the Operator's own action stays with the guard.

## Delegate's note (not part of the decision)

This record does not change the delivery specification. Its section 1.8a rule 3 still reads "Silence, or a general order to work autonomously, is not a ratification" and still lists the reserved decisions as not delegated.

## Appendix: accepted paths (11)

```text
intergrax/integrations/_shared/p7/factories.py
intergrax/integrations/_shared/p8/clients.py
intergrax/integrations/_shared/rest_search.py
intergrax/integrations/providers/search_provider/bing/web_client.py
intergrax/integrations/providers/search_provider/google_cse/web_client.py
intergrax/integrations/providers/search_provider/google_places/opens.py
intergrax/integrations/providers/search_provider/google_places/web_client.py
intergrax/integrations/providers/search_provider/reddit/opens.py
intergrax/integrations/providers/search_provider/reddit/web_client.py
intergrax/websearch/providers/base.py
intergrax/websearch/schemas/web_document.py
```

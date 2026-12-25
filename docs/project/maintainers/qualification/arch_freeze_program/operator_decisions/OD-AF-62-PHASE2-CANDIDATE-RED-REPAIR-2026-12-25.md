# DECISION - OD-AF-62 (AFS-W7-05) repair of the phase 2 candidate reds

**Decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67).** The delegate took this decision first, under OD-AF-61.

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-62-PHASE2-CANDIDATE-RED-REPAIR-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (phase 2 candidate reds; package head `4b391807e539938e657ce26c9d7db6d03ec3a296`) |
| **Basis** | OD-AF-61 (delegation of decisions). |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P205 recorder, on the instruction of the delegate. |

## Status

RATIFIED: decided by the delegate, ratified by the Operator on 2026-12-25 (OD-AF-67) ([record](./OD-AF-67-OPERATOR-RATIFICATION-2026-12-25.md)). The delegate took this decision first, under OD-AF-61, on 2026-12-25. Publication of this record is not evidence.

## Option taken

- (a) No lint exemption and no change of the exemption test.
- (b) The removals of `intergrax/websearch/schemas/search_hit.py`, `intergrax/runtime/nexus/responses/response_schema.py` and `PRIOR_AGENT_OUTPUTS_KEY` are withdrawn (restored in `52e9ce5ed38fd40415aabd8b69a1ab91a845a71c`).
- (c) The EE final revalidation pin is moved to `52e9ce5ed38fd40415aabd8b69a1ab91a845a71c` by the precedent of `e1d9dc0318`.

## Reason

- (b): removing those surfaces changed a path-listed or source-frozen file.
- (c): the pinned bytes of two execution core files cannot pass the commit gate again.

## Limits

- No technical criterion, required check, prepush, review, publication, guard or branch protection is bypassed or weakened.
- A security defect or a required test is never downgraded for speed.
- No PASS is stated before its positive run.
- The auditor's verdicts are not overridden.
- A merge that the merge guard reserves to the Operator's own action stays with the guard.
- The drift review of (c) is implementer-authored, not an independent audit.
- The full CI run at the head is the confirmation of (c): no PASS is claimed before that run is green.

## Delegate's note (not part of the decision)

This record does not change the delivery specification. Its section 1.8a rule 3 still reads "Silence, or a general order to work autonomously, is not a ratification" and still lists the reserved decisions as not delegated.

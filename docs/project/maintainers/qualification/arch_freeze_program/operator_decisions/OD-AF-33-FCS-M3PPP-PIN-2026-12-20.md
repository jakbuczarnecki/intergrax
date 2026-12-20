# DECISION - OD-AF-33 (W7-05) FCS'''' and M3''' pin at the merge commit of #2225

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-33-FCS-M3PPP-PIN-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (return to W6/W7 under I-2 per OD-AF-28, after the qualification fixes of #2224 / OD-AF-32) |
| **Basis** | Coordinator proposal "FCS'''' = M3''' = d1eafca38cee1970eb2b2a8baf70649822a3a73d". Operator ratification is pending. Authority: Operator. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

PENDING OPERATOR RATIFICATION (ratified by the Operator merging the pull request).

## Decision

**FCS'''' = M3''' = `d1eafca38cee1970eb2b2a8baf70649822a3a73d`**, the merge commit of pull request #2225 (a governance merge-policy change) on development, the current development head. Specification I-2 forbids gate changes after M3, so the pin must include #2225.

- G2''''' = `29b8ab4e326909d290aba898dd3ff098047680ef` (OD-AF-32, #2224) is an ancestor of it.
- Prior candidate `00c9801fa953e20f73e41749af03080425d95cc6` (merge of #2224, OD-AF-32) passed full CI run 50594621968 and the FREEZE run 50594687842; it is superseded by d1eafca3 because of the #2225 gate change.
- This supersedes FCS''' = M3'' = `6059d63488b0feb773a036c3c32e3c69a90781ec` (OD-AF-31).

## Evidence at the FCS'''' SHA

All runs below are PENDING (cited by run id only; no result is claimed):

- Push runs: Regression gate 50595474459, held-path-freeze 50595474446, arch-freeze-manifest-drift 50595474448, boundary-gates 50595474471, enterprise-debt-register 50595474488.
- Regression gate full workflow_dispatch run 50596157767.
- ENT-AUDIT FREEZE certifying run 50596160114.
- AUD-08 repeat: still to be dispatched.

## Not decided here

ENTRY, CLOSED, any PASS claim, any qualification status, and the disposition of the known-red items.

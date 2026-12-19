# DECISION - OD-AF-31 (W7-05) FCS''' and M3'' pin at the merge commit of #2222

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-31-FCS-M3PP-PIN-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (return to W6/W7 under I-2 per OD-AF-28, after the fix-pack #2219 and the baseline re-pins of #2222) |
| **Basis** | Operator chat reply on 2026-12-19, verbatim (Polish): "Ratyfikuję OD-AF-31". It answers the coordinator's proposal "FCS''' = M3'' = 6059d63488b0feb773a036c3c32e3c69a90781ec". Authority: Operator. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator ratified, 2026-12-19).

## Decision

**FCS''' = M3'' = `6059d63488b0feb773a036c3c32e3c69a90781ec`**, the merge commit of pull request #2222 on development.

- G2'''' = `65347cf4264a10e001be6404d5bc083506d6df2b` (OD-AF-30) is an ancestor of it, and no held path has changed since G2'''' (B5: the held paths at FCS equal G2).
- This supersedes M3' `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (per OD-AF-28: return to W6/W7 under I-2, new pin M3'') and FCS `65f08e048a41fc78ae0e9bc3f969b2e45c50318d` / FCS''.

## Checkpoint 1.8 at FCS''' SHA

Checkpoint 1.8 at `6059d63488b0feb773a036c3c32e3c69a90781ec`, as for the FCS precedent in [`../AFS_W4_04_FCS_RECORD.md`](../AFS_W4_04_FCS_RECORD.md): Regression gate push run 50516111420, governance-fast success, artifact `governance-fast-6059d63488b0feb773a036c3c32e3c69a90781ec-50516111420-1`.

Further evidence at the same SHA:

- Regression gate workflow_dispatch profile=full run 50516143277: success (16/16 jobs).
- Push runs, all success: held-path-freeze 50516111376, arch-freeze-manifest-drift 50516111332, boundary-gates 50516111430, enterprise-debt-register 50516111351.

## Not decided here

ENTRY, CLOSED, any FRZ PASS and any qualification status. The M3'' evidence reruns (FREEZE, AUD-08, Operator-mode evidence, W7-07 P3a/P3b, q29 baseline) follow; the FREEZE_CERTIFICATION_SHA, TEST_EXECUTION_SHA and IMPLEMENTATION_SHA ladder rows stay at M3' until they are done.

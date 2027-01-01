# DECISION - OD-AF-119 (AFS-W8) bundle mode, session independence and declared residuals at M3 af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-119-W8-02-BUNDLE-INDEPENDENCE-AND-RESIDUALS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after [OD-AF-118](OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) |
| **Basis** | Three points bound to M3, put to the Operator by the orchestrator in chat with options and a recommendation, one question, and the Operator's reply. |
| **Date** | 2026-12-31 (time of day not recorded) |
| **Transcribed by** | goal item AFS-W8-02-P467, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The orchestrator asked, in substance:

> Do you accept 1A, 2A and all residuals of point 3?

The Operator was also told that the certifying wave passed 11/11 with a finding-free candidate.

## Answer

The Operator replied, in Polish, in substance "I accept all".

Limit of the reading: it is that short answer to that question. The reply named neither the points nor the SHA.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only, as shown:

1. **Bundle mode: option A.** The closed FULL-mode evidence bundle of the one certifying wave at M3 (91/91; manifest SHA-256 `f66a8dc6aa625285b6117b23122c021b2bd9deedaa7fa724274309fc87a4d7ec`), together with the passed FREEZE stage of the same wave (91/91, no findings, no evidence manifest), is accepted as meeting the "FREEZE evidence bundle" wording of AFS-W8-02. No further run follows. The specification wording is met by this decision, not literally; the specification text is unchanged.
   - Option B, not chosen: a separate FREEZE run with a manifest, about 35 or more minutes of tests, needing new consent.
2. **Independence: option A.** Separate AI sessions are accepted as independent auditor and certifier for this ENT-AUDIT-X post-freeze baseline cycle. This extends [OD-AF-118](OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31.md) point 6, which covered AFS-W8-03 only. It is not the OD-ENT-01 delegation signature.
3. **Declared residuals.** The following are accepted as declared residuals, exactly as shown. They complement OD-AF-118 point 5, whose recorder listed limits as not shown.

| Row | Residual as shown |
| --- | --- |
| M10.5, M10.6 | Inputs differ from the source verdicts (84 non-documentation files). |
| M10.5, M10.1 | The dependency comparison is narrow (imports, two call names, four keyword names). M10.1 rests on equivalence, not a full audit. |
| M10.2, M10.7, M11 | PASS does not show the absence of unregistered silent fallbacks. |
| M13 | A manifest wording change without a version bump was not checked for digest effect. |
| M14 | Coverage is shown by marker selection, not per node. |
| M16 | The shard results of one CI run were not opened; reviewer independence for row 4 is not covered by the earlier decision. |
| M18 | One run of one profile; the earlier full CI stays red (DF-253). |
| M19 | The closure preflight script delta was not reviewed. |
| M23 | One test file without the `gate` marker was not run. |
| M25a-f | The gate ran with an empty classification register; it does not read the debt register; six checks assert family attribution only; 91 checks map to 66 entrypoints; no command is recorded per check; DF-275 is open. |
| Harness G | The direct ACP path gets a default sandbox manager whatever the posture. |

## Limits

- Covers these three points at M3 only.
- Not the OD-ENT-01 delegation signature, not OD-AF-16b, not admission (OD-ARCH-FREEZE-01), not OD-AF-15, not CLOSED.
- No PASS is claimed for anything unrun.
- No CI consent.
- No other red is tolerated.

## Recorder's notes (not part of the decision)

The recorder compared the wording above with the limit texts of the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md) rows M10.1 to M25f and with the open points of OD-AF-118, at `b54522df57`. The recorder rules on nothing and stretches no consent.

The wave figures, the manifest SHA-256 and the FREEZE stage result are the orchestrator's account. No committed file at `b54522df57` names that manifest SHA-256; the recorder did not verify the bundle digests.

Open points: **not shown, not covered** by this decision.

| Row or point | Not shown, not covered | Record |
| --- | --- | --- |
| M10.2, M10.3, M10.7 | That these rows rest on equivalence, not a full audit, is not in this wording. | map rows; [AFS-W7-04 record](../w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md):10 |
| M18 | The G2 pin and FCS declaration were not re-audited. | map row M18 |
| M25e | That the debt register itself was not audited (only that the gate does not read it was shown). | [AFS-W7-03 record](../w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md):80 |
| M25a, M25f (L1) | The list of 60 FRZ criteria ids that the six attribution-only checks do not exercise. | [9d91c812 record](../w7_records/AFS_W7_03_ECAP_2C_VERDICT_RECORD_9D91C812.md):90 |
| Spec, AFS-W8-02 | The preparation-draft reading that promotion needs a FREEZE bootstrap candidate was not put as such; point 1 speaks of the bundle wording only. | [W8 preparation draft](../continuation/w8/W8_POST_BASELINE_PREP.md) |
| N2, stage W8 | The specification text on an empty `executable_identity_violations(M3, HEAD)` is unchanged; this decision does not touch it. | OD-AF-118 open point 3 |
| Counters | The `--expect closed` violations other than `FRZ-DEBT-02` and `FRZ-DOC-06` are for W8 to resolve. | OD-AF-118 open point 4 |
| OD-AF-16b | Stays `OPEN`: no delegation signature. | OD-AF-118 open point 7 |
| AFS-W8-07 | Whether the handoff record meets "each receiving programme references the frozen contracts". | OD-AF-118 open point 8 |

Not repeated in this wording, but already shown and accepted under OD-AF-118 point 5: the multi-process SQLite and L3-R8 clauses of line 54 of the AFS-W7-04 record, and harness row W (classification).

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) and a dated note of the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md). No status, count or checklist cell changes.

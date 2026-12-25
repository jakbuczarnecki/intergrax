# DECISION - OD-AF-73 (AFS-W7-05) manifest drift is judged at the head of the pin change

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-73-MANIFEST-DRIFT-JUDGED-AT-PIN-HEAD-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (evidence of a G2 pin before final qualification) |
| **Basis** | The Operator's instruction recorded in OD-AF-70 that pins during implementation rest on light checks, and the mechanical impossibility described under **Defect**. |
| **Date** | 2026-12-25 |
| **Transcribed by** | AFS-W7-05-P232 implementer, on the orchestrator's instruction. No new words of the Operator are recorded here; the correction is the orchestrator's reading of OD-AF-70. |

## Status

PROPOSED. The Operator's own merge of the pull request that adds this record is the ratification. Until then nothing in this record or in the specification change it accompanies takes effect. Publication of this record is not evidence.

## Defect

Item (a) of the paragraph "Pin evidence before final qualification (OD-AF-70)" in section 1.8 of the delivery specification allows only `held-path-freeze` to be red at the candidate head. It cannot be met when a held change alters manifest content:

- `scripts/maintenance/check_arch_freeze_manifest_drift.py check` requires the `provenance.baseline_commit` of each final manifest to equal the G2 of the SHA ladder, and requires each manifest's content to equal a regeneration from the HEAD tree;
- the generator writes as `baseline_commit` the commit it is run at;
- so `arch-freeze-manifest-drift` stays red at such a candidate until the pin change regenerates the manifests and moves the ladder.

Observed on pull request 2330 at candidate `9cea482a70cbfb635ae981963568d78084e6aee0`: the failed checks are `held-path-freeze` and `arch-freeze-manifest-drift`.

## Proposed by this pull request

- In item (a), the checks expected red at the candidate are exactly `held-path-freeze` and, only when the held change alters manifest content, `arch-freeze-manifest-drift`. The pin record records the latter red with its cause.
- Manifest drift is judged under item (b), at the head of the pin change, where the held-path check and the manifest drift check must both exit 0.

## Not decided

It ratifies no SHA, pin, verdict, PASS, RESIDUAL, ENTRY or CLOSED. No other check may be red at the candidate, no test is waived, and the deferred AFS-G2-01 conditions stay exactly the two of OD-AF-70. It changes no other criterion, no N1-N13 condition, no decision reserved by section 1.8a rule 3 and no guard or script.

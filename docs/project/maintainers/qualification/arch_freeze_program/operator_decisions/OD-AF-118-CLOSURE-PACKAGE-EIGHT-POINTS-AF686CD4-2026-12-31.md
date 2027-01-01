# DECISION - OD-AF-118 (AFS-W8) eight-point closure package at M3 af686cd4

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-118-CLOSURE-PACKAGE-EIGHT-POINTS-AF686CD4-2026-12-31 |
| **Stage** | ARCH-FREEZE stage W8 (admission and closure), after ENTRY ([OD-AF-117](OD-AF-117-ENTRY-AT-M3-AF686CD4-2026-12-31.md)) |
| **Basis** | An eight-point package bound to M3, shown to the Operator in chat with the consequence of refusal for each point and the recommendation "yes to all eight", one question, and the Operator's reply. |
| **Date** | 2026-12-31 (time of day not recorded) |
| **Transcribed by** | goal item AFS-W8-P464, on the orchestrator's instruction. |

## Status

DECIDED BY THE OPERATOR IN CHAT. The chat transcript is not in git; this record is a transcription of the orchestrator's account. Publication of this record is not evidence.

Bound to M3 = `af686cd497310f2133eae49caac86428a2a77546`.

## Question

The Operator was shown the eight points (under "Decided", as presented, in the orchestrator's account) and asked:

> Do you confirm points 1-8 for M3 af686cd497310f2133eae49caac86428a2a77546?

## Answer

The Operator replied "Potwierdzam 1-8" (Polish for "I confirm 1-8").

Limit of the reading: the reply named the points and not the SHA; the question did.

## Decided

For `af686cd497310f2133eae49caac86428a2a77546` only, as the package was shown:

1. **AFS-W8-01 run.** Consent to the specification command `run_enterprise_audit --mode CHANGED-SINCE --since-sha af686cd497310f2133eae49caac86428a2a77546`: 31 checks run locally one after another, 28 of them pytest invocations. Stated to be not CI.
2. **One local certifying run** for the post-freeze baseline (AFS-W8-02; `scripts/enterprise_audit/run_qual_wave.py --profile certifying`, precedent [AFS-W5-11](../AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md)). The Operator was told that an earlier local FREEZE attempt did not finish within an hour (DF-275) and that if the run cannot finish locally the matter returns to them. CI is not consented.
3. **Seven documentation paths.** The paths accepted by [OD-AF-113](OD-AF-113-ENTRY-CONDITIONS-FOUR-POINTS-AF686CD4-2026-12-31.md) point 1 at ENTRY are accepted also through closure publication and CLOSED (N2, AFS-W8-01). They are the only accepted result of the identity check M3..HEAD.
4. **Counters.** `arch_freeze_counters --expect closed` may exit 1 on exactly `FRZ-DEBT-02` and `FRZ-DOC-06`, which stay `OPEN` as X-1 exclusions. This satisfies N4 and AFS-W8-06.
5. **Declared residuals.** The recorded limits of entry map rows M10.5, M10.6, M13, M14, M19, M23 and M25a-d, the limit at line 54 of the [AFS-W7-04 record](../w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md), and harness rows G (sandbox limit) and W (classification) are accepted as declared residuals. The Operator was shown them in summary:
   - vendor selection and alternative backend judged by equivalence, not by a full audit; the semantic wrapper matrix not run; the cause of the cross-process L3-R8 error not established; multi-process SQLite outside the claim;
   - SKILL-X: the older delta not re-read; the handoff operation store in memory by default;
   - TOOL-LIFE-X: Docker PostgreSQL L3 not run; a tenant violation inside the retry loop reaches the generic handler;
   - EVOL-X: the product-wide delta not reviewed; the IIAC audit not repeated;
   - MCP-SERVER-X: no executed node for the changed line;
   - enterprise audit at M3: 189 opt-in skips and no section 14 report;
   - harness rows G and W.
6. **AI auditor independence, AFS-W8-03.** An AI auditor session that did not produce the audited records and took no part in AFS-W4-01, AFS-W7-03 or AFS-W7-04 is recognised as independent for all of AFS-W8-03, including the twelve ECAP section 15 items. **New acceptance.**
7. **Baseline route.** OD-AF-16b option: the post-freeze baseline is promoted at M3 by a delegated OD-ENT-01 signature, only if the certifying run passes with no finding. This is the choice of route. The delegation signature itself, which needs the SHA-256 of the record, is **not** given.
8. **Handoff references.** The references required by AFS-W8-07 for the three receiving programmes (SFX, SEF-X, SCENARIO-READINESS-X) are recorded in the handoff record under `docs/project/maintainers/qualification/`, without editing the files of those programmes.

## Limits

- Covers these eight points at M3 only.
- Not admission (OD-ARCH-FREEZE-01), not OD-AF-15, not the delegation signature of point 7, not CLOSED.
- No PASS is claimed for anything unrun.
- No other red is tolerated.
- No CI consent.

## Recorder's notes (not part of the decision)

The recorder opened the cited records at `e4dfffd6d0`. Where a point says more than the records support, or a record holds a limit the summary did not show, it is noted here; the recorder rules on nothing and stretches no consent.

Checked and consistent:

- Point 1: the selection was planned, without running any check (`plan_changed_since_selection` over the committed manifest, HEAD `e4dfffd6d0`): 31 checks, 18 pytest node ids, 10 pytest files, 3 Python scripts; no escalation to FULL. The count holds for that HEAD only; a later head is not determined.
- Point 2: DF-275 records a local FREEZE run that did not finish within 3600 s; the AFS-W5-11 record names the certifying command.
- Point 3: `git diff --name-only af686cd4 e4dfffd6d0`, excluding `docs/project/maintainers/qualification/`, returns exactly the seven paths of OD-AF-113.

Limits of the point 5 rows that the summary did **not** show the Operator. These are open points and are **not covered** by point 5:

| Row | Recorded limit not shown | Record |
| --- | --- | --- |
| M10.5, M10.6 | The inputs are not identical to those of the source verdicts (84 non-documentation files differ). | [AFS-W7-04 record](../w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md):10-14 |
| M10.5 | The dependency comparison covers imports, two call names and four keyword names only. | same record :57 |
| Line 54 (M10.2, M10.7, M11) | The hardcoding PASS covers the register and its rulings, not the absence of unregistered silent fallbacks (OD-AF-26 R3 covers the `LLMProfile.lab()` fallback only). Point 5 names line 54, but the summary shows only its SQLite and L3-R8 clauses. | same record :54 |
| M13 | A manifest wording change without a version bump was not checked for digest effect. | [AFS-W6-13](../w6_audits/AFS_W6_13_PREDECESSOR_CLOSURE_TABLE.md), row 1 SKILL-X |
| M14 | G5 and the production-entry file are shown by marker selection and a shard with no skip, not by a per-node report. | same table, row 2 TOOL-LIFE-X |
| M19 | The closure publication preflight script delta was not reviewed. | same table, row 7 EVOL-X |
| M23 | `test_mcp_server_engine.py` has no `gate` marker and was not run. | same table, row 9 MCP-SERVER-X |
| M25a-d | The gate ran with an empty classification register because the report has no finding. | [AFS-W7-03 record](../w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md):76 |
| M25a-d | Limitations L1, L3, L4 and L5 of the earlier record hold (among them: some checks assert family attribution only). | same record :81 |
| M25a-d | DF-275 is open. Point 2 told the Operator of the unfinished local run, but point 5 did not present it as a limit of these rows. | same record :83 |
| Harness G | Only the label "sandbox limit" was shown. The auditor reading that the direct ACP session path gets a default `SandboxSessionManager` whatever the posture (static reading, confirmed by reading, severity Low) is not shown to be inside that label. | [harness final records](../w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md):489, :499 |

Other open points:

| Point | Open point |
| --- | --- |
| 2 | The specification (AFS-W8-02) asks for a FREEZE evidence bundle and a post-freeze baseline. The [W8 preparation draft](../continuation/w8/W8_POST_BASELINE_PREP.md) reads promotion as needing a FREEZE bootstrap candidate and a closed evidence bundle. Whether the one certifying run consented here produces them is not established by any record. The consent is for one run. |
| 3 | N2 and the stage W8 closure evidence say `executable_identity_violations(M3, HEAD)` is empty. The decision accepts the seven paths instead; the specification text is unchanged. |
| 4 | At `e4dfffd6d0` the `--expect closed` run exits 1 with seven violations: the two named rows and `FRZ-FRZ-01`, `-02`, `-09`, `-10`, `-13` (W8 rows). Point 4 covers the two only; the other five must be resolved by W8. |
| 5 | Limits declared with "no Operator decision cited" on map rows M10.1, M16, M18, M25e, M25f and the wider limit on M11 are not named by point 5 (M11 only through line 54, see above). |
| 7 | The register row OD-AF-16b also names the section 16 handoff and stays `OPEN`: no signature and no certifying run exist. |
| 8 | AFS-W8-07 acceptance reads "each receiving programme references the frozen contracts". The decision places the references in the handoff record; whether an independent check reads that as met is not established. |

## Application

Applied by the same change in a row of the [decision register](../../ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) and a dated note of the [entry condition map](../w7_records/AFS_W7_22_RM499_ENTRY_MAP_M3.md). No status, count or checklist cell changes.

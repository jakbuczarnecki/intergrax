# Operator rulings 2026-12-24 - AFS-W7-05 residual qualifications

| Field | Value |
|---|---|
| Item | AFS-W7-05-P83 (EDER readiness, phase 2b) |
| Acceptance basis | OD-AF-56, an item-specific Operator statement: [`OD-AF-56-EDER-RESIDUALS-AND-DF-040-2026-12-24.md`](../arch_freeze_program/operator_decisions/OD-AF-56-EDER-RESIDUALS-AND-DF-040-2026-12-24.md) (Operator chat 2026-12-24T14:05:48.663Z) |
| Effect | The acceptance is the Operator's item-specific statement quoted in OD-AF-56. This record entered `development` with PR 2311 as merge commit `712be459b636e6835265dfb7fbcab2c24b24e34b`, published by the merge guard under guard class elevated with an independent review record, not by the Operator's own merge. The earlier wording of this line ("take effect only on the Operator's merge of the pull request that adds this record") was wrong and is corrected by AFS-W7-05-P85 |

The eight items are accepted as residuals. They are **not repaired** and they **stay open after ARCH-FREEZE**, each with
its own closure and reopen conditions. An exception is not a closure and not a PASS; the independent receipts with
verdict FAIL for the seven register rows stand unchanged.

## Qualification (five parts)

Format: `OPERATOR_DELEGATED_RULINGS_2026-12-18_W2_03_FINAL.md` line 24.

Common to all items:

- (2) Severity and ARCH-FREEZE impact are unchanged (values in the table).
- (4) Review trigger: the closure task records the closing evidence or an ACCEPTED-RESIDUAL backed by a residual
  qualification record; the item is reopened if that evidence is absent at the freeze lock (AFS-W7-01).
- (5) The item's own closure and reopen conditions stay in force; the exception is not a closure.

Part (3), closure task: the task carried by the nearest already accepted row of the same owner and the same kind of gap;
where no such row exists, AFS-W7-17.

| Item | (1) Residual risk | (2) Severity / ARCH-FREEZE impact | (3) Closure task | Basis of (3) |
|---|---|---|---|---|
| EDER-D-0257 | PDC workstreams D1-D8 were not each independently accepted (receipt: seven PARTIAL, D5 FAIL), so cross-domain certification rests on a partial basis. | INFO / NONE | AFS-W7-17 | No accepted PDC-X row carries the same kind of gap (EDER-F-0007, -0008 and -0215 concern other gaps). |
| EDER-D-0405 | QUAL-X-P5 has no independent audit record and no Operator exception accepting the AUD-QUALX replay in its place. | LOW / NONE | AFS-W7-17 | The nearest accepted QUAL-X row of the same kind (EDER-D-0755) carries no closure task. |
| EDER-D-0456 | The TRACE-X P3 roadmap row and RM:337 still read OPEN RESIDUAL, READY FOR AUDIT although ECS-S4-02 records ACCEPTED, so readers may take the item as unaudited. | LOW / CONDITIONS | AFS-W7-11 | EDER-F-0199 (same lineage TRACE-X roadmap rows left READY FOR AUDIT). |
| EDER-D-0458 | The TRACE-X P4 roadmap row and RM:337 still read OPEN RESIDUAL, READY FOR AUDIT although ECS-S4-02 records PASS_SCOPED (Redis variants unverified). | LOW / CONDITIONS | AFS-W7-11 | EDER-F-0199 (same lineage TRACE-X roadmap rows left READY FOR AUDIT). |
| EDER-D-0524 | The HARNESS-W7 record reads READY FOR AUDIT while the roadmap reads CLOSED and the DP-09 audit is missing (AFS-W7-05-P38 later gave REJECT for HARNESS-W7). | LOW / NONE | AFS-W7-05 | EDER-F-0074 (W7/W8 records READY FOR AUDIT against a CLOSED roadmap). |
| EDER-D-0528 | The HARNESS-W8 record reads READY FOR AUDIT while the roadmap reads CLOSED and the DP-09 audit is missing (AFS-W7-05-P38 later gave NOT DETERMINABLE for HARNESS-W8). | LOW / NONE | AFS-W7-05 | EDER-F-0074 (W7/W8 records READY FOR AUDIT against a CLOSED roadmap). |
| EDER-D-0532 | The SCHED-01 record reads READY FOR AUDIT while RM:398 and the plan read CLOSED. | LOW / NONE | AFS-W7-04 | EDER-D-0246 (SCHED-01 record still READY FOR AUDIT). |
| DF-040 (deferred finding) | The red-first baseline of the Campaign B tracked negatives NT-01..16 is not evidenced (`baseline_red` empty in 18 of 18 rows; of two sampled rows one confirmed red-first, one green when it landed; 16 not verified). | MEDIUM / link unchanged (AFS-W6-02 condition 4; blocks a full Campaign B PASS) | AFS-W7-17 | A deferred finding; no accepted register row of the same owner and kind is identified. |

For DF-040 the review trigger is: per-row red-first evidence for NT-01..16, or an explicit Operator ruling that the
registry rows are guard tests; re-read at the freeze lock (AFS-W7-01). No Campaign B PASS is claimed.

Final-application bucket record of the seven register rows (added by AFS-W7-05-P85): `docs/project/maintainers/qualification/arch_freeze_program/eder_triage/w2_03_final/B7_OD_AF_56.jsonl`.

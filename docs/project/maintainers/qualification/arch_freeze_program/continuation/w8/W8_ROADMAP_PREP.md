# W8-06 closure publication

**DRAFT — no outcome claimed.** Refreshed and prepared before the final pin; claims no outcome. SHAs, run ids, verdicts and decisions are open. Nothing here is an Operator decision or signature.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-06 (N1; hard dependencies W8-05 and W7-22). Replaces the earlier MEP node checklist (pin `d043a21c6`), which remains in git history.

## Closure text draft (not for the roadmap before admission; wording is decided under OD-AF-15)

```text
[DRAFT, not published] Platform architecture freeze: state <open>.
M3 = <SHA>. G2 = <SHA>. FCS = <SHA>. FORMAL_CLOSURE_PUBLICATION_SHA = <SHA>.
Frozen scope: the 225 FRZ rows in 26 families, with the exclusions X-1 to X-6 of the delivery specification.
Rows that stay OPEN after closure: the X-1 rows (live-scoped). N/A with evidence: <list>.
Accepted residuals and limitations (OD-AF-85): FRZ-DOC-01 (point 3, DF-240); FRZ-PLG-08 UPGRADE part (point 4, DF-241);
FRZ-HRN-08 EX-L-10 only (point 7); strict-posture sandbox fallback, a recorded limitation (point 8, DF-249).
Also accepted (OD-AF-85): one known red of class OUT, repair after CLOSED (point 2, DF-242); the three SEC-05 replays
(point 5, DF-247); the OD-AF-79 class OUT nodes are outside FRZ-REG-05 (point 6).
Decisions: OD-ARCH-FREEZE-01 <id>, OD-AF-15 <id>, OD-AF-16b <id>.
Not claimed: scenario readiness (post-freeze gate SCENARIO-READINESS-X).
```

The OD-AF-85 residuals carry to `<M3>` only where the ruled evidence is unchanged (see [`AFS_W7_05_OD_AF_85_ROW_APPLICATION.md`](../../w7_records/AFS_W7_05_OD_AF_85_ROW_APPLICATION.md)). The list is from OD-AF-85 only; residuals of other records (for example OD-AF-82 points 3 and 4) are to be re-read and added before publication. The `<id>` cells for the three admission decisions stay empty until they are made.

## Publication set

| Item | Value |
| --- | --- |
| closure commit (docs only; identity violations against M3 empty) | open |
| node ledger | open |
| ladder row FORMAL_CLOSURE_PUBLICATION | open (self-referencing SHA recorded by a follow-up docs commit; method not determined) |
| roadmap state | open; not changed before W8-05 |
| `uv run python -m scripts.governance.arch_freeze_ladder_check --head <SHA> --require <N1 rows>` | open |
| `uv run python -m scripts.governance.verify_arch_freeze_plan_traceability` | open |

# SFX capability inventory re-pin record (SFS-W0-02)

Evidence note for review. It is not a PASS, a certification or a gate opening. The current pin is r3; the r2 record below is kept as history.

## Re-pin r3, 2027-01-01

- `FREEZE_CERTIFICATION_SHA` = `af686cd497310f2133eae49caac86428a2a77546`, the LOCKED row of [`ARCH_FREEZE_SHA_LADDER.md`](../ARCH_FREEZE_SHA_LADDER.md), equal to `FCS` and `M3`. The ladder rows say "pinned by the delegate, not ratified by the Operator". The Operator's later answer upholding CLOSED is bound to this M3 ([OD-AF-124](../arch_freeze_program/operator_decisions/OD-AF-124-TWO-RESIDUALS-AND-CLOSED-UPHELD-AF686CD4-2027-01-01.md)). The Operator confirmed revision 3 on 2027-01-01 ([OD-SFX-29](operator_decisions/OD-SFX-29.md)).
- Previous base: `ef79ae447d20f71099aea0a045c25c93f777cbe8` (r2).

**Method.** All 110 `code_path` citations and 57 other file citations of the 37 rows were resolved by script at the pin. The files cited by the rows were compared between both bases: 3 of 97 changed. Those three were read, and so were the changed files of the tool and queue packages the affected rows name. A row whose cited files did not change keeps the classification verified in r2. The `owner` column was not compared with a separate ownership register (the same limit as in r2).

```text
base_sha=af686cd497310f2133eae49caac86428a2a77546
inventory_version=sfx-capability-inventory.v1+r3
rows=37 unique_ids=37
code_path citations=110 other path citations=57
unresolved=0
schema_errors=0
cited_certification_shas=19 not_ancestor=0
```

| Row | What changed since r2 | Class before / after | Effect on tasks |
|---|---|---|---|
| CAP-03 | `ToolRegistry` moved from line 28 to 30; the tool invoker now refuses a run of a tenant other than the one its wiring is bound to | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-06: none, stricter tenant isolation |
| CAP-33 | The Celery queue serves status, result and cancel by id only for tasks listed in the tenant's index | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-04: none, the row does not rest on the Celery queue |
| CAP-37 | The cited record `OD-SFX-14.md` gained its options table; scanner code and release workflow unchanged | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-05: none |

The other 34 rows cite no changed file. No classification changed, so no task gains or loses a reuse basis.

**Limits.** No test was run for this note. No row has a replay at the pin verified here, and no class was upgraded.

# Record of r2 (history)

## Pin

- `FREEZE_CERTIFICATION_SHA` = `ef79ae447d20f71099aea0a045c25c93f777cbe8`, the current LOCKED `FCS` row (equal to the `M3` row) of [`ARCH_FREEZE_SHA_LADDER.md`](../ARCH_FREEZE_SHA_LADDER.md). Older records name an earlier FCS; the ladder's current row governs.
- The pin is by the ARCH-FREEZE delegate and is **not ratified by the Operator**. It is void if ARCH-FREEZE re-pins; then only rows whose cited files changed need re-verification.
- ARCH-FREEZE is not CLOSED.
- Old base: `eadb1c2116feb0a2090b234a36fd4182bd6ace8d` (r1). New: r2.

## Method

- Every row was read against `git show` / `git grep` at the pin: cited path, symbol, line, maturity, qualification, reuse class and limitations. Stale facts were corrected in [`SFX_CAPABILITY_INVENTORY.json`](SFX_CAPABILITY_INVENTORY.json) and its [rendering](SFX_CAPABILITY_INVENTORY.md).
- PDC-X domain audit verdicts are quoted from the reports in [`platform_domain_completeness/`](../platform_domain_completeness/PDC_INDEX.md) with their own audit SHA. They were not replayed here.
- The schema [`sfx.capability_inventory.v1.schema.json`](design/schemas/sfx.capability_inventory.v1.schema.json) is new (none existed); it is a PROPOSED design draft.
- The version string `+r2` matches the pattern in `design/schemas/sfx.capability_resolution_report.v1.schema.json`. The `sfx-resolve` skill copies the value verbatim and uses `+r1` only as an example, so no `agent-env/` change is needed.

## Resolution check output

Script check at the pin: each `code_path` segment (`path:line symbol`) must exist and the line must contain the symbol; other file citations in the text fields must exist and line numbers must be in range (the meaning of those secondary lines was checked by reading, not by the script); every cited certification SHA is an ancestor of the pin and is named in a record under `docs/`.

```text
base_sha=ef79ae447d20f71099aea0a045c25c93f777cbe8
inventory_version=sfx-capability-inventory.v1+r2
rows=37 unique_ids=37
code_path citations=110 other path citations=56
unresolved=0
schema_errors=0
cited_certification_shas=22 not_ancestor=0 not_named_in_docs=0
```

## Difference table against r1

No reuse class changed, so no task gains or loses a reuse basis. The affected tasks column is this record's mapping of rows to delivery tasks; the delivery specification does not list rows per task.

| Row | What changed | Class before / after | Affected tasks |
|---|---|---|---|
| CAP-01 | Lines; GR-10 red-gate statement outdated (PDC-D6-R028 audited PASS); replay wording | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-06 |
| CAP-02 | Lines; STRICT/PRODUCT gap re-confirmed for the production builder (SFX-GAP-15) | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-06, SFS-W2-12 |
| CAP-03 | Lines; later TOOL-LIFE-X re-audits recorded as CONDITIONAL | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-06 |
| CAP-04 | Lines and full paths | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W1-06 |
| CAP-05 | Full paths | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W1-06, SFS-W3-04 |
| CAP-06 | Lines; PDC-D1-R011 UPGRADE audited PASS | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W1-06 |
| CAP-07 | Full paths; GR-10 red-gate statement outdated | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-06, SFS-W2-09 |
| CAP-08 | Lines and full paths | REQUALIFICATION_REQUIRED / REQUALIFICATION_REQUIRED (unchanged) | SFS-W1-02, SFS-W1-06 |
| CAP-09 | Literal dev signing key finding outdated (PDC-D6-R008 PASS); a static raw-secret scan exists, R007 still PARTIAL | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-05, SFS-W2-10 |
| CAP-10 | Lines and full paths | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-08, SFS-W5-02 |
| CAP-11 | Lines; mutable-profile citation moved | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W1-03, SFS-W2-06 |
| CAP-12 | Full paths | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-03, SFS-W4-05 |
| CAP-13 | Lines; D5 audit verdicts added; maturity stays PARTIAL | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-02, SFS-W2-07, SFS-W3-01 |
| CAP-14 | Lines; lifecycle metrics (PDC-D4-R009) audited PASS | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-11 |
| CAP-15 | Durable SQLite store now exists; D8 audit verdicts and EX-D8-02 added | REQUALIFICATION_REQUIRED / REQUALIFICATION_REQUIRED (unchanged) | SFS-W1-02, SFS-W2-11 |
| CAP-16 | Lines; D5-R012 comparison audited PASS | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-11, SFS-W5-06 |
| CAP-17 | Cross-tenant negatives (PDC-D6-R019) audited PASS | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W1-02, SFS-W2-10 |
| CAP-18 | Lines | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-09 |
| CAP-19 | Lines and full paths; allowlist widening still present (SFX-GAP-17) | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-09, SFS-W4-06 |
| CAP-20 | Lines and full paths | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-03 |
| CAP-21 | Full paths | EXTEND_CONTRACT / EXTEND_CONTRACT (unchanged) | SFS-W1-02, SFS-W2-03 |
| CAP-22 | Full path | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-11 |
| CAP-23 | Full paths; D6-R014 audited PASS; D2-R005 PARTIAL | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W1-05 |
| CAP-24 | Recurrence code now exists; production reach excepted (EX-D7-02) | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-04, SFS-W3-04 |
| CAP-25 | Generator emits igx-* agents only; sfx-* agents still not generated (SFX-GAP-06) | EXTEND_CONTRACT / EXTEND_CONTRACT (unchanged) | SFS-W4-06 |
| CAP-26 | Lines; SEF-X still planned | BLOCKED / BLOCKED (unchanged) | SFS-W2-01, SFS-W2-03, SFS-W2-08 |
| CAP-27 | Line; citation is a roadmap row | DEFERRED_WITH_RATIONALE / DEFERRED_WITH_RATIONALE (unchanged) | SFS-W4-05 |
| CAP-28 | Line; citation is a roadmap row | BLOCKED / BLOCKED (unchanged) | SFS-W0-07 onward |
| CAP-29 | Full paths; OD-SFX-02 and 05 now recorded | NEW_SCENARIO_FACTORY_COMPONENT / NEW_SCENARIO_FACTORY_COMPONENT (unchanged) | SFS-W4-02 |
| CAP-30 | Lines; content store now used by one PDC-X test; D8 verdicts added | REQUALIFICATION_REQUIRED / REQUALIFICATION_REQUIRED (unchanged) | SFS-W1-02 |
| CAP-31 | Lines; no replay pinned at this SHA | REQUALIFICATION_REQUIRED / REQUALIFICATION_REQUIRED (unchanged) | SFS-W1-02, SFS-W2-04 |
| CAP-32 | Lines and full paths; D2-R015 PARTIAL | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W1-05 |
| CAP-33 | DEAD_LETTERED now exists on the queue contract; D7-R013 PARTIAL, EX-D7-02 | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-04 |
| CAP-34 | Full path | REUSE_AS_IS / REUSE_AS_IS (unchanged) | SFS-W2-11 |
| CAP-35 | Full path | NEW_SCENARIO_FACTORY_COMPONENT / NEW_SCENARIO_FACTORY_COMPONENT (unchanged) | SFS-W4-05 |
| CAP-36 | Lines; D6 sandbox verdicts added | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-05, SFS-W2-06 |
| CAP-37 | Lines; still no PR-level scanner (SFX-GAP-13); OD-SFX-14 recorded as decided | REUSE_WITH_CONFIGURATION / REUSE_WITH_CONFIGURATION (unchanged) | SFS-W2-05 |

Every row also has the new `code=` SHA in `evidence_sha`.

## Limits

- Qualification IDs are historical records. No test or qualification suite was run for this note, and no row has a replay at the pin verified here. Classes were not upgraded.
- "Verified" for a class means the reuse decision was compared with the code and the cited records. Rows 08, 15, 30 and 31 stay REQUALIFICATION_REQUIRED; rows 26 and 28 stay BLOCKED.
- Missing evidence still open: CAP-02 "U1 PASS" has no record found; CAP-05 has no verified SFX-facing entry point; CAP-08, CAP-30 and CAP-31 have closures without a recorded SHA (see the companion).
- The `owner` column was kept. No ownership change was noticed in the code read, but it was not compared with a separate ownership register.
- The PDC requirements matrix is a snapshot from before the PDC-X campaign; maturity tokens that follow it were kept conservative.
- `SFX_GAP_ANALYSIS.md` and ADR-SFX-006 still cite old line numbers (not in scope).

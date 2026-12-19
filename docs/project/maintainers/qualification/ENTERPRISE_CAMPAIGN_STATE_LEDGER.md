# Enterprise Campaign state ledger

Dated state snapshot of the Enterprise Campaign (EC), moved out of section 5 of [`ENTERPRISE_CAMPAIGN_ROADMAP.md`](ENTERPRISE_CAMPAIGN_ROADMAP.md) on 2026-12-09. It records state, not requirements: scope and acceptance stay in the roadmap and its two registers ([requirement trace](ENTERPRISE_CAMPAIGN_REQUIREMENT_TRACE.md), [closure criteria](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md)). The text below is the moved snapshot, unchanged.

Static inspection of `development` at `8cde539138a572f1f40769ab906e75b509fa9bc9` (2026-12-07); up to `2675decd5b95ea322d6324999611a0208c26f1d9` only documentation and one repository tooling script changed, no product path. No test was run for it; test results quoted below belong to the revision named. "Proven" means independent evidence exists on a revision whose relevant code is unchanged. This table is a snapshot: the current state is always derived from the code and its evidence.

| ID | Subject | State |
|---|---|---|
| EC-01 | Architecture recovery | Implemented. Independent pass recorded at `893ad988b`; memory admission and GCA host files changed since, so revalidation is needed. |
| EC-02 | OTLP transport | Proven: independent pass (33 tests) at `33214c615`, OTLP code and tests unchanged. |
| EC-03 | P2C HTTP admission | Proven: independent 7/7 at `33214c615`. Remote CI was pending in that record. |
| EC-04 | Strict GCA lifecycle | Proven: verification pass recorded at `73591e5d2`, serving code and R6 test unchanged; no product work while they stay unchanged. |
| EC-05 | Strict materialization seam | Partial. Typed authority, host authorization boundary and governance pass-through exist; the authenticated smoke run was last recorded failing. |
| EC-06 | Durable replay, post-run governance | **Missing:** SQLite replay stores and post-run governance binding. Contracts, evaluation bridge, `ProductionGovernanceInputs` and the metrics store exist without a production consumer. |
| EC-07 | Strict GCA host composition | **Missing:** host composes no governance inputs, replay or metrics. Tenant binding exists. |
| EC-08 | Compatibility and replay | Partial. Last recorded 97 pass / 11 fail; one replay correction merged since; current result unknown. |
| EC-09 | W4 finding settlement | Partial. 186 findings accounted; 57-item owner subset: 26 delivered, 5 already corrected, 13 partial, 12 authority-blocked, 1 formal-blocked (predates later ARCH-FREEZE deliveries). |
| EC-10 | STATE-X citation gate | Existence gate delivered by ARCH-FREEZE; support-catalogue consistency and restore proof not verified. |
| EC-11 | Vendor routing | Delivered by ARCH-FREEZE; gate bans only `ollama` in the new test and one Ollama special case remains in the smart image loader. |
| EC-12 | FRZ coverage data | Delivery and test exist under ARCH-FREEZE; audit verdict not verified. |
| EC-13 | Audit report promotion state | Promotion computation and test exist under ARCH-FREEZE; rendered header not verified. |
| EC-14 | Evidence debt | Mechanical apply recorded (`9b456ca7c`, 1073 rows). Owner, audit and exception dispositions open. |
| EC-15 | Evidence reuse | Not established. |
| EC-16 | Campaign C | Not established; 18-surface historical matrix exists. |
| EC-17 | W2/W3 and Campaign B | Not established at the current revision. |
| EC-18 | Requirement completeness | Not established at the current revision. |
| EC-19 | Integrity and ownership of the strict GCA result (R19) | Partial; owner bindings recorded, integrity conditions not verified on a qualified revision. |
| EC-20 | Four pre-existing regressions | Partial: two cases repaired (no clean process exit recorded); two owned by ARCH-FREEZE. |
| EC-21 | SCHED-01 | Evidence gap: 6 of 15 referenced files changed since the `433ff5fb9` pin. |
| EC-22 | TRACE-X residuals | Two open rows in the parent roadmap. |
| EC-23 | Joint qualification | Not established; earlier pass invalidated (AUD-EC04-07). |
| EC-24 | Baseline checks | Not established at the current revision. |
| EC-25 | Cross-cutting findings | Open, including BLOCKER-severity findings. |
| EC-26 | Post-freeze qualification and closure | Not started; ladder values not set. |

## Addendum (2026-12-15, joint pin `8d35a86a6e0638d6c043137ba5c66acac83d42ca`)

Supplements the table above; it does not rewrite the 2026-12-07 snapshot rows. Evidence: `enterprise_campaign/ECS-S6-01/INDEPENDENT_STATEMENT.md`, `EC_PRODUCT_COMPLETE_RECORD.md`, `ECS-S5-43/CLASSIFICATION_RECORD.md`, `ECS-S5-44/COMPLETENESS_SUMMARY.json`.

| ID | Addendum state |
|---|---|
| EC-15 | Final reuse classification published (ECS-S5-43 @ joint pin): 122 items, 0 unclassified; **0 REUSED**; 88 INVALIDATED (exact blockers); 34 REVALIDATION_REQUIRED. Does not establish EC-15 "proven" reuse. |
| EC-18 | Completeness matrix refreshed @ joint pin (ECS-S5-44); structural checker OK; milestone **EC PRODUCT COMPLETE** still **NOT MET** on P3 (non-terminal dispositions). |
| EC-23 | **ECS-S6-01 task ACCEPTED** (independent V-AUD #2072): producer joint R01–R20 green @ `8d35a86…`. **Milestone EC PRODUCT COMPLETE: NOT MET** (P1, P3). Not EC CLOSED. |
| EC-26 | Unchanged: ARCH-FREEZE **FCS** and **M3** NOT SET; S7 entry blocked per spec §1.7. |

## Addendum (2026-12-15, joint pin `0ccb6ac969cd0a915e1f39a88f803702dbb210ca`)

Producer repin (#2077): full Operator-mode `run_joint_qualification.py` @ `development` HEAD; S5-43/S5-44 comparison refreshed. Independent [INDEPENDENT_STATEMENT.md](enterprise_campaign/ECS-S6-01/INDEPENDENT_STATEMENT.md) still @ `8d35a86…` until scoped re-V-AUD ([V_AUD_REPIN_HANDOFF.md](enterprise_campaign/ECS-S6-01/V_AUD_REPIN_HANDOFF.md)). **EC PRODUCT COMPLETE: NOT MET** (P1, P3 unchanged).

| ID | Addendum state |
|---|---|
| EC-23 | Producer joint green @ `0ccb6ac…`; task V-AUD acceptance @ `8d35a86…` until re-bound |
| EC-15 / EC-18 | Matrices @ `0ccb6ac…`; reuse/completeness milestone gaps unchanged |

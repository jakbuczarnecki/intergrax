# ECS-S3-08 V-AUD independent verification of the five NONE justifications

- **Verifier:** `igx-implementer` sub-agent session (model Sonnet 5.5), independent of the producer of `ECS-S3-08_NONE_JUSTIFICATIONS.md` (PR #1459, branch `worktree-agent-ae3592684b3674b7a` @ `2876132e79762f33b8eb95a035a698ccb8e01609`). I did not write that record and re-derived every number below from the repository.
- **Revision examined:** `origin/development` @ `b5281543f91424b08461a969849252ba5c55d306` (`git rev-parse HEAD` in the verifier worktree, exit 0). Finding baseline: `258bbf6abb6fdbb92ef0185d058527fbb1e47f04`. The producer examined `c4f150893`; counts below are on `b5281543f`.
- **Scope guard:** docs-only. No product change, no decision, no finding status or qualification status is changed. No PASS is claimed for anything not run. TENANT-X gates were not rerun (per order).
- **Paths:** relative to `docs/project/maintainers/qualification/enterprise_quality_oversight/` where they start with `campaign_a/`.

## Verdicts

| Finding | Verdict | One-line reason |
|---|---|---|
| EQOA-A1-007 | CONFIRMED_SCOPED | Conclusion holds; the producer's count reconciliation is wrong in detail (see below). |
| EQOA-A1-016 | CONFIRMED_SCOPED | No edit needed; the finding stays an open Operator decision (DP-34/DP-35), NONE must not be read as clearing it. |
| EQOA-A2-013 | CONFIRMED | Cure is an ancestor and the harness gates file is green (see command 9). |
| EQOA-A4-008 | CONFIRMED_SCOPED | No action needed; the 12 vs 10 puzzle is explained, but "cause removed by C25-C28" is not accurate. |
| EQOA-A5-013 | CONFIRMED_SCOPED | NONE holds only as conditional on named tasks; the producer missed ECS-S2-02, which closes the COMPAT-X half. |

None REJECTED.

## EQOA-A1-007 (97 ledger-only stage IDs): CONFIRMED_SCOPED

Re-check (command 3, 4, 5):

- Roadmap `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`: section 3 heading line 386, section 5 heading line 1971. First-column IDs (`*` and backticks stripped, separators and the header cell `Etap` removed): 283 distinct section 3 IDs, 244 section 5 data rows, **98** ledger IDs absent from section 3. Same script on the baseline roadmap (`258bbf6`, sections 3 at 336 and 5 at 1921): **97**. The producer's 98 is reproduced.
- The producer's explanation of 97 vs 98 is wrong. It says the difference is the placeholder row and that the inventory has 98 `NO_TABLE_ROW` rows. Actual: `grep -c NO_TABLE_ROW` = 98 counts a prose summary line (inventory line 13); table rows only (`grep -c "^|.*NO_TABLE_ROW"`) = **97**, equal to the baseline count. The delta to today is **one new ledger row**, `AW-7C-P2..CERT (subsumed)` (roadmap line 2036, added by commit `08716b4c0` "EC04 W4 Package D"), plus the placeholder `remaining mandatory stages` renamed to `Remaining mandatory parent stages (explicit index)` (line 2224, count-neutral).
- The new row is self-declared "SUBSUMED - LINEAGE ONLY ... no separate section 3 stage rows (EQOA-A1-023 / EQOA-A2-010)", the same disposition class as the inventoried rows (`LINEAGE_ONLY`). It has no inventory row under that name (the inventory has `AW-7C-P2` as `PROSE_ORPHAN`).
- Reason it is still NONE: the finding is awareness-only (`arch_freeze_impact=NONE`); every ledger-only row is either inventoried with a disposition or self-labelled lineage/bookkeeping. The inventory is pinned to the baseline and does not include the one post-baseline row.

Scope of the confirmation: justified for the finding as stated. The inventory is one row behind the roadmap; that is an owner-document refresh item, not a reason to reject.

## EQOA-A1-016 (PROD-Q CLOSED while FRZ-PRD-01..12 OPEN): CONFIRMED_SCOPED

- Roadmap line 534 (section 3 row) and line 2199 (ledger) carry "CLOSED BY OPERATOR - SCOPED ... LIVE QUALIFICATION DEFERRED / FULL PRODUCTION QUALIFICATION NOT ACHIEVED / LIVE SLICE OPEN": confirmed. `qualification/PROD_Q_OPERATOR_SCOPE_CLOSURE_2026_11_02.md` exists.
- `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md` lines 237-248: FRZ-PRD-01..12, all twelve status OPEN: confirmed (12 of 12).
- The producer read 4 of the 10 roadmap hits for `PROD-Q.{0,12}CLOSED`. I read all of them (lines 265, 266, 534, 536, 537, 701, 2197, 2198, 2199, 2200): each is scoped ("live slice may remain OPEN/BLOCKED", "parent CLOSED is not required for entry", "historical", or older ledger rows that say NOT CLOSED). No unqualified closure claim in the roadmap.
- Other documents (the producer did not open them): `arch_freeze_program/WP12_OPEN_QUESTIONS.md` line 41, `historical_certification_campaign/dossiers/hist03/HIST03_PRODQ_RESIDUAL_QUALIFICATION.md` and `PROD_Q_PLATFORM_PRODUCTION_QUALIFICATION.md`: all use the scoped wording (P0/P2/P3 "CLOSED - OPERATOR ACCEPTED / SCOPED") or are the finding's own register row. The 25 other files returned by the same grep (EBH-7, PROD-Q-R1-R7 records, EQO registers) were not opened; they are historical records of sub-stages, so this is a sampled, not exhaustive, confirmation.
- Caveat that must travel with the NONE: `WP12_OPEN_QUESTIONS.md` line 41 lists A1-016 as `ACCEPTED_LIMITATION / BLOCKS / yes`, owner Operator (DP-34/DP-35 with A3-025, A7-019), "a standalone acceptance conflicts with the per-row rule C8 ... folded into the FRZ decisions (PT-D10)". So NONE here means "no edit to the owner documents", not "decision made". The producer states this; I confirm the statement is accurate. Impact floor `CONDITIONS` stays.

## EQOA-A2-013 (W3-Q2 closed while three global harness gates failed): CONFIRMED

- Roadmap line 1988 (W3-Q2 closure at `b67281105f17...`, three global gate failures classified as non-W3 inventory debt), line 414 (`HARNESS-QINF-01` `[x] CLOSED`), line 2012 (independent exact-SHA audit accepting `0155580ac9b4185ad815d542d187879e6d384a10`): all read and match.
- `git merge-base --is-ancestor 0155580ac9b4185ad815d542d187879e6d384a10 origin/development` exit 0 (command 6).
- Targeted test: `tests/qualification/harness_01/test_harness_01_gates.py` (command 9): 41 passed in 148 s, exit 0 (a first attempt hit my 280 s timeout during dependency install, exit 124, no verdict; the file was then run to completion once).
- Reason: closure-then-cure is documented with SHAs in both rows and the cure is in the history of `development`; nothing remains to edit.

## EQOA-A4-008 (24-concern skeleton left 12 domains outside any concern): CONFIRMED_SCOPED

- `campaign_a/A4/concerns.json` has 28 entries (command 7); `campaign_a/A4/spec_concern_mapping.json` maps the spec's 20 concerns onto executor concerns (source: planning-session message 2026-11-15). The finding's own recommendation ("compare the list with the spec's 20 concerns; A8 treats the domains separately") has therefore been carried out.
- Producer caveat "12 vs 10" resolved. `campaign_a/A4/package_map.jsonl` has 10 rows with `classification=DOCUMENTED_DOMAIN_OUTSIDE_CONCERN_LIST` (command 8): `autonomous_work`, `cli`, `codecraft`, `harness`, `prompts`, `runtime/adaptive`, `runtime/attestation`, `runtime/codecraft`, `runtime/middleware`, `runtime/runtime_intelligence`. Two of the finding's twelve are no longer in that class because the map was re-run after C25-C28 were added: `intergrax/collaborative_work` is now `OWNED` (concern C26) and `intergrax/scaffold` is now `OWNED` (C25, C28); `intergrax/runtime/cognition` is `OWNED` with an owner document (`REASONING_AND_COGNITION.md`) and no concern. So the drop is a re-mapping, not a loss.
- Correction to the producer: it states the cause "was removed by the Operator-side delivery of the 20 concerns". Not accurate for the ten remaining packages: C25-C28 are MCP Server, Artifact lifecycle, Vendor/backend replaceability and Scenario-facing contracts; none of them covers autonomous work, codecraft, harness, prompts, adaptive, attestation, middleware or runtime intelligence. Those ten still map to no concern, and the spec's 20 concerns do not include them either. The finding stands as a true but harmless observation: the spec's concern list itself omits these domains; they are covered as domains in A8.
- A8 coverage (command 8): `campaign_a/A8/domain_rows.jsonl` names `autonomous_work` (3 rows), `intergrax/cli` (2), `codecraft`, `intergrax/harness`, `prompts`, `runtime/adaptive`, `runtime/attestation`, `runtime/middleware` (1 each) and reasoning/cognition (1); runtime intelligence has no row text in `domain_rows.jsonl` but `A8/domain_docs.json` has a domain `ENTERPRISE_RUNTIME_INTELLIGENCE` (2 hits). I did not read the rows' content beyond the match, so "covered" means "named", not "assessed to a verdict".
- Reason for NONE: meta-process observation, `arch_freeze_impact=NONE`, no product change; A8 is the designed home. Residual: the label persists in `package_map.jsonl` by design.

## EQOA-A5-013 (closed-world counters re-pinned without independent re-execution): CONFIRMED_SCOPED

- Re-pin history since baseline reproduced (commands 10, 11): `tests/qualification/tenant_x/_replay_x_carrier_reconciliation.py`: `17ee001ee`, `da5ca5b53`, `40dc5915a` ("Re-pin TENANT-X replay-head carriers to 849"); COMPAT-X repin-delta test and PDC-X D6 matrix: `2d599ce3f` (T-IGX-236-A, #1091). Matches the producer.
- `EC08_EVIDENCE_RECEIPT.md` line 3 "Verdict: NOT ACCEPTED. 12 gates stay red (B1, B2). Author evidence only; no independent verification" and line 48 "B3 - independent verification ... missing": confirmed. `ARCH_FREEZE_NODE_LEDGER.md` lines 125-126: PT-Q06 and PT-Q07 are `UNK`, "no in-repo closure cite": confirmed. `governance/tickets/T-IGX-236-A.md` line 36: held red candidate "7506 raw and 2069 surfaces against pins 7505 and 2068": confirmed.
- Ownership check against the delivery specification (my own review; the producer missed one task):
  - TENANT-X: `ECS-S5-37` "TENANT-X gates exit 0 on the product-final revision with an independent verdict", evidence V-RUN and V-AUD. Covers the replay-carrier gates with independence.
  - COMPAT-X: `ECS-S2-01` (acceptance "COMPAT-X gates exit 0") and `ECS-S2-02` (acceptance "the repin-delta test passes"; scope names `test_compat_x_pdc_x_p7_repin_delta.py`). The producer did not cite `ECS-S2-02`; it is the task that directly owns the seven red repin-delta tests. Evidence for S2-01/S2-02 is V-GATE/V-DOC, not V-AUD, so the COMPAT-X half gets a gate run, not an independent verdict, unless ECS-S5-31 or the final audit adds one.
  - PT-Q06/PT-Q07: `ECS-S5-31` states "PT-Q gates stay with their ARCH-FREEZE owner; EC binds, never reruns them". So the campaign binds, it does not re-execute; the independent re-execution stays an ARCH-FREEZE item. None of `ECS-S2-01`, `ECS-S2-02`, `ECS-S5-31`, `ECS-S5-37` was merged on `development` at `b5281543f` (no matching commit subject in the last 400).
- Verdict: NONE is acceptable for this finding's own scope (accepted limitation whose only action is a freeze-SHA run owned elsewhere). It is **conditional**, as the producer says, and the condition is now precise: (1) ECS-S2-02 and ECS-S2-01 turn the COMPAT-X repin-delta and count gates green; (2) ECS-S5-37 produces an independent verdict for TENANT-X; (3) PT-Q06/PT-Q07 are closed by the ARCH-FREEZE owner, not by this campaign. If any of the three is dropped or descoped, A5-013 must reopen as a finding owned by that task. Nothing here claims the re-pins were independently verified.
- Producer's claim about 7 failing repin-delta tests on its revision was not rerun here (I ran only the A2-013 file); I take it as the producer's record, consistent with the held red candidate in T-IGX-236-A.

## Commands run (exit codes)

| # | Command | Exit | Result |
|---|---|---|---|
| 1 | `git fetch origin development worktree-agent-ae3592684b3674b7a` | 0 | development `b5281543f`; PR branch `2876132e7` |
| 2 | `git rev-parse HEAD` | 0 | `b5281543f91424b08461a969849252ba5c55d306` |
| 3 | Python ledger-only count over roadmap sections 3/5 (current and `258bbf6`) | 0 | current 283/244/98; baseline 283/242/97; added `AW-7C-P2..CERT (subsumed)`, placeholder renamed |
| 4 | `grep -c NO_TABLE_ROW` / `grep -c "^\|.*NO_TABLE_ROW"` on the stage inventory | 0 | 98 / 97 |
| 5 | `git log -3 -S"AW-7C-P2..CERT (subsumed)"` on the roadmap | 0 | `08716b4c0` |
| 6 | `git merge-base --is-ancestor 0155580ac... origin/development` | 0 | ancestor |
| 7 | read `A4/concerns.json`, `A4/spec_concern_mapping.json` | 0 | 28 concerns; 20 spec concerns mapped |
| 8 | `grep` of `A4/package_map.jsonl`, `A8/domain_rows.jsonl`, `A8/domain_docs.json` | 0 | 10 outside-list packages; A8 names as above |
| 9 | `uv run pytest tests/qualification/harness_01/test_harness_01_gates.py -q -o cache_dir=<scratch>` | 0 | 41 passed in 148 s |
| 10 | `git log 258bbf6..HEAD` on the TENANT-X carrier file | 0 | 3 commits |
| 11 | `git log 258bbf6..HEAD` on the COMPAT-X repin test and D6 matrix | 0 | 1 commit |

`igx_goal test-claim` could not be issued: the verifier session has no goal session id (`igx_goal: bad goal id ''` for `--epoch 1`, with and without `--session`), so command 9 ran without a claim; it is one targeted file, run once, no xdist, not a regression run.

## Result

| Finding | Verdict | Condition carried forward |
|---|---|---|
| EQOA-A1-007 | CONFIRMED_SCOPED | inventory is one row behind (`AW-7C-P2..CERT (subsumed)`); correct the producer's 97/98 explanation |
| EQOA-A1-016 | CONFIRMED_SCOPED | stays open at DP-34/DP-35 (A3-025, A7-019, PT-D10); floor `CONDITIONS` |
| EQOA-A2-013 | CONFIRMED | none |
| EQOA-A4-008 | CONFIRMED_SCOPED | ten packages still map to no concern; covered by A8 by name only |
| EQOA-A5-013 | CONFIRMED_SCOPED | conditional on ECS-S2-01/S2-02, ECS-S5-37 (V-AUD) and ARCH-FREEZE PT-Q06/PT-Q07 |

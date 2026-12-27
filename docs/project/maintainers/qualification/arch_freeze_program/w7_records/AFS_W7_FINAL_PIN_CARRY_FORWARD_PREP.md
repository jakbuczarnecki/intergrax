# W7 row verdicts: carry-forward from T4 to the final pin (preparation)

**Prepared before the final pin; claims no outcome.**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05, section 1.8a rules 2 and 4). Item: AFS-W7-05-P352.

Status after this record was written: PR 2361 is merged into `development` (merge commit `7f6de042208e7b643574bd4dbd73933fe78269f2`); G2 `4d605cc0ce7ed1a469ee4b9a42441a91e411d999` is pinned ([`OD-AF-99`](../operator_decisions/OD-AF-99-G2-PIN-4d605cc0-2026-12-27.md)); `<R>`, `<FCS>`, `<M3>` are open. The diff `75879377930b61c29c420ae3ab7aad2db47abc4e..4d605cc0ce7ed1a469ee4b9a42441a91e411d999` includes `intergrax/queueing/` paths and application host paths, so both conditional classes below apply. The class tables are otherwise as written; re-derive them from that diff before use.

- **Form:** follows [`W7_CARRY_FORWARD_T3_T4.md`](rows_m3_277d417a/W7_CARRY_FORWARD_T3_T4.md). It is not an audit and rules no row.
- **T4:** `277d417a70050850833c078bab1818be92d36145` (verdicts in [`AFS_W7_T4_ROW_VERDICT_INDEX.md`](AFS_W7_T4_ROW_VERDICT_INDEX.md)).
- **Final pins:** `<G2>`, `<R>`, `<FCS>`, `<M3>`: open.
- **Scope:** changes no row status; decides nothing about ENTRY, admission or CLOSED.

## 1. Procedure

1. `git diff --name-only 277d417a70 <M3>`.
2. Map the paths through [`family_path_rules.tsv`](AFS_W7_M3_9D91C812_REQUALIFICATION_SCOPE_evidence/family_path_rules.tsv). Its rows that start with `OD-AF-50 heading:` are not path rules.
3. A path outside every rule is not thereby unaffected; read it against the row evidence.
4. The auditor decides CARRIES or RE-RULE per row. A row carries only with identical relevant inputs or an independent equivalence record.

## 2. Pre-classified candidate table (the final call is the diff at `<M3>`)

| Class | Rows / families | Why / trigger |
|---|---|---|
| Re-rule, certain | TEN-01..12; HRN-08; SEC family (direct: SEC-03, SEC-05, SEC-06, SEC-08); PLG family; EXE family; REG family; RPL-04; TRC-03; TRC-06; CTL-02; CTL-08; OWN-05; HRN-04; HRN-07 | scope of the DF-250 product fix (OD-AF-85 point 1) |
| Conditional: the fix reaches `queueing/` | REL-08, REL-09, STA-03, REC-01, REC-07, REC-08, PRD-03, CTL-02 | only if `queueing/` paths are in the diff; CTL-02 is already in the certain class |
| Conditional: the fix reaches application hosts | PRD; CFG-02, CFG-03, CFG-07; GOV-04, GOV-05, GOV-06, GOV-08; EXE-07; STA-06, STA-08; TRC-08; DEBT-04; FRZ-08; OWN; BND | only if application or host paths are in the diff |
| Conditional: a `/contracts/` file or a `compat_x` repin | CTR, TYP, EVOL | contract or compatibility inputs |
| Conditional: prod-delta ledger edit under `roadmap_replay_x` | AUD, FRZ | ledger inputs |
| Carry unchanged (confirm by diff only) | everything else | identical inputs |

## 3. Re-bound regardless of rows

Certifying run, ECAP 2.C, VBN, EBH-7 B6 and L3 replay, PT-Q02, RB-2 / IIAC binding, N2 checks, manifest drift, pre-freeze ENT baseline. Each is bound to the new SHA; no result is carried by this file.

## 4. Auditor brief per work package

Common to every package: independent of the implementers (section 1.8a rule 1); read-only; state the SHA of every cited run; classify each own row CARRIES or RE-RULE against `git diff --name-only 277d417a70 <M3>`; re-rule only rows that do not carry; change no status. Prior verdict files: `rows_m3_ef79ae44/WP_<X>_ROW_VERDICTS.md` and the T4 addenda in [`rows_m3_277d417a/`](rows_m3_277d417a/).

| Package | Families | Specific points |
|---|---|---|
| C | RPL | RPL-04 is certain re-rule. |
| D1 | EXE, GOV, REC | EXE family certain; GOV and REC conditional rows as in section 2. |
| D2 | TRC, STA | TRC-03, TRC-06 certain; STA-03, STA-06, STA-08, TRC-08 conditional. |
| E | CFG, CTL, HRN | CTL-02, CTL-08, HRN-04, HRN-07, HRN-08 certain; HRN-08 is re-ruled after the DF-250 fix; OD-AF-85 point 7 covers only `EX-L-10`. |
| F | AUD, EVOL, FRZ | prod-delta ledger and `/contracts/` triggers; the W8 set stays with AFS-W8-03. |
| G | SEC, TEN | TEN-01..12 and the SEC family certain; TEN-02, TEN-04, TEN-05, TEN-11 are not PASS at T4; check `rag.retrieve`, `rag.ingest_document` and the index lifecycle tools (DF-250 scope); OD-AF-85 points 5 and 8 ([row application](AFS_W7_05_OD_AF_85_ROW_APPLICATION.md)). |
| H | BND, CMP, CTR, TYP (and item G-24) | conditional on application hosts, `/contracts/`, `compat_x`. |
| I | DEBT, REL | DEBT-04 has no PASS at T4 (NOT DETERMINABLE; see DF-252 below). |
| J | DOC, OWN, PLG | PLG family and OWN-05 certain; OD-AF-85 points 3 and 4. |
| K | OBS, REG | REG family certain; OD-AF-85 points 2 and 6. |
| L | PRD | PRD conditional; X-1 rows stay under their exclusion. |

## 5. Open inputs

- **Independence recognition for the new SHA:** OD-AF-82 point 14 recognises the AI auditor for `277d417a70` only; for `<M3>` it is not determined.
- **DF-252 replay:** an independent B6 auditor session dispatches the `ebh7_p3_l3` replay itself at the final pin and judges that run; `EDER-D-0569` stays open until then.

## 6. What this preparation did not do

- No diff against `<M3>` exists, so no row is classified as final and no counts are given.
- No test, checker or run was executed.

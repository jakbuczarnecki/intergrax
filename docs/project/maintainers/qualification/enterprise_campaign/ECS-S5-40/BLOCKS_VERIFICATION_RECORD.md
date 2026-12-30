# ECS-S5-40 - BLOCKS impact verification state (five findings)

Revision (read): `3390aebb1917a398698d3002069b49908b3f6a36` (`development`). Contracts C-AUD, C-DEC; evidence V-AUD, V-DEC.
Rule applied: a BLOCKS impact is removed only after a verified fix (independent, V-AUD) or an Operator decision (D-2). Neither exists as a merged record for any of the five, so all five KEEP BLOCKS. No BLOCKS impact was changed, no limitation accepted, and nothing here is a self-certified verification. Independent V-AUD is arranged by the orchestrator.

## Sources read

- `docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/x/X-08/BLOCKS_IMPACT_READ.md` (EQO-X-08: all five `BLOCKS_ARCH_FREEZE` / `BLOCKED`, owner route `WAIT_FOR_OPERATOR`; no downgrade without an Operator packet).
- `docs/project/maintainers/qualification/EC25_BLOCKS_EVIDENCE_RECEIPT.md` (M-003, base after PR #1220; states it changes no BLOCKS impact and is not independent exact-SHA evidence).
- `.../eqo_closure/EQO_B2_DISPOSITION.jsonl` (all five: `OWNER_DECISION`, task EQO-X-08), `.../eqo_closure/EQO_ARCH_FREEZE_IMPACT_MATRIX.jsonl`.
- Search for an Operator decision (D-2) or an independent audit on these ids in `enterprise_campaign/` and `arch_freeze_program/`: none found at this revision (the ids occur only in the ECS-S0-01 baseline, mapping them to this task).

## Per-finding state

| Finding | Severity | Current verification state | Disposition | Exact blocker (missing input; owner; unblocks) |
|---|---|---|---|---|
| EQOA-A1-017 | MEDIUM | Receipt: product defects named by the audit fixed (`C-1`, `C-2` tests pass; `H01-F015` guard present); the roadmap still labels TOOL-LIFE-X `CLOSED - INDEPENDENTLY ACCEPTED`. Receipt is not independent. | KEEP BLOCKS | Operator decision on the roadmap label (or independent exact-SHA evidence for TOOL-LIFE-X); owner Operator / TOOL-LIFE-X stage owner; revision `3390aebb1`; unblocked by a C-DEC record or a V-AUD report bound to an exact SHA. |
| EQOA-A2-017 | INFO | Receipt: status snapshot outdated; `PDC_SHA_LADDER.md` records `GLOBAL_AUDITED_SHA` PASS_SCOPED and closure publication `feaa2a87d` (PR #603); `PDC_INDEPENDENT_AUDIT.md` G-01 `VERIFIED_FIXED`. Documents read, no PDC gate re-run. | KEEP BLOCKS | Operator decision to change the impact (D-2) after an up-to-date snapshot; owner PDC-X; unblocked by refreshed snapshot plus C-DEC record, or a V-AUD that re-runs the PDC gate at an exact SHA. |
| EQOA-A3-021 | MEDIUM | Receipt: all 42 `FRZ-OBS/RPL/SEC/REL/REG` freeze-checklist rows `OPEN`; no product defect. | KEEP BLOCKS | Independent freeze evidence for those 42 rows; owner ARCH-FREEZE / PDC-X; unblocked by the ARCH-FREEZE audit settled in ECS-S7-07 (C24: not deferred past freeze). |
| EQOA-A7-005 | INFO | Receipt: `FRZ-DEBT-01..06` `OPEN`; independent acceptance of `FIND-VBN-PARTIAL` (`PT-VBN`) recorded as not started. | KEEP BLOCKS | Independent acceptance of `PT-VBN` and closure of `FRZ-DEBT-01..06`; owner ARCH-FREEZE; unblocked by a V-AUD record at an exact SHA. Track DECISION (WP12-Q01: DS-5). |
| EQOA-A7-029 | INFO | Receipt: partly outdated; six of the Operator decisions now COMPLETE/EXECUTED/SUPERSEDED/COMPENSATING (`OD-ENT-02`: live enforcement not in place); `OD-ARCH-FREEZE-01` open. | KEEP BLOCKS | Operator decision `OD-ARCH-FREEZE-01` (admission and closure text); owner Operator; unblocked by its decision record (C-DEC) and then independent verification of the rest. |

Counts: 5 findings, 5 keep BLOCKS with an exact blocker, 0 verified dispositions, 0 BLOCKS removed, 0 missing, 0 double.

## Acceptance status

The ECS-S5-40 acceptance ("each of the five carries a verified disposition, or keeps BLOCKS with an exact blocker; no BLOCKS removed without verification or decision") is met on its second branch for all five. C24 stays open until the blockers above are settled (not later than ECS-S7-07).

## Update 2026-12-26 (OPD-122): PDC gate re-run for EQOA-A2-017

Current state read from the PDC records: `PDC-X` is `CLOSED` on the roadmap (IIAC SCOPED, declared exceptions); P8 verdict `PASS_SCOPED` at `969cbd964c679d563b02e55f065b452d46fdf90b` (it was `PARTIAL` at `d39a520dd`); P9 merged, `FINAL_CLOSURE_PUBLICATION_SHA` `feaa2a87d41c3c8ae95724590291f360d0232016` (PR #603); `G-01` `VERIFIED_FIXED`. The stale banner of `PDC_ROADMAP_CLOSURE_TEXT.md` was refreshed. Impact class `BLOCKS` is unchanged.

Gate (identified from `PDC_INDEPENDENT_AUDIT.md`: `tests/qualification/pdc_x` and the generator checks), revision `8c9cbd383e` (branch `ecs-s3-05-opd`), Windows, `uv run --no-sync`:

| Command | Exit | Result |
|---|---|---|
| `python scripts/qualification/pdc_x_requirements.py --check` | 0 | 172 rows, schema valid, FRZ 225/26 |
| `python scripts/qualification/pdc_x_wbs.py --check` | 0 | 107 rows assigned, 39 batches, no write conflicts |
| `python scripts/qualification/pdc_x_inventory.py --check` | 0 | 366 items, 0 unmapped, anchors resolved |
| `pytest tests/qualification/pdc_x -q -p no:randomly` (venv without the `llm-*` extras) | 1 | 1514 tests: 1473 passed, 33 failed, 8 skipped |
| `pytest` on `pdc_x/d3` `test_d3_f01_stream_guard.py`, `test_d3_f02_refusal_paths.py`, `test_d3_f08_langchain_ollama_stream.py`, with `llm-mistral` and `llm-langchain-ollama` | 1 | 74 passed, 13 failed (all in `f02`), 7 skipped |
| `pytest tests/qualification/pdc_x/d3/test_d3_f02_refusal_paths.py`, also with `llm-cohere-native` and `llm-gemini` | 0 | 52 passed |

The gate is **not green**. 30 of the 33 failures were missing optional extras and pass once the extras are installed. 3 failures remain, one assertion in three tests: `p6_impact/test_p6_impact_map_coverage.py`, `p6_impact/test_p6_impact_tier3_root_rule.py` and `xd/test_xd_12_evol_ent_audit.py` report "46 PDC-touched product modules map to no check" (for example `intergrax/capability_catalog/*`). This order changes no product module, so the failures are treated as pre-existing (no separate baseline run). Owner: PDC-X impact map. The refreshed snapshot therefore supports the closure record, not a green gate at this revision; whether the finding's `BLOCKS` changes stays an Operator decision (D-2). Not an independent V-AUD.

## Reproduce

```text
git rev-parse HEAD                                    # 3390aebb1917a398698d3002069b49908b3f6a36
read x/X-08/BLOCKS_IMPACT_READ.md and EC25_BLOCKS_EVIDENCE_RECEIPT.md                 # states above
grep -rlE "A1-017|A7-029|OD-ARCH-FREEZE-01" docs/.../enterprise_campaign docs/.../arch_freeze_program   # no independent verification or D-2 record
```

## Limits

Read of existing records only. No test or gate was run for this record, so it is not a verification and not independent.

## Update 2026-12-30 (ECS-S5-42-FIXK): PDC gate run again for EQOA-A2-017

Implementer run at `d38f58c21ed95c6f0da48fdd3dd212765c5166f2` (branch `ecs-s5-42-fixk`), Windows, the worktree `.venv`
without the Mistral, Gemini and Cohere packages, nothing installed. The three generator checks
(`pdc_x_requirements.py`, `pdc_x_wbs.py`, `pdc_x_inventory.py`, each `--check`) exited 0.
`tests/qualification/pdc_x` was run in three parts, each with `-p no:randomly`:

| Part | Directories | Exit | Result |
|---|---|---|---|
| A | `d1`, `d1_repair`, `d2`, `d2_repair`, `d3`, `d4` | 1 | 495 passed, 16 failed, 7 skipped |
| B | `d4_repair` to `d8_repair`, `n_repair` | 0 | 629 passed |
| C | `p6_debt`, `p6_ecapfix`, `p6_impact`, `p6_model`, `p6_repair`, `p8_repair`, `reg_p`, `xd` | 1 | 364 passed, 3 failed |

The gate is **not green** and this is not a pass. The 16 failures of part A are all in
`d3/test_d3_f02_refusal_paths.py` for providers whose packages are not installed here; they were not rerun with the
packages. The 3 failures of part C are the known impact-map nodes (46 PDC-touched product modules map to no check;
ruled out of ARCH-FREEZE by OD-AF-79 and OD-AF-107, owner not the Enterprise Campaign). Impact class `BLOCKS` is
unchanged (OPD-122). Not an independent V-AUD.

Rerun of part A on 2026-12-30 at `22f5eb1f7c0473c4b7a454ff68c5758363a9997f`, after the locked extras `llm-cohere-native`,
`llm-mistral` and `llm-gemini` were installed into the worktree `.venv` from the local `uv` cache
(`uv sync --locked --inexact --offline`, nothing downloaded, no tracked file changed):

| Part | Directories | Exit | Result |
|---|---|---|---|
| A | `d1`, `d1_repair`, `d2`, `d2_repair`, `d3`, `d4` | 0 | 518 passed, 0 failed, 0 skipped |

The table of the first run above is kept as history. Parts B and C were not rerun. With the packages installed the only
failures left are the 3 impact-map nodes of part C (1511 passed, 3 failed over the three parts, on two revisions), so
the gate is still **not green** and this is not a pass.

# ECS-S5-25 (WB11) V-AUD independent verification

Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S5-15..26, ECS-S5-25 = WB11, stage AUD)
Findings: EQOA-A6-007, A7-037, A1-008, A1-012, A1-015, A2-023, A2-024, A2-051, A7-003, A7-007. The auditor did not produce the run.

## Overall verdict

**CONFIRMED_SCOPED, bound to run revision `ce8b857c1bcb4c6f4ed43af91a2ef53eb8cfd97d`.**

- The producer's execution record is reproduced exactly: 254 passed, 2 skipped, 0 failed; the static probe output is byte-identical.
- The producer's dispositions are NOT all accepted. Two of the four `REFUTED_AT_REV` labels (A1-012, A1-015) are overreach and are downgraded to CONFIRMED_SCOPED. A6-007 is refuted with a scope note and with better evidence than the producer cited. A2-051 `REGISTER_PRESENT_PENDING_AUD` rests on a false-positive oracle and is downgraded.
- The verdict covers the run revision only. Seven product files changed after it (section 5); the DRV list names what must be re-run.
- This audit has no Operator-designated independence and made no commit to the run. Its independence is that it did not author the dossier, ran in its own detached tree, and recomputed every claim.

## 1. Preregistration integrity and ordering

- `sha256(PREREGISTRATION.md)` at `ce8b857c1` = `90d9e41339cebd016b9e92d6f03db881415fb6b6052e552d41d318daa0f7ee7b`; `probes.py` = `ccb3a87b...479b`; `_s5_probe_lib.py` = `b4f844b1...b92ef`. All three equal `PREREGISTRATION.sha256` (recomputed with `git show <rev>:<path> | sha256sum`, and `sha256sum -c`-equivalent on the current tree).
- `ce8b857c1` (DES, 2026-12-10T19:05:37+01:00 = 18:05:37Z) touches exactly three files (`PREREGISTRATION.md`, `.sha256`, `probes.py`). The producer run started 18:06:17Z (manifest), 40 s after the DES commit. `evidence/`, `EVIDENCE.md` and `DISPOSITION_RECORD.md` first appear in squash merge `9279d2474`. The run revision is the DES commit itself, so DES predates or equals the run.
- Limits: commit timestamps are author-controlled; "pushed before" is not independently notarised. `ce8b857c1` is not an ancestor of `origin/development` (squash merge); it is reachable as an object.
- Weak oracle design (not a tamper finding): the A7-037, A1-008 and A2-051 oracles were fixed before EXE, but their definitions are loose (see per-finding rows).

## 2. Re-run of the preregistered probes (single run, own detached tree)

Detached tree at `ce8b857c1` under the auditor's own worktree area. Static probe: `uv run python .../probes.py <out>`. Pytest: the 18 preregistered files, one `uv run pytest <file>` at a time, `-q --tb=line`, no xdist (the preregistration runs them in one invocation; per-file results are equivalent for the junit-per-file oracle).

| Probe | Auditor result | Producer record |
|---|---|---|
| ST25 static | exit 0; `static_results.json` sha256 `d523f33a622b1cea0e9db86537f8f1777b7dc01548d5d2678b8fe74667c63e8c` | identical digest (byte-identical) |
| PT25 P0 (8 files) | 133 passed, 2 skipped, 0 failed | 133 / 2 / 0: match |
| PT25 P23 (2 files) | 10 passed | 10: match |
| PT25 R5 (2 files) | 37 + 5 passed | match |
| PT25 R2 (2 files) | 35 + 14 passed | match |
| PT25 DUP | 2 passed | match |
| PT25 other (3 files) | 3 + 1 + 14 passed | match |
| Total | 254 passed, 2 skipped, 0 failed | 254 / 2 / 0: match |

The two skips are `tests/qualification/prod_q/test_prod_q_p0_integrity.py:239` (POSIX-only) and `:305` (Windows descendant termination, "STOP: ARCHITECTURE DECISION REQUIRED"). Neither is an inventory or closed-world test (the closed-world assertions are `test_prod_q_p0_current_head.py` Q01-Q07, 7 passed).

Additional auditor probes (not preregistered, labelled as such):
- A-X1: `tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py` at `ce8b857c1`: 19 passed. This is the RW_PLAN NT-ROW-008 test for A6-007; the producer's PT25 does not include it.
- A-X2: a probe with the real manifest ids (91 checks) and the real impact map (219 prefixes), see A6-007.
- A-X3: `pytest tests/qualification/prod_q --collect-only -q`: 468 tests collected in the directory (no tests executed).

## 3. Per-finding verdicts

| Finding | Producer disposition | AUD verdict | Proven | Not proven / evidence |
|---|---|---|---|---|
| EQOA-A6-007 | REFUTED_AT_REV | **REFUTED** (scoped to `intergrax/` and `agents/`; `applications/` is covered by a reviewed tree-wide rule) | With real manifest ids, new packages under `intergrax/` and `agents/` (also `intergrax/platform/...`, `intergrax/runtime/...`) are unmapped and escalate to FULL: `impact_map.py:531-555` (`unmapped_product_paths`), caller `changed_since.py:176-196` (`escalated_to_full=True`); A-X1 19 passed (`test_wd_changed_since_default_deny.py:70` a01, `:207` a12, rename `:122`, deletion `:131`). 1260 of 8098 tracked product `.py` files are unmapped today, so the default-deny is active, not vacuous | The producer's probe `probes.py:30-36` passes `manifest_check_ids=frozenset()`, which makes every path unmapped; it cannot distinguish default-deny from a map hit, and PT25's ent-audit files do not test it. The producer evidence is therefore not probative; the verdict rests on A-X1/A-X2. A new package under `applications/` maps to ENT-A checks (narrow, not FULL) by design (`impact_map.py:223-230`, test a01b `:77`): a documented residual. Uncommitted or untracked files are invisible to `git diff since..HEAD` (`changed_since.py:31`) by design |
| EQOA-A7-037 | CONFIRMED_EVIDENCE_GAP | **CONFIRMED_SCOPED** | In the 3 trees, 150 markers (`pytest.skip/skipif/xfail`) in 121 files; 0 reasonless (own grep finds no bare `skip`/`xfail`/`skip()`); 118 files not named in `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py`, whose docstring scopes it to nine skips of one GHA run (`:4-9`). The original "15 reasonless" claim does not reproduce | `importorskip`/`no_ci` (22 lines in the 3 trees) are not counted by the probe; `unittest` skips not counted; trees outside the 3 not scanned; whether those markers fire at run time is unknown. Missing: a run-time skip inventory (junit `skipped` nodes) mapped to dispositions, and an owner decision whether reasoned markers need register rows (owner: EBH-7 skip-register owner). The substring test `f in reg_text` is a coverage proxy only |
| EQOA-A1-008 | CONFIRMED_EVIDENCE_GAP | **CONFIRMED_SCOPED** | 225 `FRZ-` rows in `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`; whole-token search finds 0 rows naming any of the 8 stages (own grep: `EBH-2E` 0, `EBH-2F` 0, `EBH-2F-R` 0) | The matrix uses family keys: `EBH-2*` in 62 cells, `GOV-X1` in 16, `EBH-2G`/`-R1`/`-R2`/`-R2-R1` in others. Whether the 12 roadmap-linked FRZ-BND/CTR/EXE rows carry such a family key was not established (the roadmap lines naming the stages did not yield FRZ ids by grep). Missing: owner mapping of the 12 FRZ ids to the 8 stages (ARCH-FREEZE acceptance-matrix owner) |
| EQOA-A1-012 | REFUTED_AT_REV | **CONFIRMED_SCOPED** (producer label rejected) | R5 gate files hold at the run revision: 37 + 5 passed | The finding is an `ACCEPTED_SCOPED_LIMITATION` about breadth (one gate; full COMPAT suite not run), not a claim that the gate is red. A green gate cannot refute it: `tests/qualification/compat_x` has 20 test files and PT25 ran 4. The preregistration itself leaves the limitation to the Operator (D-2). Correct reading: gate green at rev, limitation persists |
| EQOA-A1-015 | REFUTED_AT_REV | **CONFIRMED_SCOPED** (producer label rejected) | An in-tree replay record now exists for P0 (133 + 2 skipped) and for the two P2/P3 gate files (10), reproduced by the auditor | The cited P0 count 438/436/0/2 is not reproduced: PT25 runs 8 P0 files (135 tests) and `tests/qualification/prod_q` collects 468 tests (A-X3). The historical log stays untracked. The claim "P2/P3 not replayed" is answered only for the two named gate files; whether they are the complete P2/P3 closure sets is unproven. Missing: a run of the full directory at an identified revision (Operator-mode) or an owner statement of which files made up 438 (PROD-Q stage owner) |
| EQOA-A2-023 | EXACT_BLOCKER (independent audit) | **CONFIRMED_SCOPED** (the independence input is partly supplied here) | This audit supplies an independent exact-SHA replay of the P0/P2/P3 gate files at `ce8b857c1`: green, reproduced, and it did not author the dossier | Still missing: independent audit of the closure records themselves (P0-R1 x8 row, Path B amendment, roadmap wording "independently accepted" where the reviewer was an operator session); replay of the full P0 scope; the P0 replay on a tree free of unaudited corrective `ddc87044`. Owner: PROD-Q stage owner supplies the scope list; the Operator designates the independent reviewer if a replay by this agent is not accepted as independence |
| EQOA-A2-024 | REFUTED_AT_REV | **REFUTED** (at `ce8b857c1` only) | The P0 closed-world gate is green at the run revision, reproduced: `test_prod_q_p0_current_head.py` Q01-Q07 7 passed, factory-AST 20, gates R1x3..R1x6 64; the 2 skips are process-group tests, not the inventory | The unknown in the finding ("whether it still passes") is resolved for this revision only. Seven product files changed afterwards (section 5), two of which (`_factory.py`, `wiring.py`) are in the P0 production-registration surface; DRV must re-run P0 |
| EQOA-A2-051 | REGISTER_PRESENT_PENDING_AUD | **CONFIRMED_SCOPED** (label downgraded) | R2 gate files green at rev (35 + 14 passed). The `a2_051` oracle matched 9 files by file-name regex (`probes.py:161`); none of the four register documents (`KNOWN_RED_REGISTER.md`, `known_red_register.v1.json`, `EC25_KNOWN_RED_CLASSIFICATION.md`, `AFS_W3_22_KNOWN_RED_DISPOSITION.md`) mentions `COMPAT-X-R2-P0-R2`, `47` or `1633` (own grep, no hits). The 47 figure appears only in `COMPAT_X_CONTRACT_SCHEMA_EVOLUTION_CERTIFICATION.md:443`; the debt register entry `EDER-F-0080` carries the finding itself with owner QUAL-X | The 47 historical failures are not re-run and no disposition exists. `RED_BASIS_UNRECORDED_GREEN_AT_REV` is the accurate preregistered label; `REGISTER_PRESENT` was a false positive. Exact blocker: the original "targeted current-head suite" selection command (the session capture is not in tree) and a per-failure mapping to fix, waiver or still-red. Owner: QUAL-X (per `EDER-F-0080`), not a generic known-red register owner. Not something this audit can supply: the selection is not recoverable from the tree |
| EQOA-A7-003 | CONFIRMED_EVIDENCE_GAP | **CONFIRMED** | `ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md` at `ce8b857c1` contains none of `DG-001`, `DG-002`, `OPEN-BP-01` (own grep: 0 matches for `DG-00`, `OPEN-BP`; reproduced by the static probe) | Missing: a closed-world inventory mapping each PARTIAL/DEFERRED entry to frozen scope or an evidence-backed exclusion (ARCH-FREEZE owner). Evidence gap, not a product defect |
| EQOA-A7-007 | CONFIRMED_EVIDENCE_GAP | **CONFIRMED_SCOPED** | Pins resolve; product files changed from pin to run revision: `a2ed11f0` 1257 (+102231/-41921), `8245b747` 1257, `202239f7` 1262 (own `git diff`); DUP gate 2 passed | The zero-PROHIBITED and zero-duplicate counts are not re-derived at the run revision; a green DUP test does not do it. Missing: re-run of the hardcoding scan and the DUP-X register derivation at the run revision (EBH-6 / DUP-X register owner). Blocker named by the producer is accepted |

Producer headline claims, re-judged:
- "254 tests passed": CONFIRMED (254 passed, 2 skipped, 0 failed).
- REFUTED A6-007: accepted with the scope and evidence corrections above. REFUTED A2-024: accepted at the run revision. REFUTED A1-012 and A1-015: rejected, now CONFIRMED_SCOPED.
- Evidence gaps A7-037, A1-008, A7-003, A7-007: all four confirmed (A7-037, A1-008, A7-007 scoped).
- Exact blockers: A2-023 independence is partly supplied here (replay), the rest stays open with the owner named above; A2-051 is a valid blocker but its owner is QUAL-X and its missing input is the original selection plus per-failure mapping.

## 4. Blocker check

| Blocker | Missing input named | Owner named | AUD judgement |
|---|---|---|---|
| A2-023 | independent exact-SHA verdict | AUD verifier | Replay supplied here; closure-record audit and full P0 scope still missing (above) |
| A2-051 | classification of 47 failures | "known-red register owner" | Owner corrected to QUAL-X; add the original selection command as an input |
| A7-007 | re-derivation of registers at the run revision | EBH-7 / GOV-X1 | Accepted; the register owners are EBH-6 hardcoding and DUP-X |
| A1-008 | owner mapping of FRZ rows | ARCH-FREEZE matrix owner | Accepted |

## 5. Drift check (run revision to `origin/development` `9279d2474`)

`git diff --stat ce8b857c1 origin/development -- intergrax agents applications`: 7 files, +300/-16:
`intergrax/integrations/providers/llm_guardrail/_factory.py`, `intergrax/runtime/long_running/{postgresql_task_checkpoint_store,scheduler,store,uncertain_reconciler,uncertain_store_support,wiring}.py`.

Empty diff for: `intergrax/platform/enterprise_audit`, `scripts/enterprise_audit`, `tests/qualification/{prod_q,compat_x,ebh_7,pdc_x/xd,ent_audit_x}`, `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md`, `ARCH_FREEZE_B2_DEBT_REGISTER_RECONCILIATION.md`, the roadmap. Other test drift (4 new test files under `tests/`) is outside the probed paths.

## 6. DRV list (to re-run at the new head)

1. PT25 group P0 (8 files): `_factory.py` and `long_running/wiring.py` are in the production-registration surface the closed-world gate inspects (A2-024, A1-015, A2-023).
2. PT25 group P23 (2 files): reachability of hosting and integration surfaces (`long_running/*`).
3. PT25 group R2 (`test_compat_x_inventory_gates.py`, `test_compat_x_persisted_r2_final_gates.py`): `postgresql_task_checkpoint_store.py` and `store.py` are persisted-store modules (A2-051).
4. PT25 group R5 (2 files) and `test_prod_q_r1_durable_seal_store.py`: re-run for completeness (R5 p0 gates take about 20 minutes).
5. `ST25.a7_007`, plus the DUP gate: the pin deltas change by the drift above (counts become 1257/1257/1262 plus drift files).
6. A6-007: `test_wd_changed_since_default_deny.py` (the auditor's addition) at the new head; `ST25.a6_007` is vacuous and must not be the only evidence.
7. Static probes `a7_037`, `a1_008`, `a7_003`, `a2_051`: no input drifted (documents unchanged), no re-run needed beyond a digest check.
8. Corrections (COR) must carry: negative tests for any corrected defect, a repaired A2-051 oracle (match content, not file names), and the corrected A1-012 and A1-015 dispositions.

## 7. Limits of this audit

- Seven independent grep and git checks substitute for a re-derivation of the original findings' own scans (A1 alpha1, A7 scans); those were not re-run.
- The Windows run skips two process-group tests; the P0 integrity evidence on POSIX is not reproduced here.
- No `test-claim` was recorded: this audit ran without an opened goal.

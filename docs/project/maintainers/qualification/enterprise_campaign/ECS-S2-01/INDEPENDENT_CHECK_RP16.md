# ECS-S2-01 RP16 - independent check of the repair batch

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
  (ECS-S2-01, ECS-S1-16; rules 1.8a, 1.8b)
- Candidate: `131143c2f8b768d2b308108e448db84894bbed77`; previous `6a7888927e7b29e7e33d122019b6bfc8416358ad`
- Date: 2026-12-28
- Checker: an AI session, not an external audit (OPD-116). It did not write the change and repaired nothing. No
  status, acceptance or PASS is set here.

## Verdict

**CONFIRMED WITH FINDINGS.** The claims on the product move, the S1-05 test, the re-pin and the records hold. The
findings below do not disprove them; C-1 is a red gate that stays on the candidate.

## 1. Product move

- `checkpoint_resume_validation.py:830-850` has the same two `except` branches, returned texts, warning text and
  arguments as the removed `progress_service._task_snapshot_error`. The caller is `progress_service.py:40`.
- The extra frame of `_validated_task_snapshot` does not change `extract_tb(...)[-1]`, the innermost frame.
- Nothing new is exposed or logged: the text is built by `snapshot_validation_summary`
  (`checkpoint_resume_validation.py:82-94`), and the log holds checkpoint id, function name and line only.
- The one behaviour difference is the logger name (C-4).
- No tier violation or cycle: both files are in `intergrax/`, `progress_service` already imported that module, and no
  new module-level import exists. The test imports succeeded.
- One `Task.model_validate` call is left in the module (`:827`), used at `:362` and `:837`.
- `git diff --stat 6a7888927e 131143c2f8 -- tests/qualification/state_x governance .github scripts pyproject.toml
  uv.lock` is empty, so `RAW_TASK_SNAPSHOT_PARSER_ALLOWLIST` (`_r4_r1_restore_consumer_support.py:203-211`) is unchanged.
- The progress view still reaches a second, older parse in `partial_results.py:105`; unchanged and allowlisted.

## 2. S1-05

- Positive test: same live strict invoker and real `acquire`; only the run, identity and grant tenant became the host
  tenant. Admission request, saturation, release and undeclared-tool refusal are still asserted.
- Order in `invoker.py`: registry lookup, canonical inner guard, then `_require_current_attempt_authorization`, whose
  first step is `_require_run_tenant_matches_wiring`, before governance.
- Mutation (early `return` in that function, reverted, tree clean afterwards): the negative test failed with
  `DID NOT RAISE ToolHostTenantViolationError`, 11 others passed. A second run that printed the result showed
  admission **was requested** for `test-tenant` / `workspace.list_files`. So nothing earlier refuses this run.

## 3. Re-pin

- Product paths changed since `6a7888927e` (under `intergrax`, `agents`, `applications`): `progress_service.py` (last
  `c24f140c16`) and `checkpoint_resume_validation.py` (last `47c7841f5d`). Both have a ledger row with head
  `47c7841f5d`, and neither differs from that head at the candidate.
- COMPAT-X fixture difference: measurement SHA, one ticket, and one exclusion move (`model_validate:362:1` removed,
  `:827:1` added). The live scan gives raw 7649, surfaces 2139, exclusions 5510, shim 534, unclassified 0, and `:827:1`.
- Membership by own scan: 63 added and 3 removed against the pin; 34 and 2 against `accepted_added` and
  `accepted_removed`; equal by name to `COMPAT_EXACT_DELTA.json` and the accepted fixture; gate violations: none.
- TRACE-X 147 -> 148: the only change of the invoker since `a506e17367` is `6b3aeb7102` (one import and one argument
  inside an existing block); `RuntimeConfig(` is at line 148. The registry change is that number only. The pin move is a
  line move; the invoker change that caused it is not only an import.

## 4. Records and runs

- Dossier: `build_campaign_c_dossier.py --check` reports no drift; G2 `4d605cc0ce` agrees with the ladder.
- F2 and F3 corrections are right (see section 5).
- Logs in `ec-rp15/.tmp/session/tasks` agree with the numbers in `REPIN_16.md`: state_x 747/6, long_running 181/10,
  s1_05 12, ledger 424, COMPAT-X 150, 159, 127, TRACE-X 514 and 229 over 43 distinct files, NPSC-5E 156.
- Uncommitted TRACE-X line: the registry was last written 02:39:48 (+01:00). The TRACE-X runs started 03:02:39 or later
  and therefore used it. Some state_x, long_running, COMPAT-X and ledger runs started before the edit; I found no
  reader of that line number there (the ledger and `dup_x`/`ebh_6` use the path). `25791865cd` adds only that line and
  `REPIN_16.md`, and `25791865cd..131143c2f8` adds documents only. **The results apply to the candidate.** The task
  files record no tree hash, so this binding rests on times.

Own runs at the candidate:

| Run | Result |
|---|---|
| `rp16v-s105` (`s1_05`) | 12 passed |
| `rp16v-statex` (`test_state_x_r4_r1_restore_consumer_convergence.py`) | 48 passed |
| `rp16v-dossier` (`test_ecs_s5_32_campaign_c_dossier.py`) | 17 passed |

## 5. Earlier findings at `131143c2f8`

| Finding | State | Basis |
|---|---|---|
| V4D-1 | **Closed** | builder `--check` and 17 tests; it returns when the ladder moves again |
| V4D-3 | **Open** (INFO) | `ruff check` still reports 16 errors in `partial_results.py`, unchanged by the batch |
| V4D-4 | **Closed** | line pin agrees with the source; TRACE-X result reused from the implementer logs, not rerun |
| S2-01 F1 | **Closed for the campaign records only** | OD-AF-64 point 10 and OD-AF-67 accept `document_parser.py`; `REPIN_15.md` is corrected. DF-202 and DF-257 (`ARCH_FREEZE_DEFERRED_FINDINGS.md:215`, `:270`) and the other ARCH-FREEZE notes still say pending |
| S2-01 F2 | **Closed** | counts 534 / 63 / 34 agree with the live scan |
| S2-01 F3 | **Closed** | `EVIDENCE.md:14-34` states 34/2 and that the specification still says 28/2 |

## Findings

| Id | Severity | File and line | Finding |
|---|---|---|---|
| C-1 | MEDIUM | `ECS-S2-01/REPIN_16.md:58-61` | Five tests of `test_ecs_s5_42_register.py` are red on the batch (`rp16b-campaign.log`). Disclosed, not repaired. "Red before this batch" is plausible (`0662986b13` is an ancestor of the previous candidate) but the RP16 logs hold no run at `6a7888927e`, and I did not run the file. |
| C-2 | LOW | `ECS-S2-01/REPIN_16.md:44`, `:50` | "Product code at `47c7841f5d`" does not hold for the s1_05 row: `rp16b-s105b` ran at 02:28 (+01:00), before that commit (02:30:29), on an uncommitted tree. My 12 passed at the candidate covers the result. |
| C-3 | LOW | `checkpoint_resume_validation.py:832-834` | `logging` and `traceback` are imported inside the function so that the line pin 45 in `_compat_x_persisted_schema_reconciliation.py:201-205` does not move. No gate is weakened, but a gate pin shapes product code. |
| C-4 | INFO | `checkpoint_resume_validation.py:843` | The warning moved from logger `intergrax.debug.progress_service` to the validation module's logger; a log filter on the old name no longer sees it. The unit test was moved to the new name. |
| C-5 | INFO | `test_state_x_r1_checkpoint_resume_terminal.py:416-434` | Gate q22 matches only the form `Task.model_validate(checkpoint.task_snapshot)`; the helper passes a local name. The claim of one parse call is true in the source (`:827`), but the gate alone would not prove it. |

## Not checked

- The long sets (state_x, long_running, ledger, COMPAT-X, TRACE-X, NPSC-5E) were not rerun; no CI run, no `prepush`.
- Remainder count, legacy-projected count and remainder fingerprint of COMPAT-X were not recomputed.
- The five red S5-42 tests, the "six rows" and "twelve files" statements, and the earlier re-pins RP12 to RP15.
- PostgreSQL and Redis paths. Operator chat messages behind the decision records.
- The runs were not registered with `igx_goal test-claim` or `test-record`.

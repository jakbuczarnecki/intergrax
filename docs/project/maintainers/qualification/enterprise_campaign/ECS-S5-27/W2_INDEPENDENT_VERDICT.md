# ECS-S5-27 W2 independent verdicts (ECS-S5-02..14 and EQOA-A2-027)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-02..ECS-S5-14, ECS-S5-27). Contract C-AUD, evidence V-AUD. Machine-readable rows: `W2_INDEPENDENT_VERDICTS.jsonl`.

Verification revision: `origin/development` `6e0837090cf3301c1fb28e72c70fd3f24b846022` (branch `ecs-s5-27-w2-verdicts`). Nothing was corrected.

## Independence statement

The verifier produced none of the W2 records, product changes or the ECS-S5-23 correction. It wrote only the two files named above. It judged each item against its own acceptance text (specification: product change located on an identified revision, a test exercising it passes, routed findings dispositioned or an exact blocker).

## Verdicts

| Item | W2 | Recorded | Independent verdict |
|---|---|---|---|
| ECS-S5-02 | EQO-W2-01 | Met | MET |
| ECS-S5-03 | EQO-W2-02 | Met | MET |
| ECS-S5-04 | EQO-W2-03 | Met | MET |
| ECS-S5-05 | EQO-W2-04 | Met | MET |
| ECS-S5-06 | EQO-W2-05 | Met | MET |
| ECS-S5-07 | EQO-W2-06 | NOT_MET | MET (blocker invalidated) |
| ECS-S5-08 | EQO-W2-07 | Met | MET |
| ECS-S5-09 | EQO-W2-08 | Met | MET (one observation) |
| ECS-S5-10 | EQO-W2-09 | Met | MET |
| ECS-S5-11 | EQO-W2-10 | Met | MET |
| ECS-S5-12 | EQO-W2-11 | Partly, then corrected to green | MET |
| ECS-S5-13 | EQO-W2-12 | Partly met | PARTLY_MET (record overstates what is missing) |
| ECS-S5-14 | EQO-W2-13 | Partly met | PARTLY_MET |
| EQOA-A2-027 correction (ECS-S5-23) | - | CORRECTED_DOC_DRIFT | MET (text), requalification still open |

No item is NOT_MET or NOT_VERIFIABLE as a whole. F-3 inside ECS-S5-14 is NOT_VERIFIABLE (definition not found).

## Method

1. Fetched `development`, branch from `origin/development`, HEAD recorded above.
2. Extracted every commit sha from the 13 `EVIDENCE.md` files and ran `git cat-file -e` plus `git merge-base --is-ancestor <sha> HEAD`: every sha exists and is an ancestor of HEAD. The recorded revisions `6fb11eca9`, `1054041b5`, `0dbba5ac5`, `aac3246c6` are ancestors too.
3. Checked that every cited test path exists (all do; the one brace-expanded path in ECS-S5-07 expands to six existing files).
4. Staleness: `git diff <recorded revision> HEAD` over each item's cited test files. Changed since the record: `test_wa_contract_relocation_parity.py` (+14, item 03), `test_wb_serving_bind_defaults.py` and `test_rw_bnd05_provider_switch_gate.py` (items 04, 14), `test_rw_runtime_no_vendor_sdk_outside_providers.py` (1 line, item 07), three wiring files (item 12, already explained by its correction). The other cited test files are unchanged. Product code under `intergrax/runtime/nexus` and `intergrax/runtime/execution` changed since `6fb11eca9` (20 files, item 02).
5. Test run, one process, no xdist, 13 files, one per item, chosen to prefer files that changed since the record or carry negative tests. Interpreter: `python -m pytest` from this worktree (so this worktree's `intergrax` imports), using the existing local environment named below because it holds the extras. Free RAM was above 3 GB. Result: **205 passed, 0 failed, 0 skipped** (345 s). Files: `tests/unit/runtime/nexus/test_fc1_agent_router_posture_and_fallback.py`, `tests/unit/architecture/test_wa_contract_relocation_parity.py`, `tests/unit/applications/test_wb_serving_bind_defaults.py`, `tests/unit/skills/test_skill_execution_pinning_durability_guard.py`, `tests/qualification/ent_audit_x/unit/test_wd_changed_since_default_deny.py`, `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py`, `tests/unit/applications/test_fc2_queue_worker_fail_closed.py`, `tests/unit/governance/test_e05_role_separation_identity.py`, `tests/unit/queueing/test_rw_recovery_no_double_execution.py`, `tests/unit/applications/test_a4007_caller_import_refusal.py`, `tests/unit/applications/test_tool_skill_bootstrap_evidence.py`, `tests/unit/applications/_shared/test_fc1_harness_strict_persistence_wiring.py`, `tests/unit/applications/test_harness_evaluation_wiring.py`. No goal was open, so `igx_goal test-claim` was not possible (same as in the recorded runs).
6. Source reads for items 07, 13, 14 and the A2-027 correction as listed below.

## ECS-S5-07: the blocker

- Extras involved: `llm-langchain-ollama` (`langchain-core>=0.3,<2.0`, `langchain-ollama>=0.2,<2.0`) and `llm-anthropic` (`anthropic>=0.25,<1`, `tiktoken>=0.7,<1`). Declared at `pyproject.toml:273` and `:278`; `uv.lock` carries them (`llm-langchain-ollama` at lines 1981, 2142-2143, 2250). `langchain-core` alone is also in `dev-ci-rag` and `dev-unit-cert`; `langchain-ollama` only in `llm-langchain-ollama`.
- Already installed on this machine: the existing environment of another local worktree (`.claude/worktrees/agent-a0b56c144cf21fe26/.venv`) holds `langchain-core 1.3.3`, `langchain-ollama 1.0.1`, `anthropic 0.76.0` and `tiktoken 0.12.0`. The three first versions equal the `uv.lock` pins. Nothing was installed or downloaded; that environment was only used read-only as an interpreter, and the imported `intergrax` was confirmed to be this worktree's.
- Result: `test_rw_runtime_timeout_enforced.py` (65 tests, 7 `langchain-ollama` cells) passes with 0 skipped, so the 5 recorded failures and the Anthropic skips are gone. The recorded other 6 files (241 passed at `1054041b5`) were not re-run by me.
- The recorded dichotomy "a run with the extras, or an Operator decision on the skip behaviour" was false: the extras were available. The skip behaviour is an ordinary test defect (Low): the autouse fixture at `test_rw_runtime_timeout_enforced.py:136` fakes `langchain_ollama` but not `langchain_core`, so those cells fail instead of skipping. Fixing it is test-only repository work, no Operator decision.
- Limit: this is not a `uv run --extra ...` run on a fresh lock-resolved environment; equality to the lock is shown by version only.

## ECS-S5-13 and ECS-S5-14: what is missing

ECS-S5-13 (PARTLY_MET). The record states that WL-K1-A-05..07 have "no commit found on development". That is false at the recorded revision:
- A-05 (Q-RC-01 schedule stores as `UncertainScheduleSource`): `58e35789d` (2026-12-09) adds `list_uncertain` to `postgresql_task_checkpoint_store.py`, `store.py`, `uncertain_store_support.py`; ancestor of `0dbba5ac5`.
- A-07 (Q-RC-03 drain controller wiring): `intergrax/applications/_shared/queue_active_work.py` builds `BackgroundActiveWorkController`, imported by `hosted_asgi_serving.py:23`; present at `0dbba5ac5`. `AFS_W3_PRIOR_DELIVERY_VERIFICATION_RECORD.md` (W3-11) says the same.
- A-06 (Q-RC-04 enqueue sites): possibly still open (EDER-D-0141 says so; `applications/local_workspace_application/host/artifact_retention.py:173-182` builds `TaskRequest` with no identity). I did not confirm that identity is required there.
- C-03/04 strict-root supply residuals: the receipt `EC17_W2_CAMPAIGN_B_RECEIPT.md:82` says "not investigated"; no work is recorded since.

Doable repository work: yes, all of it. "An approved ticket per batch" is not a blocker (the Operator's order authorises work). Reserved parts only: any FRZ promotion or qualification status.

ECS-S5-14 (PARTLY_MET). Part G, G-09 and 052-E are located and tested. A4-040: not doable here; it is held by the Operator ruling of 2026-11-17 (option A of Q4) and decision D-3, settled in ECS-S7-07; the specification says it does not gate S5 or S6. F-3: "held per EC-F Group D"; I could not locate F-3's definition or the hold's source in a bounded search, so it is NOT_VERIFIABLE. The record's "ticket and owner decision" is again not a valid blocker; the real blocker is the hold, whose owner is not named. Unknown whether the hold is a reserved decision.

## EQOA-A2-027 correction (WB09, ECS-S5-23)

Verdict MET for the correction text.
- The corrected wording is now at roadmap lines 568 and 2233 (`PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md`); lines 537 and 2204 cited in the record have drifted since. Commit `b78241673` (PR #1523) changed only the two phrases "unsupported" and "untested".
- Claims checked against sources: acceptance commit `552e37984` is dated 2026-10-23; `bc7739c07` (2026-11-12) added `disable_skill`, `remove_skill`, `upgrade_skill` to `intergrax/skills/host_lifecycle.py` (absent at `552e37984` and `bc7739c07~1`; now at lines 147, 184, 221); `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py` was added in the same commit and calls the three functions (12 test functions). The text is accurate.
- Not verified: the "17 passed" figure for that test (file not run, outside the 13-file budget).
- Still open (not part of the correction): independent requalification of the old-SHA acceptance; the row still reads `CLOSED - INDEPENDENTLY ACCEPTED` next to a note that the label is not validated (pre-existing wording).

## Findings

| # | Severity | Item | Finding |
|---|---|---|---|
| F1 | Medium | ECS-S5-13 | Record states no commit exists for WL-K1-A-05 and A-07; both landed before the recorded revision. The record understates delivery and overstates the open set. |
| F2 | Medium | ECS-S5-07 | Recorded NOT_MET on a false dichotomy; extras were present and the test passes. |
| F3 | Low | ECS-S5-07 | Five langchain-ollama cells fail instead of skip without `langchain_core` (test hygiene). |
| F4 | Low | ECS-S5-13, 14 | "Approved ticket" named as a missing input; no longer a valid blocker. |
| F5 | Low | ECS-S5-14 | F-3 has no locatable definition; hold owner not named. |
| F6 | Low | ECS-S5-04 | Ticket T-IGX-043-H lifecycle state and ledger lag behind the code (documentation). |
| F7 | Low | ECS-S5-09 | Acceptance wording "TRAIN_PIN material paths" not addressed literally. |
| F8 | Low | ECS-S5-10 | Q-RC-04 residual (EDER-D-0141) not mentioned. |
| F9 | Low | ECS-S5-23 | Line numbers 537/2204 and `host_lifecycle.py` 112/149/184 are stale (now 568/2233, 147/184/221). |
| F10 | Low | ECS-S5-02, 03, 04 | Records run slices on the pre-fix tree `6fb11eca9`; item 02 has product drift since, only 1 of 7 files re-run by me. |

## What I did not verify

- Per-item test files beyond the one chosen per item (the other recorded files are taken from the record; those unchanged since the record were not re-run). 205 tests is the only fresh run.
- Whether each recorded negative test fails red at the prior revision (no red-at-prefix replay).
- Independent PT-Q02 audits, FRZ status, ECS-S5-33 gate run, and the ECS-S5-01 REUSED classification itself.
- Q-RC-04 identity requirement at `artifact_retention.py`; C-03/04 content; F-3 definition.
- `test_d1_skill_lifecycle.py` execution; roadmap lines other than the two corrected ones.
- A lock-resolved `uv run --extra` run for ECS-S5-07.
- Nothing was run through `uv run --extra`; a `.venv` was created by `uv run` for the goal CLI in this worktree (ignored, not committed).

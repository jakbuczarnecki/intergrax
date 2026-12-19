# ECS-S5-20 (WB06) - COR, DRV, CLS record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-15 .. ECS-S5-26 block, instance ECS-S5-20 = WB06; stages COR, DRV, CLS).

Run revision: `c9dfa5b8099f029438244fe2e5e69f3c5896cb70`. Audit: [`V_AUD_INDEPENDENT_VERIFICATION.md`](V_AUD_INDEPENDENT_VERIFICATION.md) (overall CONFIRMED_SCOPED, bound to that revision). Producer dispositions: [`DISPOSITIONS.md`](DISPOSITIONS.md). [`PREREGISTRATION.md`](PREREGISTRATION.md) is unchanged (sha256 `8fe328a2704f66bf9a121e26029c0f1df0a073dc816f134143c3c6301f82f1f1`). This record was produced at `origin/development` `aac3246c6ea6bd1fb418560b152df3e555f78c83`. No product code is changed here.

## COR

### COR-a: guarding negative tests are real (revert the fix, run one test, restore)

Each mutation was temporary, made in the worktree only, undone with `git restore`, and the same single test was then re-run green. Windows 11, Python 3.12, one pytest process at a time, no xdist.

| Finding | Fix hunk reverted (temporary) | Single test run | Fix reverted | Restored |
|---|---|---|---|---|
| A4-042 | `intergrax/globals/settings.py`: the four defaults back to `pl`, `pl-PL`, `pl-PL`, `Europe/Warsaw` (fix commit `1b4ee296a`) | `tests/unit/globals/test_global_settings_neutral_defaults.py` | FAIL: `assert 'pl' == 'en'` (1 failed) | 1 passed |
| A4-025 | gate classification: the entry `("architecture/release_cycle_tracker.py", "resolve_release_cycle_count")` deleted from `_CLASSIFIED`, so that read is unclassified (equivalent to a new unclassified read) | `tests/qualification/config_x/test_config_x_runtime_ambient_env_gate.py::test_runtime_environment_reads_are_all_classified` | FAIL: `unclassified os.environ/getenv access` (1 failed) | 1 passed |
| A5-002 | `intergrax/llm_adapters/providers/gemini_adapter.py`: the chat-session stream path put back on the bare `_provider_dependency_attempt()` instead of `_execute_streaming` (hunk 1 of fix commit `8a9c1f797`) | `tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py::test_stream_messages_is_denied_by_the_protected_work_guard_before_the_sdk`, with `--extra llm-gemini --extra llm-langchain-ollama` | FAIL: `[gemini]` DID NOT RAISE `_Denied` (1 failed, 3 passed) | 4 passed |

A4-025: the gate is itself the correction (a test; there is no product fix hunk), so the revert is of the classification it enforces. The scanner self-test `test_scanner_detects_each_access_form` is its negative for the access forms; the stale direction is the second assertion of the proven test. A5-002: the source gate `test_every_provider_stream_method_goes_through_execute_streaming` additionally has its own negative self-test, `test_source_gate_flags_a_stream_method_that_bypasses_execute_streaming`.

### COR-b: A4-042 residuals

1. Override test (added, tests only): `tests/unit/globals/test_global_settings_env_override.py`. With the four `INTERGRAX_DEFAULT_LANGUAGE/LOCALE/REGION/TIMEZONE` variables and the two consolidation variables set, the reloaded module yields the env values, so a set variable wins. Result: 1 passed, so there is no product defect. Negative proof: with the `INTERGRAX_DEFAULT_LANGUAGE` read temporarily replaced by the literal `"en"` in `intergrax/globals/settings.py`, the single test failed (`assert 'en' == 'de'`); restored, it passed. The test reloads the module in `finally` so later tests see the neutral defaults.
2. Configuration reference: `docs/project/technical/guides/PLATFORM_CONFIGURATION.md` is an ordinary `docs/` file (agent-mergeable, not in the elevated list of `governance/merge_policy/protected_paths.yaml`). Correction to the audit residual: all six `INTERGRAX_DEFAULT_*` variables already have entries (quick-reference rows 66-71 and the "Global defaults" sections), so "missing from the configuration reference" does not hold. The entries were wrong, though: they documented the old Poland-specific defaults. Corrected here: rows 66-69 and the `Default:` lines of LANGUAGE, LOCALE, REGION, TIMEZONE now read `en`, `en-US`, `en-US`, `UTC`, as `settings.py` does. `tests/unit/docs/test_platform_configuration_reference.py`: 7 passed after the edit.
3. Package owner for `intergrax/globals`: exact blocker. Missing input: a named owner; the configuration reference names the area owner only as "Platform", not a person or role. Who must act: the Operator (assigning an owner to a package is an ownership decision). Not decided here.
4. Residual observation, not changed: root `.env.example` lines 21-23 still carry `INTERGRAX_DEFAULT_LOCALE=pl-PL`, `INTERGRAX_DEFAULT_REGION=pl-PL`, `INTERGRAX_DEFAULT_TIMEZONE=Europe/Warsaw`. It is a copyable template (explicit values, not defaults), outside the WB06 write set and pinned by `tests/unit/docs/test_root_env_example.py`. Owner of the call: the CONFIG-X owner once named (the Operator assigns). It does not affect the neutrality of the import-time defaults.

### COR-c: A4-025 other tiers and ambient-selection acceptability (exact blockers)

- Other tiers: the gate covers `intergrax/runtime` only. Missing input: a decision to extend the scan to the rest of `intergrax/`, `agents/` and `applications/`, which needs a classification of their existing reads. Owner: the CONFIG-X owner (not yet named; the Operator assigns). Not started here.
- Acceptability: whether AMBIENT selection of backends, webhooks and secrets from process env without an argument override is acceptable is a design decision. Owner: the CONFIG-X owner; the Operator while none is named. Not decided here.

### COR-d: A5-002 N-D3-1

Not evidenced by any current test: the stream-guard tests verify guard routing, not resilience (the Ollama retry cap seen under DRV is a retry-budget change, not an N-D3-1 oracle). Recorded as a separate residual, not a defect of A5-002. Owner: the LLM adapters owner via a new item that states the resilience behavior and its oracle; no owner is named in the dossier, so the Operator assigns. Not started here.

## DRV

Probed paths changed since the run revision (`git diff --stat c9dfa5b80 origin/development` over `intergrax/runtime`, `intergrax/globals`, `intergrax/llm_adapters`, `pyproject.toml`, `tests/qualification/config_x`, `tests/unit/globals`, `tests/qualification/pdc_x/d3`; raw output in `runs/DRV_diff_stat.txt`):

```text
 intergrax/llm_adapters/providers/ollama_adapter.py                  |  5 ++++
 intergrax/runtime/architecture/golden_dataset_admission.py          | 24 ++++++--
 intergrax/runtime/events/schema_guard.py                            | 29 ++++---
 tests/qualification/pdc_x/d3/test_d3_f08_langchain_ollama_stream.py | 22 ++++++
 4 files changed, 72 insertions(+), 8 deletions(-)
```

`ollama_adapter.py` (+5, retry cap): in the buffered path a configured retry budget now re-raises instead of a second re-issue. It touches the P3 subject, so P3b was re-run. `intergrax/globals`, `pyproject.toml` and the P1, P2 and P3 test files are unchanged (the f08 test file is not a P3 file). The diff between `9a8456d13` (where P3b ran) and `aac3246c6` over `intergrax`, the probed tests, `pyproject.toml` and the configuration reference is empty, so the result holds for `aac3246c6`.

P3b, exact preregistered command, run once (the tree carried only this task's tests and docs changes): `uv run --extra llm-gemini --extra llm-langchain-ollama pytest tests/qualification/pdc_x/d3/test_d3_f01_stream_guard.py -q --tb=line`

| | Run revision `c9dfa5b80` (`runs/P3b.*`) | Current development (`runs/DRV_P3b.*`) |
|---|---|---|
| Exit | 0 | 0 |
| Result | 38 passed, 0 skipped | 38 passed (no skip reported) |

Verdict: the P3b oracle still holds after the Ollama retry cap; the result equals the run. P1 and P2 were not re-run as preregistered probes: the audit found no `os.environ`/`getenv` added under `intergrax/runtime` in the diff and `intergrax/globals` is unchanged; the P1 gate test and the P2 test were each re-run green after the mutation proofs above.

## CLS

### Per-finding final disposition

| Finding | Final disposition | Evidence | Open items (exact blockers) |
|---|---|---|---|
| EQOA-A4-025 | CLOSED_SCOPED: closed for the "outside the scan" deficiency in `intergrax/runtime`; not for other tiers or acceptability. | [DISPOSITIONS](DISPOSITIONS.md), [V-AUD](V_AUD_INDEPENDENT_VERIFICATION.md), COR-a | COR-c: other tiers, acceptability (CONFIG-X owner / Operator) |
| EQOA-A4-042 | CLOSED_SCOPED: neutral defaults proven and guarded (negative proven), override test added, reference corrected. | COR-a, COR-b, `tests/unit/globals/test_global_settings_env_override.py`, `docs/project/technical/guides/PLATFORM_CONFIGURATION.md` | COR-b.3: package owner (Operator); COR-b.4: `.env.example` values (CONFIG-X owner) |
| EQOA-A5-002 | CLOSED for guard routing on the three provider stream paths (DRV re-run green at current development). | COR-a, DRV, [V-AUD](V_AUD_INDEPENDENT_VERIFICATION.md) | COR-d: N-D3-1 resilience is a separate residual (LLM adapters owner, Operator assigns) |

### Eight stages

| Stage | Status | Record |
|---|---|---|
| DES | done | [PREREGISTRATION.md](PREREGISTRATION.md), `PREREGISTRATION.sha256`, DES commit `c9dfa5b80` before the run commit |
| EXE | done | [RUN_MANIFEST.md](RUN_MANIFEST.md), `runs/P1..P3b` |
| EVD | done | `runs/*.txt`, `runs/*.exit` |
| DIS | done | [DISPOSITIONS.md](DISPOSITIONS.md) |
| AUD | done | [V_AUD_INDEPENDENT_VERIFICATION.md](V_AUD_INDEPENDENT_VERIFICATION.md), CONFIRMED_SCOPED, bound to `c9dfa5b80` |
| COR | done | this record, COR-a..d |
| DRV | done | this record, `runs/DRV_P3b.*`, `runs/DRV_diff_stat.txt` |
| CLS | done | this record |

### Acceptance statement

Met. All eight stages are recorded; the preregistration hash predates the run (V-AUD section 1); every routed finding has a disposition or an exact blocker with a named owner role (none of the blockers is a defect); the independent verdict is bound to run revision `c9dfa5b80`; a negative test exists for each corrected or guarded defect (COR-a, plus the override test). Scope limits that stay open are recorded as blockers, not as passes. No Operator decision was taken and no product code changed.

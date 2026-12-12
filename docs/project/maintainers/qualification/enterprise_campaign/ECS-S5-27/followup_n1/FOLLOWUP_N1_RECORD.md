# ECS-S5-27-N1 follow-up record

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-27; W2 items ECS-S5-04, 05, 07, 08, 11, 12).
Base SHA: `a66187466d17d4fead1b7113d6eef86f9151b691` (PR 1731). All runs: `python scripts/hooks/igx_bounded.py run --name <n> --limit 1500 -- uv run pytest <files> -q`, one process, no xdist, original Windows environment, 15 GB free RAM at start.
Revert-and-fail rule: the fix was reverted uncommitted, the named test run, then `git checkout -- <file>`; `git status --short -- intergrax` printed nothing afterwards (tree clean). No product file is part of the commit.

## EQOA-A3-011 (seeded negative)

Change: `tests/unit/rag/vectorstore/test_frz_typ04_vectorstore_reflection_gate.py`. The gate body moved into `_assert_no_hasattr_dispatch(package_dir, repo_root)`, used by the real gate `test_vectorstore_package_has_no_hasattr_dispatch` and by the new `test_hasattr_gate_flags_a_seeded_hasattr_dispatch_in_a_fixture_package` (fixture package in `tmp_path` with a `hasattr(store, 'search_native')` dispatch; expects the gate's AssertionError naming file, scope and attribute, and the exact collector Counter).
- Green: file run, exit 0, 8 passed.
- Red control: the collector's `node.func.id == "hasattr"` changed to `"hasattr_disabled"` (uncommitted): exit 1, 1 failed (the new test, `DID NOT RAISE AssertionError`), 7 passed. The real-package gate stays green under that sabotage, which is the gap the seeded negative closes. Restored (`git grep hasattr_disabled` empty).

## ECS-S5-07 (importorskip)

Change: `tests/unit/llm_adapters/test_rw_runtime_timeout_enforced.py`, `_langchain_ollama_owned_chat` starts with `pytest.importorskip("langchain_core", reason="optional extra llm-langchain-ollama")` (replaces the comment "no skip"). Five cells use it: `...per_call_client_that_is_closed[langchain-ollama]` x2, `...deadline_clamped_timeout[langchain-ollama]`, `...shared_client[langchain-ollama]` x2.
- Module absent (project `uv run` environment, which has no langchain_core): exit 0, 52 passed, 13 skipped. Skips: 6 anthropic (pre-existing, line 229), 2 pre-existing langchain-ollama injected cells (line 707), and exactly 5 at line 479 (the new guard). Nothing else skips.
- Module present (existing interpreter `.venv-recovery`, langchain_core 1.2.7, `PYTHONPATH` = this worktree; nothing installed or removed): exit 0, 65 passed, 0 skipped. The guard hides no cell when the module is installed.
- Not done: "supersede the producer record by a lock-resolved uv run with the extras" (needs installing extras; forbidden here).

## ECS-S5-04, 05, 08, 11, 12 (revert-and-fail)

| Item | Fix reverted (uncommitted) | Test run | Red (exit 1) | Green after restore |
|---|---|---|---|---|
| 04 | `intergrax/applications/_shared/import_allowlist.py`: `if not allowlist.permits(path):` -> `if False:` | `tests/unit/applications/test_wb_import_allowlist.py` | 4 failed, 4 passed: nt_wb_18, 20, 21, 22 (refusal not raised) | exit 0, 8 passed |
| 05 | `intergrax/skills/execution_pinning_durability.py`: `is_durable is not True` -> `not is_durable` (truthy non-bool accepted) | `tests/unit/distributed/contracts/test_kv_durability_attestation.py`, `tests/unit/skills/test_skill_execution_pinning_durability_guard.py` | 1 failed, 24 passed: `test_strict_explicit_pinning_store_without_or_nonbool_is_durable_is_refused[pinning_store1]`, `DID NOT RAISE SkillResolutionError` | exit 0, 25 passed |
| 08 | `intergrax/applications/_shared/sandbox_wiring.py`: `if env_root:` -> `if True:` (explicit-root requirement dropped) | `tests/unit/applications/test_fc2_sandbox_composition_fail_closed.py` | 2 failed, 5 passed: `..._without_explicit_root_raises`, `test_strict_lab_side_effect_tools_require_explicit_root` (`DID NOT RAISE SandboxCompositionError`) | exit 0, 7 passed |
| 11 | `intergrax/applications/_shared/agent_resolution.py`: allowlist and `fail_closed` replaced by `None`/`False` at the `require_import_allowed` call | `tests/unit/applications/test_a4007_caller_import_refusal.py`, `tests/unit/applications/test_a4007_certification_import_refusal.py` | 9 failed, 7 passed (nt_a7c_01, 02, 04..08, and two certification refusals) | exit 0, 16 passed |
| 12 | `intergrax/llm_adapters/governance/quota.py`: malformed budget returns 0 (fail open) instead of `LLMQuotaConfigurationError` | `tests/unit/runtime/security/test_rw_supply_fail_open_set.py` | 4 failed, 6 passed: `test_sup_10a_malformed_quota_denies[ten, 1e3, ' ', 12abc]` | exit 0, 10 passed |

Observation (item 05): `test_kv_durability_attestation.py` stayed green under the guard revert; the guard is covered by the skills durability file. No test stayed green for its item, so no test file of items 04..12 was changed.
Not examined: the other files of the recorded runs (items 04, 05, 08, 11, 12) and other fixes of the same tickets; each item has one control, as ordered.

## EQOA-A7-037 (skip register): left out

- `governance/merge_policy/protected_paths.yaml` has no entry covering `tests/qualification/ebh_7/_ebh7_skip_disposition_register.py`, so it is not elevated.
- The documentation mirror `docs/project/maintainers/qualification/ebh_7_p03_independent_replay/EBH_7_SKIP_DISPOSITION_REGISTER.md` is rendered from the register and checked by `test_register_document_matches_renderer`; it lies outside the write scope. Per the order the whole point is left out: no register, mirror or coverage-test change.
- Disposition of the sites (DW2_A7-037_SKIP_COMPARISON.md): all 4 EBH-7 sites (W6 `:27`, `:29`, W7 `:25`, W9 `:26`) are already covered by the register's 9 records, so there is nothing EBH-7 to add besides the owner field. The 162 real sites outside EBH-7 stay out of this register: its docstring scopes it to the nine skips of GHA L3 run `41231430749`; their proposed entries stay UNDECIDED (owner decision) in `DW2_A7-037_SKIP_SITES.jsonl`.
- Follow-up for the orchestrator: widen the scope to the mirror, then add the owner field and extend `test_register_covers_every_routed_skip_path_in_gate_sources`.

## Not verified

No lock-resolved run with the extras; no `igx_goal test-claim`/`test-record` was recorded; no broad directories run.

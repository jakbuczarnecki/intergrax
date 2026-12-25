# AFS-W7-05-P209: independent read of the `REVALIDATION_COMMIT` move (131214eb21 to 52e9ce5ed3)

Source: report of an independent read-only auditor sub-agent (implemented none of the package), 2026-12-25, transcribed by the orchestrator from the auditor's hand-back. The auditor read code, git history and CI logs and ran no tests.

## 1. Diff size

`git diff 131214eb216661fbb7726a9fd9be3d1b7a4d2b83 52e9ce5ed38fd40415aabd8b69a1ab91a845a71c -- intergrax/runtime/execution`: 5 files, 10 hunks (12 insertions, 20 deletions), produced by commits `088c969ddf` and `8d5b8a6c83`. `intergrax/runtime/execution` is unchanged between `52e9ce5ed3` and `4b391807e5`.

## 2. Classification (paths under `intergrax/runtime/execution/`, new-side lines)

| Class | Files | Hunks | Where |
|---|---|---|---|
| (a) formatting only | 1 | 2 | `agentic.py` ~28 (`...` moved onto the signature line) and ~54 (`raise` joined to one line, same text) |
| (b) re-export or alias removal, and the matching import change | 5 | 8 | below |
| (c) behaviour change | 0 | 0 | none |

Class (b):
- `agent_runtime_context_materializer.py` ~9: `RuntimeRequest` now imported from `execution.agent_runtime_io` (plus one `...` reformat).
- `agentic.py` ~14: the same import change, plus a reorder of two imported names.
- `continuation/durability_policy.py` ~20 and ~54: alias `DURABLE_CONTINUATION_EXPLICIT_STORE_REQUIRED_MSG` and its `__all__` entry removed; validator and both messages untouched.
- `host_runtime_config.py` ~52 and ~69: `ModalityProfile` now from `contracts.modality_profile`.
- `lab_reference_agent_runtime.py` ~15 and ~27: the same for `ModalityProfile`, `MODALITY_PROFILE_EXTRA_KEY`, `lab_default_modality_profile`.

Same objects after the import change: at `131214eb21` both old modules were pure `from <canonical> import ...` re-exports; the two canonical modules are byte-identical between `131214eb21` and `4b391807e5`; the `nexus` and `nexus/responses` `__init__.py` files are empty, so no import side effect is lost. Control flow, state, persistence, error handling and call signatures are unchanged.

## 3. Remaining callers at `4b391807e5` (`intergrax`, `agents`, `applications`, `tests`)

- `DURABLE_CONTINUATION_EXPLICIT_STORE_REQUIRED_MSG`: only the negative assertion at `tests/unit/architecture/test_rw_debt03_removed_compatibility_surfaces.py:95`.
- `runtime.modality.modality_profile` (module deleted): only the negative assertion at line 39 of the same file; older documents and JSON inventories still mention the path.
- `nexus.responses.response_schema`: the module exists again (restored by `52e9ce5ed3`); no importer found in the four trees.

## 4. Certification document, drift review, precedent

The certification claims a single execution owner, zero bypass counters and a set of plane guarantees; no hunk touches these. Statements of the drift review that match: eleven non-merge commits since `df28b1895`; empty `git show --cc` output for the merges; the full run at `0b69f4b888` red on the drift gate (run 51759239476); "same objects under their defining modules", the rest formatting; the alias mentioned only in the removal assertion.

Inaccurate or misleading:
- Row 198, "restored later as a re-export for non-execution callers": there are no such callers; the commit message of `52e9ce5ed3` gives the reason as surfaces "whose removal changed pinned sources". No effect on the execution core.
- Row 198, tests column: two of the three listed tests are outside the CI gate selection (`tests/unit/runtime/execution/test_strategy_execution_router.py`, `tests/unit/runtime/modality/test_modality_profile.py` carry no `gate` marker). The review says the tests were not rerun: a weak evidence pointer, not a false claim.
- Outside the drift review: the certification document's "Update (AFS-W2-08-P45)" note still says the gate measures from `df28b1895`; already stale before this commit.

Precedent `e1d9dc0318`: same mechanism, different kind of move (it absorbed real behaviour changes); it supports the procedure but is not evidence that this move is harmless. This move stands on its own diff. The earlier move was not audited here.

## 5. Tests and the CI run

No class (c) hunks, so no behaviour tests are required. Run 51765087959 (`workflow_dispatch`, full, at exactly `4b391807e5`) succeeded; its `runtime` shard ran `tests/unit/runtime` with `-m "gate and not no_ci"` (8111 passed, 3 skipped). Selection inferred from paths and markers: selected in `runtime`: `tests/unit/runtime/execution/test_agent_executor.py`, `test_gr10_r12_r2_worker_continuation_durability_mode.py`, `test_gr10_r12_orchestration_continuation_architecture_gates.py`, the EE-final certification test; selected in `governance-quality`: `test_rw_debt03_removed_compatibility_surfaces.py`.

## 6. The reviewer's objection

Fair as a process point: the gate can be reset by the party that caused the drift. For this move the complete diff between the two pins shows no behaviour change, so the result does not depend on the implementer's evidence. The verdict covers only `131214eb21..52e9ce5ed3`, not earlier pin moves. Row 198 wording should be corrected; that does not block the move.

VERDICT: PASS

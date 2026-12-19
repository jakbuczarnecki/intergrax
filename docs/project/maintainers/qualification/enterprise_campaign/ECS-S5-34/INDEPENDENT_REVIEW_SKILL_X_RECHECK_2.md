# SKILL-X - independent re-review 2 (ECS-S5-34)

| Field | Value |
| --- | --- |
| **Reviewed revision** | `91a3b0bad36b7a6f447063d165788cf335e8cca4` (`origin/development`, includes PR #1617, fetched before the review) |
| **Previous reports** | [`INDEPENDENT_REVIEW_SKILL_X.md`](INDEPENDENT_REVIEW_SKILL_X.md) and [`INDEPENDENT_REVIEW_SKILL_X_RECHECK.md`](INDEPENDENT_REVIEW_SKILL_X_RECHECK.md) (both `NOT ACCEPTED`); not edited |
| **Reviewer** | Claude Code sub-agent session (model `claude-sonnet-5-5`), started by an orchestrator session; implemented nothing under review and edited no product code |
| **Review date** | 2026-12-11 |
| **Verdict** | **`ACCEPTED`** with the residuals of section 4 |

The verdict concerns the reviewed revision only. It changes no qualification status, acceptance criterion or earlier decision record.

**Limits of independence.** The reviewer is an AI session of the same vendor as other campaign sessions, uses the same Git account, and read both previous reports. It is not a person or an external organisation.

## 1. Findings of the first re-check

| Id | Result | Evidence |
| --- | --- | --- |
| N1 (HIGH) | **Closed** | `applications/research_application/host/skill_wiring.py` now builds `SkillProfile(enabled=[...])` without `enabled_bundles`. `build_application_skill_wiring` on the shipped research environment registers exactly `["research.literature_scan"]` and capability validation passes (`test_n1_...`). `factory.py` still takes the union (docstring only changed), so the original D2 case (`enabled` does not hide `enabled_bundles`) is intact; the D2 test in `test_skill_x_independent_review_defects.py` still passes. No other non-test host sets both `enabled` and `enabled_bundles` (searched `applications/`, `intergrax/`, `agents/`). The Legal composition test dropped its `enabled_bundles=["legal"]` so that it selects one skill, consistent with the same semantics. |
| D3 (MEDIUM) | **Closed** | `run_bounded_tool_loop_async` now composes pinned instructions through Context Engineering also for `max_iterations == 1`, and fails closed (`ContextEngineRequiredForIterativeToolLoopError`) without an engine. The new test runs the real `run_tools_context` with shipped lab skills and prompts, asserts `max_tool_iterations == 1`, one `plan_tools` call, and that every `prompt_instruction_ids` text of every lab skill is in the planner input. `run_bounded_tool_loop_async` has one production caller (`plan_context_invocation.py`), so no other single-pass entry bypasses the composition. |
| N2 (MEDIUM) | **Closed** | `prompts/skills/` holds one definition (`1.yaml` plus `stable.yaml`) for each of the 153 shipped skills. `test_n2_...` binds each of the 153 skills alone with a pinning store and the real `YamlPromptRegistry` over `prompts/`; none fails and pinned instructions are present where ids are declared. The prompt texts are short generic descriptions of the skill and its tools (for example `code.runner`); they are valid for binding, not tuned instructions. Prompt governance and registry unit tests pass. |
| R6 (record) | **Closed for N1, D3, N2, O1; wording residual** | The "Current-state note" in `SKILL_X_PARENT_FORMAL_CLOSURE_RECONCILIATION.md` now names N1, D3, N2, the O1 limitation and `EX-D1-06`, and says the fixes await re-check. See residual R7. |

## 2. Regression and gate check

- D1, D2, D4, D5, D6: the 20 inventory files plus `test_skill_x_independent_review_defects.py` pass unchanged (section 5). PR #1617 changes no test of those files and adds no skip, xfail or marker; its only edited existing test is the Legal line above.
- Changes outside the intended set: none. PR #1617 touches the Legal test, the research host wiring, `tool_loop.py`, the `factory.py` docstring, the closure note and the prompt files. The 89 new `1.yaml` files in that PR are on top of already present definitions; the N2 test proves the union is complete.
- No gate was weakened: the new test file is marked `unit` and `gate`, and assertions are exact (`== ["research.literature_scan"]`, `unbound == []`, `missing == []`).

## 3. Previous residuals (state at this revision)

| Id | State | Evidence |
| --- | --- | --- |
| D7 | **Unchanged**: availability corrected, durability open | Operation ids of the lifecycle service stay in memory. |
| D8 | **Unchanged**, recorded exception `EX-D1-06` | `SkillHostLifecycleService` is constructed only under `testing_support/`. |
| D9 | **Unchanged**: mechanism present, not wired | The optional evidence sink defaults to `None`; no host sets it. |
| O1 | **Documented** | Limitation stated in the closure note. |

The judgements of the first re-check (section 4 there) still apply: D7, D8 and D9 are acceptable only while no production host composes the lifecycle verbs, and no claim of operational skill lifecycle governance is supported.

## 4. Residuals of this acceptance (none blocks)

1. **R7 (LOW, record).** The closure note still says "D1-D7 and D9 were corrected". D7 durability and D9 default wiring are not corrected (section 3). Reword to "D7 availability and the D9 mechanism".
2. **R8 (LOW, exception condition).** The residual register condition for `EX-D1-06` asks for a `NOT_COMPOSED` mark. None exists in `intergrax/skills/`. Unchanged from the first re-check.
3. **D7 durability, D8, D9 wiring** as in section 3: must be closed before any host wires the lifecycle verbs.
4. **O1:** catalog skills and installed bound skills cannot be pinned in one pack (fail closed).
5. **Prompt quality:** the 153 instruction texts are generic; operators needing specific instructions must replace them.
6. **Not runnable locally:** `qdrant-client` is not installed. `test_default_research_environment_composes_successfully` and three tests in `test_legal_retention_composition.py` fail here with `ModuleNotFoundError: qdrant_client` only; they are `no_ci`. They are not claimed as PASS. As a substitute probe (session file `.tmp/session/rev2/probe_n1.py`, not committed) the research composition module was run with a stub `qdrant_client` module injected: 5 passed. That shows the skill wiring no longer blocks `wire_application_environment`; it is not a real vector backend run.

## 5. Commands and results

| Command (`uv run pytest -p no:xdist -q`) | Result |
| --- | --- |
| `tests/unit/skills/test_skill_x_recheck_defects.py` and `test_skill_x_independent_review_defects.py`, the batch A-E, architecture gates, pin restart, pinning guards, version pinning, execution binding, tool requirements, resolver, requires-skills, registry factory and marketplace isolation files, `tests/qualification/pdc_x/d1/test_d1_skill_lifecycle.py` (one run, 20 files) | 232 passed |
| `tests/unit/runtime/nexus/context/test_iterative_tool_context_assembly_recorder.py`, `tests/unit/runtime/nexus/tools/test_tool_selection_{registry,strategy,telemetry}.py`, `test_plan_context_invocation_failure.py`, plus the two application composition files | 28 passed, 4 failed (all four `qdrant_client` missing, section 4 item 6) |
| `tests/unit/prompts/test_prompt_governance_meta.py`, `test_prompt_registry_resolver.py`, `inventory/` | 6 passed |
| Research composition with stubbed `qdrant_client` (probe) | 5 passed (not a real backend) |

No broad suite or qualification run was executed.

## 6. Reasons for the verdict

N1, D3 and N2 are corrected in code and covered by tests through the real entry points (host wiring, `run_tools_context` at the default iteration budget, binding against the shipped prompt catalog). No regression of D1-D9 and no weakened gate was found. The open items are the recorded, scope-limited exceptions and two low record or condition residuals.

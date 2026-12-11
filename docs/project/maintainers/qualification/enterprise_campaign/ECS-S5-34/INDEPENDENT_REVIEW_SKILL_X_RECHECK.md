# SKILL-X - independent re-review (ECS-S5-34)

| Field | Value |
| --- | --- |
| **Reviewed revision** | `3bf1fa0afbf851b01d4baebd7b70cc3dd3af59c6` (merge of PR #1608) |
| **Previous report** | [`INDEPENDENT_REVIEW_SKILL_X.md`](INDEPENDENT_REVIEW_SKILL_X.md) (`NOT ACCEPTED`: D1-D9, R1-R5); not edited |
| **Reviewer** | Claude Code sub-agent session (model `claude-sonnet-5-5`), started by an orchestrator session; implemented nothing under review |
| **Review date** | 2026-12-11 |
| **Verdict** | **`NOT ACCEPTED`** |

The verdict concerns the reviewed revision only. It changes no qualification status, acceptance criterion or earlier decision record.

**Limits of independence.** The reviewer is an AI session of the same vendor as other campaign sessions, uses the same Git account, and read the previous report. It is not a person or an external organisation.

## 1. Verdict reasons

1. The D2 correction introduced a regression: the research application host no longer wires (N1, HIGH).
2. D3 is not corrected under the default tool iteration budget, which is the budget every host in the repository uses (MEDIUM).
3. Under skill-pack selection with pinning, no shipped catalog skill can be bound with the shipped prompt catalog (N2, MEDIUM, present before PR #1608).

## 2. Previous defects

Each row was checked by reading the code and by a reviewer-written probe (session files, not committed).

| Id | Result | Evidence |
| --- | --- | --- |
| D1 | **Corrected** | On both the recovery and non-recovery path: changed package digest, changed policy fragment, both together, missing host policy bundle and a substituted manifest of an unbound skill are all rejected; the untouched case is accepted. A changed digest through `explicit_binding` is rejected. |
| D2 | **Original symptom corrected; correction rejected** | `enabled` no longer hides `enabled_bundles`, but the union breaks a shipped host. See N1. |
| D3 | **Not corrected by default** | See section 3. |
| D4 | **Corrected** (fail closed) | Bound plus unbound pack: `no runtime binding metadata`. Substituted unbound manifest is rejected on resume. See O1. |
| D5 | **Corrected** | Empty and blank `tenant_id` with a pinning store are rejected. |
| D6 | **Corrected** | `enable_installed_skill` blocks while the host lock is held. |
| D7 | **Availability corrected; durability open** | A reader thread sees release 1.0.0 during an upgrade; a failed upgrade leaves it. Operation ids stay in memory: after a new service instance, replaying an applied upgrade returns `rejected` (same instance: `noop`). See section 4. |
| D8 | **Open**, recorded exception `EX-D1-06` | `SkillHostLifecycleService` is constructed only in `testing_support`. |
| D9 | **Mechanism present; not wired** | Optional evidence sink records before the change and a failing sink blocks it (covered by the passing defect tests). The default is `None`, which records nothing; no host sets it. |
| R1-R4 | **Corrected** | Header disposition, acceptance basis, currency correction and log notes are in place; the linked audit, log and signing files are tracked. |
| R5 | **Acknowledged** | The record now states that Waves A, B and C have no batch evidence document. |

## 3. Remaining defects

### N1 - HIGH - research host fails to wire (introduced by PR #1608)

`applications/research_application/host/skill_wiring.py` sets `enabled_bundles=["research"]` together with `enabled=["research.literature_scan"]` and documents "register the research bundle but enable only explicitly selected skills". `intergrax/skills/registry/factory.py` now takes the union, so the host registers and enables all seven research skills instead of one. Their tools are not all in the host tool profile.

| Check | Reviewed revision | Same code with the pre-PR `factory.py` swapped in memory |
| --- | --- | --- |
| Skills registered for the research profile | 7 | 1 |
| `wire_application_environment` (only the vector backend stubbed) | `RequiredCapabilityDependencyUnavailableError` | succeeds |
| `applications/research_application/tests/host/test_research_capability_composition.py` | 3 failed, 2 passed | 1 failed, 4 passed |

The one failure common to both columns is local: `qdrant-client` is not installed. The test module is marked `no_ci`, so GitHub CI does not run it. Skill enablement also widens beyond the host's explicit selection.

### D3 - MEDIUM - pinned instructions reach the planner only when `max_tool_iterations > 1`

Real `run_tools_context` with pinning, a context engine, a prompt registry and a recording planner (only the tool registry lookup stubbed):

| `max_tool_iterations` | Planner call | Instruction text present |
| --- | --- | --- |
| 1 (default) | `plan_tools` | **no** |
| 3 | `plan_native_round` | yes |

`run_bounded_tool_loop_async` (`intergrax/runtime/nexus/tools/tool_loop.py`) uses Context Engine composition only above one iteration; the single-pass path takes its input from `resolve_tool_planner_input`, which does not include the instructions. `max_tool_iterations` defaults to 1 (`intergrax/runtime/execution/host_runtime_config.py`) and no code in `intergrax/`, `applications/` or `agents/` sets it. The instructions are written to `state.request.metadata`, and the run continues without error. The D3 test in PR #1608 calls the context assembly directly and does not exercise the tool step.

### N2 - MEDIUM - shipped skills cannot be bound with the shipped prompt catalog

All 153 shipped catalog skills declare `prompt_instruction_ids`. Binding each one alone, with a pinning store and `resolve_prompt_registry(PromptProfile())`, raises `unknown prompt instruction for skill bind` 153 times out of 153: `prompts/` defines none of those ids. Host wiring creates a pinning store by default, and shipped presets declare `skill_pack` selection (`presets.py`, `bundles.py` under `intergrax/applications/contracts/environment_profile/`). It fails closed. A host with its own prompt catalog could supply the ids. The pin code was not changed by PR #1608; the previous review did not report this.

### D7 residual, D8, D9 - see section 4

### O1 - observation - catalog and installed skills cannot be pinned together

Shipped catalog skills register without runtime binding metadata. A pack with a catalog bundle (`rag`) and one installed bound skill is now rejected at bind. This is the intended fail-closed answer to D4, but it limits composition and is not stated as a limitation in the SKILL-X records.

### Record defect R6

The "Current-state note" in the parent closure reconciliation says D1-D7 and D9 are corrected. For D3 that is not true under the default configuration, and the note does not cover N1.

## 4. Explicit judgements

- **D3 limited to skill-pack tool selection with pinning.** Acceptable as a stated scope limit: instructions are pinned only there. Not acceptable as it stands, because within that scope the default iteration budget does not compose them.
- **D7 idempotency in memory.** Acceptable only while no production host composes the service: a replay after restart is not applied twice. It must be durable before any host wires the lifecycle verbs.
- **D8 and D9 without production host wiring.** Acceptable only as the recorded exception `EX-D1-06`, which the residual register still lists as `Open` with the condition of a fail-closed non-composition gate and a `NOT_COMPOSED` mark. No `NOT_COMPOSED` mark was found in `intergrax/skills/`. No claim of operational skill lifecycle governance is supported.

## 5. Commands and results

| Command (`uv run pytest -p no:xdist -q`) | Result at the reviewed revision |
| --- | --- |
| 18 SKILL-X inventory files of the previous report, plus `tests/unit/skills/test_skill_x_independent_review_defects.py` | 229 passed |
| `test_iterative_tool_context_assembly_recorder.py`, `test_tool_selection_registry.py`, `test_tool_selection_strategy.py`, `test_tool_selection_telemetry.py`, `test_plan_context_invocation_failure.py` (under `tests/unit/runtime/nexus/`) | 20 passed |
| `applications/research_application/tests/host/test_research_capability_composition.py` | **3 failed**, 2 passed |

The passing inventory does not cover N1, N2 or the default-budget path of D3. No broad suite or qualification run was executed.

## 6. What acceptance needs

1. N1: decide the meaning of `enabled` combined with `enabled_bundles` so the research host keeps its explicit selection and the original D2 case still holds; run the research composition tests.
2. D3: compose the pinned instructions on the single-pass path, or fail closed there, with a test through `run_tools_context`.
3. N2: ship the prompt definitions, remove the unresolvable ids, or record the limitation as a decision.
4. Correct the current-state note (R6).

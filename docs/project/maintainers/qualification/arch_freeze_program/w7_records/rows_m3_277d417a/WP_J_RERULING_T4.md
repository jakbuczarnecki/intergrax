# WP-J re-ruling addendum at T4 `277d417a70050850833c078bab1818be92d36145`

Recorded from the independent row auditor's reply (item id in the title).

Item: AFS-W7-05-P313. It re-rules `w7_records/rows_m3_ef79ae44/WP_J_ROW_VERDICTS.md`. The audit was read-only. Abbreviations: `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `GUIDE` = `docs/project/technical/guides`.

## 1. Re-ruled rows

| Row | T4 verdict | Severity | Closing action |
|---|---|---|---|
| FRZ-DOC-01 | **FAIL** | LOW | Remove `interaction_surface` as a current integration category (section 2.2) |
| FRZ-DOC-02 | **PASS** (one remark) | - | none beyond DOC-01 |
| FRZ-DOC-04 | **PASS** | - | none |
| FRZ-PLG-08 | **RESIDUAL** (UPGRADE part only) | - | State a reopen condition (section 5) |
| FRZ-DOC-06 | **EXCLUDED (X-1)** | - | none |
| FRZ-PLG-02 | **N/A WITH EVIDENCE (X-3)** | - | none |

## 2. FRZ-DOC-01: FAIL

### 2.1 The eight M3 facts are all repaired

I searched the canonical document set at T4.

| # | M3 fact | T4 result |
|---|---|---|
| 1 | `profile.resolve(...)` | No hits. `resolve_from_profile(profile, category, *, config=None)` exists (`intergrax/integrations/registry/factory.py:167`); see `ARCH/INTEGRATIONS.md:875-878` |
| 2 | `profile.create_adapter(...)` | No hits. `ARCH/LLM_ADAPTERS.md:848` calls `create_adapter(profile, secrets=...)`, which matches the exported signature |
| 3 | `build_contract_registry()` | `ARCH/INTEGRATIONS.md:795` names `build_contract_registry_snapshot()` (`intergrax/runtime/integrations/registry_v2.py:346`) |
| 4 | `execute_next_step` | No hits. `advance_step` exists (`intergrax/agents/authoring/step_loop.py:34`) |
| 5 | `context_engineering.py` | No hits. `intergrax/context/quality.py` exists |
| 6 | `graph_spec_to_plan` (bare) | No hits. `application_graph_spec_to_nexus_plan` exists (`intergrax/runtime/execution/application_graph_spec_to_plan.py:28`) |
| 7 | Integrations `catalog_manifests.py` | No hits |
| 8 | `TaskExecutionOptions.autonomy_level` | `SAT/RELIABILITY_FAILURE_AND_HITL_production_gates.md:24` uses `.governance.autonomy_level` (`intergrax/runtime/task/task_contract.py:91,96`) |

The possible residue at `SAT/LLM_ADAPTERS_routing_failover.md:253` is **not a defect**. `profile.create_adapter_with_failover()` refers to the module function at `intergrax/llm_adapters/registry/profile.py:47`, in a column that lists modules.

### 2.2 New finding from the symbol check: a removed category is shown as current

**Code at T4**
- `IntegrationCategory` (`intergrax/integrations/contracts/base.py:22`) has no `interaction_surface` member.
- The second category of `slack` and `teams` is `conversation_channel` (`intergrax/integrations/providers/layout.py:223-224`).
- Their manifests list `NOTIFICATION_CHANNEL` (`providers/notification_channel/{slack,teams}/manifest.py:13`).
- `intergrax/integrations/providers/interaction_surface/` does not exist.

**Canon agrees with the code at** `ARCH/INTEGRATIONS.md:727`: "Removed category: `interaction_surface` ... Do not recreate a generic `interaction_surface`."

**Canon contradicts it at**
- `SAT/INTEGRATIONS_provider_catalog.md:320` lists it in the category table.
- The same file, `:374`, gives a count of 5 and says `slack`, `teams` and `telegram` register it.
- The same file, `:573-574`, says "Also registered as `interaction_surface`".
- The same file, `:735`, `:759` and `:762`, gives it as the category of `lab_json`, `slack` and `teams`.
- `GUIDE/AGENT_CREATION_GUIDE.md:1039`. PR 2350 removed two other mentions from this guide, but not this one.
- `GUIDE/HARNESS_ENVIRONMENT.md:93`.
- `SAT/LLM_ADAPTERS_providers_catalog.md:42` names `interaction_surface/ollama` as a current health probe.

The note at catalog `:605` marks only the `lab_json` and `slash_command` directory layout and `USAGE.md` rows as design history. It does not retire the category. These are not ADR entries, so OD-AF-82 point 11 does not apply.

The `create_slack_interaction_surface` and `create_teams_interaction_surface` functions do exist. The defect is the category claim, not those function names.

**Correction to my earlier verdicts:** this defect was already present at M3 (the catalog is stale in the same way at `ef79ae447d`), and I did not report it.

**Remark, not counted:** the catalog's per-category counts are behind the code (202 slugs in `SLUG_CATEGORY`). The file header dates its 194 figure to 2026-06-23.

## 3. FRZ-DOC-02: PASS

- I read the canonical diff `ef79ae447d..277d417a70`. It introduces no second semantic authority.
- **Scenario Factory:** the new OD-SFX-22 wording is consistent between `docs/project/capabilities/architecture/SCENARIO_FACTORY.md:5,127,146` and `capabilities/plan/SCENARIO_FACTORY.md:18,43`.
- The older gating sentence at `INTEGRAX_INTELLIGENCE.md:927` is under "Proposed strategic dependency graph", and `:149` is marked HISTORICAL.
- The exception added at `ARCH/PLATFORM_PLUGINS.md:30` agrees with Q-RW-19.
- **Remark:** the `interaction_surface` contradiction in section 2.2 is also a disagreement between canonical documents. I count it as stale text under DOC-01, not as two authorities, because the catalog names `INTEGRATIONS.md` as its parent hub and the hub states the removal. If the coordinator reads DOC-02 as covering any factual contradiction between canonical documents, this row fails on the same lines.

## 4. FRZ-DOC-04: PASS

- Every `check_*.py` named in `GUIDE/AGENT_CREATION_GUIDE.md`, and across the canonical set, resolves to a tracked file at T4. The absent boundary-gate script is not named.
- I confirmed two CI runs at exactly T4 as successful: 51983167658 (manifest drift) and 51983167884 (boundary gates).

## 5. FRZ-PLG-08: RESIDUAL (UPGRADE part only)

- `ARCH/PLATFORM_PLUGINS.md:30` records the DP-30 exception. It states that UPGRADE stays raised until built, is neither PASS nor N/A, and that NT-ROW-160 is not evidence for it.
- Q-RW-19 (`ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:58`) requires the exception "with a reopen condition" in the freeze documents. `RW_PLAN_v21.md:997` repeats this as audit condition 3.
- **In my judgement the condition is not sufficient.** "Stays raised until built" says when the gap ends. It names no event that reopens the exception or triggers a new assessment. I found no other reopen condition for UPGRADE in `PLATFORM_PLUGINS.md`.
- **Proposed closing sentence:** "Reopen when a plugin UPGRADE operation is added or composed on a supported product path; the UPGRADE part then needs its own evidence."
- Adding that sentence satisfies the recording condition. It does not turn the UPGRADE part into PASS or N/A.
- The reversible and scoped part carries from the M3 verdict.

## 6. Restated rows

- **FRZ-DOC-06: EXCLUDED (X-1).** It relies on OD-AF-35 O9, OD-AF-64 point 8 and OD-AF-82 point 2. The specification text is to be corrected after CLOSED (DF-236).
- **FRZ-PLG-02: N/A WITH EVIDENCE (X-3).** It relies on OD-AF-82 point 6. Evidence at T4:
  - `qualification/platform_domain_completeness/operator_decisions/OD-PDC-SCOPE-03.md` exists.
  - `PDC_EXCEPTION_REGISTER.md:26` holds EX-G-03.
  - There is no `class LLMProviderRegistration` under `intergrax/`.

## 7. Carried rows

I agree with the audit's equivalence basis for the other 13 rows: DOC-03, DOC-05, OWN-01 to OWN-05, PLG-01 and PLG-03 to PLG-07. Their M3 PASS verdicts stand. For DOC-05, the cited `AGENT_CONTRACTS_AND_ASSEMBLY.md:207-220` is untouched; the only changes in that file are at lines 724, 752 and 801.

**T4 totals for the 19 rows:** PASS 15, FAIL 1, RESIDUAL 1, EXCLUDED 1, N/A WITH EVIDENCE 1, NOT DETERMINABLE 0.

## 8. Not verified

- The repaired code examples were not run end to end. I checked that the symbols and signatures exist.
- The symbol check was my own one-off script. The repository still has no documented-symbol gate, and the T3 to T4 change added none.
- The check is not exhaustive. I did not review its 428 unknown snake_case tokens or re-triage its 164 unresolved path mentions at T4. I read only a sample of the removed-definition and class-member candidates. DF-228 stays open.
- I ran no tests at T4. Carried rows rest on the M3 runs and on the carry-forward audit.
- Of the CI runs that audit cites, I checked only the two named in section 4.
- Whether `upgrade_agent` (`intergrax/agent_distribution/admin_service.py:938`) bears on the "UPGRADE capability is absent" wording was not re-judged.

DONE: WP-J re-ruled at T4 277d417a70: PASS 15 / FAIL 1 (DOC-01, `interaction_surface` residue) / RESIDUAL 1 (PLG-08) / EXCLUDED 1 / N/A WITH EVIDENCE 1 / NOT DETERMINABLE 0

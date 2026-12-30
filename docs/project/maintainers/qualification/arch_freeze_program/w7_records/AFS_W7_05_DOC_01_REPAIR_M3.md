# AFS-W7-05 DOC-01 repair record

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-05).

Written by the AFS-W7-05-P437 recorder on 2026-12-30. It rules on nothing and changes no checklist status. **The documents at M3 `af686cd497310f2133eae49caac86428a2a77546` remain as they were**; the edits below are made after M3, on branch `afs-w7-05-third-rulings-m3`.

Defect: DF-240 (four documents) and DF-293 (a fifth), see [third row ruling](AFS_W7_05_THIRD_ROW_RULINGS_M3.md) and [OD-AF-85 row application](AFS_W7_05_OD_AF_85_ROW_APPLICATION.md), FRZ-DOC-01.

## Source of truth (read at M3; non-docs tree of the branch base `325a485923` is identical)

| Source | What it shows |
| --- | --- |
| `intergrax/integrations/contracts/base.py:22` | `IntegrationCategory` has no `interaction_surface` member; it has `CONVERSATION_CHANNEL` and `MODEL_SERVING_RUNTIME` |
| `intergrax/integrations/providers/layout.py` (`SLUG_CATEGORY`, `SECONDARY_PROVIDER_CATEGORIES` `:222-228`) | slack, teams, mailgun, telegram are `notification_channel`; ollama is `model_serving_runtime`; slack, teams, discord, telegram also register `conversation_channel` |
| `intergrax/integrations/registry/harness_lab_stack.py` | the lab stable slugs do not include `lab_json` |
| `tests/unit/integrations/providers/test_interaction_surface_taxonomy_removal.py` | `lab_json` and `slash_command` are not catalog slugs |
| `docs/project/architecture/INTEGRATIONS.md:727` | "Removed category: `interaction_surface`" |

`intergrax/integrations/contracts/interaction_surface.py` and the `create_*_interaction_surface()` factories still exist: they name an adapter protocol and adapters, not an integration category.

## Before and after (`before` line numbers at M3, `after` on this branch)

| Document and line | Before | After |
| --- | --- | --- |
| `architecture/satellites/INTEGRATIONS_provider_catalog.md` :48 -> :50 | `lab_json` with category `interaction_surface` in the lab stable table | row removed; sentence: `lab_json` is a runtime interaction adapter, not a catalog slug or category |
| same :161 -> :162 | directory `interaction_surface/` | `conversation_channel/` |
| same :320 -> :321 | category row `interaction_surface` | category row `conversation_channel` (`ConversationChannelBackend`) |
| same :373-374 -> :374-376 | `notification_channel` 12; row `interaction_surface` | `notification_channel` 13 with `mailgun`; rows `conversation_channel` and `model_serving_runtime` |
| same :573-574 -> :575-576 | slack and teams also registered as `interaction_surface` | also registered as `conversation_channel` |
| same :589-605 -> :591-605 | `interaction_surface` presented as a category with a catalog table | "Inbound interaction adapters (not an integration category)"; adapter table |
| same :735, :759, :762 -> :-, :758, :761 | per-slug rows with `interaction_surface` | `lab_json` row removed; slack and teams `notification_channel, conversation_channel` |
| `technical/guides/AGENT_CREATION_GUIDE.md` :1039 | `lab_json, slack, teams` as `interaction_surface` | `slack, teams` as `conversation_channel`, with the `lab_json` note |
| `technical/guides/HARNESS_ENVIRONMENT.md` :90, :93 -> :90, :95-96 | `notification + interaction`; `lab_json` row | `notification_channel + conversation_channel`; row removed; sentence on the `lab_json` adapter |
| `architecture/satellites/LLM_ADAPTERS_providers_catalog.md` :42 | `interaction_surface/ollama` | `model_serving_runtime/ollama` |
| `architecture/satellites/PLATFORM_FOUNDATION_extended_depth.md` :106 | contract row `interaction_surface` | contract row `conversation_channel` |
| same :153, :154, :157 | slack and teams include `interaction_surface`; `lab_json` category `interaction_surface` | `notification_channel + conversation_channel`; `lab_json`: none (runtime interaction adapter) |

All paths are under `docs/project/`. `docs/project/architecture/INTEGRATIONS.md` (named in the OD-AF-85 input list) is not edited: it already states the removal. Stale provider counts outside this defect are not changed.

## Remaining occurrences

Command: `git grep -n -i "interaction_surface\|interaction surface\|InteractionSurface" -- docs`. No remaining hit presents `interaction_surface` as a current integration category.

| Hits | Why they stay |
| --- | --- |
| `docs/audit_results/**`; `docs/project/maintainers/plans/**` | audit and implementation history; `plans/PROVIDER_CATEGORY_CONTRACTS.md:89` states that the category was replaced |
| `INTEGRATIONS_provider_catalog.md:776`, `:822` | history: the Phase M.9 entry and the closed gap analysis table |
| `INTEGRATIONS_provider_catalog.md:595-598` | adapter and factory names in the "not an integration category" table |
| `INTEGRATIONS_provider_catalog.md:1082`; `INTEGRATIONS.md:966`; `TIER3_APPLICATION_ENVIRONMENT.md:217,368` and its extended depth `:171,341`; `APPLICATION_HOSTING_extended_depth.md:180,863,903,926`; `PLATFORM_FOUNDATION_extended_depth.md:1195`; `PLATFORM_FOUNDATION_production_gates.md:126`; `overview/ROADMAP.md:98,126` | the English phrase "interaction surface(s)" for entry points, not a category |
| `CONVERSATION_CHANNEL_CONTRACT.md:173`; `INTEGRATIONS.md:727`; `OLLAMA_PROVIDER_CLASSIFICATION.md:8,34` | state the removal or reclassification |
| `PLATFORM_CONFIGURATION.md:83,814-834` | the environment variable name `INTERGRAX_INTERACTION_SURFACE` |
| qualification records, JSON evidence, adversarial scripts | dated evidence and records of this defect (DF-240, OD-AF-85, W7 records, IIAC and EVOL-X artifacts) |

## Appended 2026-12-30: one remaining catalog row (AFS-W7-05-P439)

Appended by the P439 recorder. It rules on nothing and changes no checklist status. The text above is unchanged.

**Correction of the classification above.** The "Remaining occurrences" table classified `INTEGRATIONS_provider_catalog.md:822` as history ("the closed gap analysis table"). That was wrong. The legend of the table (`:808`) is present tense ("**Done** means the slug is registered in the catalog"), so the row stated that `slash_command` is a registered catalog slug with category `interaction_surface`. That contradicts `tests/unit/integrations/providers/test_interaction_surface_taxonomy_removal.py` and the adapter note at `:591-605` of the same document. The fourth ruling ([record](AFS_W7_05_FOURTH_ROW_RULINGS_M3.md)) identified it. The `:776` hit (Phase M.9 entry) is not touched.

| Document and line | Before | After |
| --- | --- | --- |
| `docs/project/architecture/satellites/INTEGRATIONS_provider_catalog.md:822` | `**Future**`, `slash_command`, category `interaction_surface`, status `**Done** (M.9)`, "Generic slash intake" | `**Future**`, `slash_command`, category "none (runtime interaction adapter)", status `**Superseded** (M.9)`, "Generic slash intake; not a catalog slug" with a pointer to the adapter table |

This edit is made after M3, on branch `afs-w7-05-fourth-rulings-m3`. The path is outside the post-M3 EBH-7 allowlist; see the I-2 facts in the fourth ruling record.

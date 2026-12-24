# AFS-W7-05-P89: correction of document contradictions (FRZ-DOC-01, FRZ-DOC-03, FRZ-DOC-04)

Producer record. It rates no row. Candidate: `9d91c8120c83b6de36e1d7f164f78e351ee97002`. At the branch
base `git diff --stat` against the candidate over `intergrax`, `agents`, `applications`, `scripts`,
`.github`, `docs/project/architecture` and the manifests folder was empty.

`MAN` = `docs/project/maintainers/qualification/arch_freeze_program/manifests`;
`GEN` = `scripts/maintenance/check_arch_freeze_manifest_drift.py`;
`PF` = `docs/project/architecture/PLATFORM_FOUNDATION.md`.

## Edits

| row | file and line | text before | text after | tree fact |
| --- | --- | --- | --- | --- |
| DOC-04, DOC-01 | `PF:89` | "Tier-boundary enforcement is **partial** - scanner roots are manually enumerated; full package→tier classification is tracked as open work (§6.1ax link)." | "Tier-boundary enforcement: `scripts/check_no_upward_application_imports.py` scans `agents/` and `intergrax/` recursively (except `tests` directories and the Tier-3 namespace `intergrax/applications/`) and `scripts/maintenance/check_closed_world_tier_gate.py` is the closed-world tier gate; certification stays with the FRZ-BND rows." | `scripts/check_no_upward_application_imports.py:13-18,65-66`; `scripts/maintenance/check_closed_world_tier_gate.py:25-41`; `PF:318,352` |
| DOC-01 | `MAN/README.md:3` | "generated from G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`" | "generated from G2 `ac333eac83a428f0db1f986fe63234cfb826320f`" | `MAN/FINAL_INDEX.json:3`; `docs/project/maintainers/qualification/ARCH_FREEZE_SHA_LADDER.md:26` |
| DOC-01 | `MAN/README.md:56` | "(generated from G2 `a07699795568a1778e1e7a49528eaccc4d3ee721`; ...)" | "(generated from G2 `ac333eac83a428f0db1f986fe63234cfb826320f`; ...)" | same as the line above |

## Commands

| command | exit |
| --- | --- |
| `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` (before and after the edits) | 0 |
| `uv run python scripts/check_no_upward_application_imports.py` | 0 |
| `uv run python scripts/maintenance/check_closed_world_tier_gate.py` | 0 |
| `uv run python scripts/maintenance/check_agent_registry_bypass.py` | 0 |
| `uv run python -c "from tests.qualification.ebh_7._ebh7_f10_canonical_inputs import executable_identity_violations as f; ...; print(h, f('9d91c8120c83b6de36e1d7f164f78e351ee97002', h))"` at content commit `ab5de6cbbd33616e87aa6b852b5f71ecfe4efecf` | 0, tuple `()` |

No test file reads an edited manifest (no JSON manifest was edited), so no pytest run was made.

## Left uncorrected

The text of the three JSON manifests below is produced by `GEN`; `check` compares each published
file with a regeneration from `HEAD` (`GEN:1053-1056`) and with the hashes in `FINAL_INDEX.json`
(`GEN:1051-1052`). A hand edit fails that check, and `GEN` and the other sources are outside the
allowed paths.

| row | place | what stays | source of the text | tree fact |
| --- | --- | --- | --- | --- |
| DOC-04 | `MAN/layer_manifest.json:13` and six R4 edges at lines 117-122 | R4 text forbids every `intergrax.integrations.*` import; six `intergrax.integrations.contracts` imports are listed as forbidden | rule text `GEN:400-410`; edge selection `GEN:322-339` has no contracts exemption | the gate accepts contracts leaves: `scripts/maintenance/check_agent_registry_bypass.py:13-14,21-30` |
| DOC-01 | `MAN/composition_manifest.json`, `non_composition_gate` entries | "PENDING ... not built here" and the dormant-item "PENDING" text | `GEN:524-527`, `GEN:544-547`; related generated sentences `GEN:855`, `GEN:940` | a closed-world gate exists: `scripts/gates/not_composed_closed_world.py`, run by `scripts/gates/check_not_composed_reachability.py:39-45`; test `tests/unit/architecture/test_afs_not_composed_closed_world.py:175`. Coverage of each entry was not verified here |
| DOC-03 | `MAN/ownership_manifest.json:14` | `intergrax/integrations/providers/external_work/*` (marked `exists_at_baseline: false`) | `GEN:704` builds the path from the `IntegrationCategory` member (`intergrax/integrations/contracts/base.py`) | no `external_work` directory under `intergrax/integrations/providers/` |
| DOC-03 | `MAN/ownership_manifest.json:66` | `intergrax/agents/persistence/*sqlite*` (marked `exists_at_baseline: false`) | `tests/qualification/ebh_5/_fixed_substrate_registry.py:40` | no file name under `intergrax/agents/persistence/` contains `sqlite` |
| DOC-03 | `MAN/ownership_manifest.json:69` | quoted "none exists; known ownership gaps ..." | `GEN:770-774,784-787` quotes `docs/project/maintainers/qualification/ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:589` | the manifest exists at `MAN/ownership_manifest.json` |

Also seen and not changed, because the item does not name them: `PF:334-335` (inside the dated audit
snapshot subsection) still says "Partial enforcement today" and "scanner roots are manually
maintained"; the dated note after `PF:324` and the citation-check line of
`AFS_W7_08_R6_SEMANTIC_OWNER_LIST.md:6` listed in section 6 of the WP-J verdict were not written.

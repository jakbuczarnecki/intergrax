# Preparation read at G2 f8085e40 (not a verdict)

Item AFS-W7-05-P142, work package J, independent row auditor. Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`.

Tree read: G2 `f8085e40f474460bf00fa8cc0357d539f4cecd53` (pinned by the delegate under OD-AF-51, not ratified by the Operator). Compared with candidate `9d91c8120c83b6de36e1d7f164f78e351ee97002`. No M3 candidate exists. Nothing here is a verdict; it counts for nothing until a verdict is stated at a pinned M3. No row status, register or manifest was changed.

Abbreviations: `ARCH` = `docs/project/architecture`, `SAT` = `ARCH/satellites`, `MAN` = `docs/project/maintainers/qualification/arch_freeze_program/manifests`.

## Result

| Row | Verdict at `9d91c812` | This read | Places read at G2 | Reason | To confirm at M3 |
|---|---|---|---|---|---|
| FRZ-DOC-01 | FAIL (LOW) | WOULD FAIL (MEDIUM) | `MAN/README.md:3,56`, `MAN/FINAL_INDEX.json`, `MAN/FINAL_SUMMARY.md`, `ARCH/CODE_CRAFT.md:298`, lines listed below | Findings F1 and F2 | - |
| FRZ-DOC-03 | FAIL (LOW) | WOULD FAIL (LOW) | `MAN/ownership_manifest.json`, `ARCH/CODE_CRAFT.md:290-297`, `ARCH/REASONING_AND_COGNITION.md:422`, `ARCH/RELIABILITY_FAILURE_AND_HITL.md:428`, R6 owner list | Finding F3; the earlier manifest finding is repaired | - |
| FRZ-DOC-04 | FAIL (MEDIUM) | WOULD PASS at this tree | `MAN/layer_manifest.json`, `scripts/maintenance/check_arch_freeze_manifest_drift.py`, `ARCH/PLATFORM_FOUNDATION.md:25,89,303`, tier gates | Rule R4 now carries the `intergrax.integrations.contracts` exemption of the gate, 0 forbidden edges; the stale enforcement bullet is corrected; a regeneration at G2 equals the published manifests except the baseline commit and tree | Drift check and tier gates at M3; product tree of M3 equal to G2; G2 pin ratified |

What is repaired at G2 from the earlier findings: `PLATFORM_FOUNDATION.md:89`; layer rule R4 and its six edges; `composition_manifest.json` entries now name the closed-world gate or state PENDING with the reason (3 PENDING: EX-L-04, EX-L-10, EX-L-14); `ownership_manifest.json` lines 14, 66, 69 (real surface or "none", quoted register text marked, quoted matrix sentence annotated).

## Findings

### F1. Manifest README names the wrong generation commit - cause key DOC01-STALE-TEXT

`MAN/README.md:3` and `:56` state that the published manifests are generated from G2 `ac333eac83a428f0db1f986fe63234cfb826320f`. `MAN/FINAL_INDEX.json` (`g2_commit`), the four manifests (`provenance.baseline_commit`) and `MAN/FINAL_SUMMARY.md` name `e1d9dc0318f0692d7b4168a1a2a43f21a637d561`. This is the same defect as my first finding on this line, after the manifests were generated again. Smallest closing action: correct the two SHAs in the README (no held path).

### F2. Canonical documents present retired Critic runtime symbols as the implementation - cause key DOC01-RETIRED-CRITIC

In `intergrax`, `agents` and `applications` no `.py` file contains `CriticOrchestrator`, `L0Gateway`, `CriticTraceEmitter`, `critic_gateway`, `CriticGraphHooks`, `verify_reflection_draft` or `CriticProfile`, and `intergrax/runtime/critic` does not exist. Documents that describe them as current:

- `ARCH/CODE_CRAFT.md:298` and `SAT/CODE_CRAFT_extended_depth.md:57`: "ECC uses `CriticOrchestrator` / L0Gateway". The code uses `iteration_cvl_verdict` of `intergrax/runtime/codecraft/cv_bridge.py` (imported at `orchestrator.py:18`).
- `SAT/NEXUS_EXECUTION_FLOW_extended_depth.md:569,570,572`: partial and final verify through `CriticOrchestrator`, `critic_wiring.py`, `CriticTraceEmitter`.
- `SAT/AGENT_CONTRACTS_AND_ASSEMBLY_extended_depth.md:583,589`: `CriticProfile`, `critic_gateway.verify_reflection_draft`, `CriticGraphHooks`.
- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md:2598` and the lines after it: hosts materialize critic hooks from a typed `CriticProfile`.
- `SAT/OBSERVABILITY_extended_depth.md:79` names `intergrax/runtime/critic`, while line 401 of the same file says that path no longer exists.

These texts are the same at `9d91c812`; my earlier legs did not report them. Severity MEDIUM because hubs and the developer guide direct a reader to an implementation that does not exist. Smallest closing action: correct or mark as retired at the places above and repeat the symbol search over `docs/project/architecture` and `docs/project/technical` (the list may not be complete); no held path.

### F3. Ownership tables name the retired Critic as an owner - cause key DOC03-RETIRED-OWNER

`ARCH/CODE_CRAFT.md:296` assigns "evaluation contracts and verdict semantics" to "Critic / CVL"; `ARCH/RELIABILITY_FAILURE_AND_HITL.md:428` assigns "Verdict on correctness" to "Critic"; `ARCH/REASONING_AND_COGNITION.md:422` names `CRITIC_VERIFICATION.md`, a legacy stub, as verification ownership. The current authority is the Decision System (`ARCH/DECISION_SYSTEM.md:11`). Also present at `9d91c812` and not reported by my earlier legs. Smallest closing action: name the Decision System / Decision Verification as owner in these tables and in `CODE_CRAFT.md:535`; no held path.

## Rows of my package that this delta may disturb (names only, not rated)

- FRZ-DOC-02: the six document files changed for the Critic wording; the remaining statements above and `ARCH/RELIABILITY_FAILURE_AND_HITL.md:57`.
- FRZ-DOC-05: `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` changed.
- FRZ-OWN-01 to FRZ-OWN-05: regenerated ownership manifest, generator change, `intergrax/applications/_shared/*_wiring.py`.
- FRZ-PLG-01 to FRZ-PLG-07: `intergrax/core/plugins/`, `intergrax/core/plugin_env.py`, `intergrax/memory/resolver/discovery.py`, `intergrax/rag/**/bootstrap`, `intergrax/runtime/vendor_knowledge/`, tool and policy registries.

## Dependencies on open points

FRZ-DOC-06 and FRZ-PLG-08 are with the Operator and are not part of this read. None of the three rows above depends on an unanswered point; all depend on a pinned M3.

## Runs and limits

Runs at G2 (own detached worktree, no test files): manifest drift `check` exit 0 and `generate` into `.tmp/` exit 0; `check_agent_registry_bypass`, `check_no_upward_application_imports`, `check_closed_world_tier_gate`, `check_not_composed_reachability --closed-world`, `check_intergrax_no_applications_imports`, `check_agents_no_tier3_imports` all exit 0.

Limits: no pytest run; the CI runs named in the brief and the records of others (OD-AF-58, PT-Q02, RB-2 g7, DF rows) were not used for these results; the symbol search covers the seven names above in product code and is not a comparison of every document with the code; relative links were not re-checked.

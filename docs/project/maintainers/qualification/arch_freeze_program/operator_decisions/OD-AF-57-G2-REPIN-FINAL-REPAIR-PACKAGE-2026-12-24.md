# DECISION - OD-AF-57 (AFS-W7-05) delegate's G2 pin record, final repair package

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-57-G2-REPIN-FINAL-REPAIR-PACKAGE-2026-12-24 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification section 1.8a rule 3 and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin); section 1.8 and [OD-AF-53](./OD-AF-53-G2-CANDIDATE-CHECKPOINT-STAGES-2026-12-23.md) (checkpoint in two stages; in force since the Operator merged pull request 2299). |
| **Date** | 2026-12-24 |
| **Written by** | the pin delegate, goal item AFS-W7-05-P125 |

## Status

**Void since 2026-12-25:** a held path changed before any merge. Superseded by [OD-AF-58](./OD-AF-58-G2-REPIN-FINAL-REPAIR-PACKAGE-S3-2026-12-25.md). The text below is kept as written for the voided candidate.

G2 = `e1d9dc0318f0692d7b4168a1a2a43f21a637d561` (tree `7e27333c43038cbde01b652f7312601350102745`), called S below, **pinned by the delegate under OD-AF-51** (section 1.8a rule 3). Not ratified by the Operator; no Operator statement concerns this SHA. It takes effect only when the carrying pull request (PR 2314) is merged as a merge commit. It is void if a held path changes before that. This record declares no PASS of G2, of the checkpoint, of PT-Q02, of any FRZ row or of any qualification status.

The previous G2, `ac333eac83a428f0db1f986fe63234cfb826320f` ([OD-AF-50 record](./OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md)), is superseded by this re-pin, not void by defect.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, acting through the commissioned pin agent of goal item AFS-W7-05-P125. That agent implemented none of the package.
- Implementers: goal items AFS-W7-05-P89 (manifest generator and documents), P107 to P118 (repair units) and P123 (correction commit `e1d9dc0318`).
- Auditors (preparation only): four independent read-only sessions, PT-Q02 pre-pin section audits of `ac333eac83..S`, sections A to D. This is not the AFS-W4-01 verdict, which is owed after the merge. No PT-Q02 PASS is claimed. Reports are session files, not committed: A section verdict PASS; B PASS; C FAIL at `131214eb21` (finding C-01, MAJOR, a stale test caller), then C-01 CLOSED and section PASS at S (round 1 report); D PASS with three MINOR findings (its ids D-01 to D-03 are section-local and are not the earlier D-01 BLOCKER). The three MINOR findings are not entered in `ARCH_FREEZE_DEFERRED_FINDINGS.md` by this change.

## History of the candidate

The first candidate `131214eb216661fbb7726a9fd9be3d1b7a4d2b83` had a red `ci full` run 51660822731 (a stale test caller, two reflection calls refused by the harness gate, a stale EE-final drift pin; causes as recorded by the orchestrator, run not read by the delegate). The correction commit `e1d9dc0318` changed six files under `tests/unit/` and `docs/`; `git diff --name-only 131214eb21 S` names no held path.

## Commands

| Command (run by the delegate, checkout of S) | Exit | Result |
| --- | --- | --- |
| `uv run --frozen python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; the validator states that it performs no independent plan audit |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/final-pkg/g2-pin/b1` | 0 | `ok=true`, `strict_pass=true`, `strict_fail_reasons=[]`, `unresolved_mandatory_pairs=0`, `execution_sha` = S; summary file (session artifact, not committed) SHA-256 `fc570aa59405acecc33530869979fd32a56d7c0d43f6a2919026d0a5c597bdeb` |
| `git merge-base --is-ancestor ac333eac83a428f0db1f986fe63234cfb826320f S` | 0 | the previous G2 is an ancestor, so the commits whose ancestry the OD-AF-50 record checked are ancestors of S |
| `git merge-base --is-ancestor 1b75241d537db26073154cef4e86d534bcd75bc6 S` | 0 | the pull request base is an ancestor |
| `git diff --stat ac333eac83 S` over the node ledger, `docs/**/AFS_W3*.md` and `docs/**/*known_red*` | 0 | one added evidence file (`.../AFS_W6_11_B6_M3_G6_evidence/known_red_counts.txt`); the landing records and the known-red register are unchanged; later reverts of landed work were not searched for |
| `git diff --name-only ac333eac83 1b75241d53 -- <held set>` | 0 | empty: every held change since the previous G2 comes from pull request 2314 |

## CI runs at S

Each read by the delegate with `gh run view` or `gh run list` (`headSha` = S).

| Run | Event, name | Conclusion |
| --- | --- | --- |
| [51665351531](https://github.com/jakbuczarnecki/intergrax/actions/runs/51665351531) | `workflow_dispatch`, `ci full @ S` | success: 16 jobs success, 14 skipped, none failed |
| [51665113758](https://github.com/jakbuczarnecki/intergrax/actions/runs/51665113758) | `pull_request`, Regression gate | success |
| [51665113812](https://github.com/jakbuczarnecki/intergrax/actions/runs/51665113812) | `pull_request`, boundary-gates | success |
| 51665113790 | `pull_request`, Enterprise audit (ENT-AUDIT-X) | success |
| 51665113724 | `pull_request`, enterprise-debt-register | success |
| 51665113710 | `pull_request`, RAG guard | success |
| 51665113711 | `pull_request`, held-path-freeze | **failure**: 64 held paths changed since `ac333eac83`, the state before this pin change |
| 51665113826 | `pull_request`, arch-freeze-manifest-drift | **failure**: four manifests pin the previous G2; `layer_manifest.json` and `contract_manifest.json` differ from regeneration, the state before this pin change |

The two failures are not passes. Both checks are run again on the pin change (below) and by the pull request after the push.

Skipped in run 51665351531: `governance-fast`, `ci-smoke`, `ci-enterprise`, `adas-tests`, `governance-changes`, `governance-policy-pin`, `evol-x-b4-preflight`, `sdd-correction-qualification`, `diagnostics-full-qualification`, `ebh7-p03-l3-qualification`, `evol-x-p3-l3-qualification`, `pt-b01-qualification`, `pt-b02-qualification`, `pt-v03-qualification`.

`governance-fast` did not run at S. On the dispatch the job condition in `.github/workflows/unit-tests.yml` admits only the `pull_request` and `push` events. On the pull request into `development` it needs `governance-changes` to find a changed path under `scripts/governance/`, `scripts/hooks/` or `tests/unit/governance/`; the pull request changes none (under `scripts/` only `scripts/maintenance/`).

## Checkpoint (section 1.8, OD-AF-53)

Candidate stage, by OD-AF-53 decision point 6: it rests on item (2) at S alone, run 51665351531 (`ci full`), with `pull_request` run 51665113758 as the CI head run. No result is claimed for item (1). The development stage is owed after the merge: the `push` run on `development` executes `governance-fast`. No checkpoint PASS is claimed.

## AFS-G2-01 conditions at S

| Condition | State at S |
| --- | --- |
| Pre-G2 phase check | exit 0, re-run at S |
| SCOPE predecessors, W3 landed, W3G merged, S1.6 dispositions, absorbed scope | carried over: the landing records are unchanged since the previous G2 (command table) |
| Closed-world `strict-certify` | re-run at S (command table) |
| PT-G01 gates | in the `governance-quality` shard of run 51665351531, success |
| CI head run green except the expected-red set | run 51665113758 success; known-red register unchanged, expected-red set empty |

## Selective requalification (specification 1.8a rule 2)

The delta changes runtime, memory, RAG, plugin admission, integration and tool code, so input identity does not hold for product-tree evidence. The delegate did not map each earlier pin and evidence item one by one; it treats them as affected (fail closed).

- Repeated at S: the pre-G2 phase check, `strict-certify`, the ancestry and landed-work checks, the final manifests, and the gate tests of `ci full`.
- **Not run at S and not carried over:** PT-B01, PT-B02, PT-V03, `tests/qualification/roadmap_replay_x`, `evol_x`, `dist_scale_x`, the EVOL-X B4 preflight file, the EVOL-X and EBH-7 L3 replays, `governance-fast`. No result of an earlier SHA is claimed for S. They are not conditions that AFS-G2-01 names at the candidate (the delegate's reading of the task block); each is owed where its rung or task requires it at this G2.
- Carried over as mismatched, not as a pass: EBH-7 B5 executable identity (DF-029) and the F10 normative matrix (DF-044).

## Scope: the held delta and the BLOCKER each path repairs

`git diff --name-only ac333eac83a428f0db1f986fe63234cfb826320f S -- intergrax agents applications scripts .github pyproject.toml uv.lock` names 64 paths. Every one is mapped; none is left unmapped. The delegate compared this mapping of the pull request description with the per-commit file lists. The findings are those of the independent W7 row audits at `9d91c8120c` and the evidence of AFS-W7-05-P95; the delegate classifies each as BLOCKER (section 1.8a rule 4). The repairs are **not** re-rated by a row auditor at S: the rows are not claimed to pass.

Findings: FRZ-SEC-06 (row audit WP-G left the row NOT DETERMINABLE; the AFS-W7-05-P95 record then showed by probe that strict and product configurations import unattested third-party entry points; ADR-PDC-06, OD-PDC-SCOPE-07); K1 and K2 (row audit WP-H: FRZ-CTR-01, 02, 06 FAIL; row audit WP-C: FRZ-RPL-04 FAIL); FRZ-DOC-01, 03 and 04 (row audit WP-J: FAIL).

Some commit subjects name only formatting although the commit holds the repair (`97a22094ce` for K1; `c7a77c2abb` and `f32bcdfd82` for SEC-06); the mapping follows the content and the unit branch. Import-order and formatting hunks forced by the lint gates sit inside mapped files. The unit `testpath` (FRZ-REG-06) changes no held path.

### K1: FRZ-CTR-01/02/06, FRZ-RPL-04 (4 paths)

- `intergrax/contracts/external_operation_redrive_trusted_effect_contracts.py`
- `intergrax/runtime/external_operations/sanctioned_physical_redrive_dispatch_admission.py`
- `intergrax/runtime/external_operations/tool_external_operation_redrive_binding.py`
- `intergrax/tools/providers/http/class_b_qualification_provenance.py`

### K2: FRZ-CTR-01/02/06 (8 paths)

- `intergrax/integrations/contracts/document_parser.py`
- `intergrax/integrations/providers/document_parser/whisper/adapter.py`
- `intergrax/integrations/providers/document_parser/whisper/integration.py`
- `intergrax/integrations/providers/document_parser/yt_dlp/bundle.py`
- `intergrax/integrations/providers/document_parser/yt_dlp/integration.py`
- `intergrax/integrations/registry/media_resolution.py`
- `intergrax/multimedia/audio_loader.py`
- `intergrax/multimedia/video_loader.py`

### FRZ-SEC-06 (51 paths)

- `applications/governed_contractor_application/host/strict_external_work_authoritative_factory_injection.py`
- `applications/local_workspace_application/tests/workspaces/test_vendor_knowledge_scoped_source_seam_qualification.py`
- `applications/local_workspace_application/workspaces/connected_source_host_wiring.py`
- `applications/local_workspace_application/workspaces/connected_source_materializer.py`
- `applications/local_workspace_application/workspaces/connected_source_wiring.py`
- `applications/local_workspace_application/workspaces/vendor_knowledge_extension_composition.py`
- `intergrax/applications/_shared/application_composition_context.py`
- `intergrax/applications/_shared/application_decision_composition.py`
- `intergrax/applications/_shared/context_wiring.py`
- `intergrax/applications/_shared/decision_wiring.py`
- `intergrax/applications/_shared/entity_graph_wiring.py`
- `intergrax/applications/_shared/environment_wiring.py`
- `intergrax/applications/_shared/harness_host_runtime.py`
- `intergrax/applications/_shared/integration_wiring.py`
- `intergrax/applications/_shared/long_horizon_memory_wiring.py`
- `intergrax/applications/_shared/memory_vector_wiring.py`
- `intergrax/applications/_shared/memory_wiring.py`
- `intergrax/applications/_shared/policy_wiring.py`
- `intergrax/applications/_shared/procedural_memory_wiring.py`
- `intergrax/applications/_shared/rag_runtime_bridge.py`
- `intergrax/applications/_shared/runtime_config_bridge.py`
- `intergrax/applications/_shared/specialized_memory_wiring.py`
- `intergrax/core/memory_bootstrap.py`
- `intergrax/core/plugin_env.py`
- `intergrax/core/plugins/admission.py`
- `intergrax/core/plugins/first_party.py`
- `intergrax/memory/resolver/discovery.py`
- `intergrax/rag/bootstrap/entry_point_load.py`
- `intergrax/rag/bootstrap/rag_stack_bootstrap.py`
- `intergrax/rag/document_splitters/bootstrap/default_chunking_engine.py`
- `intergrax/rag/rerankers/bootstrap/reranker_bootstrap.py`
- `intergrax/rag/retrievers/bootstrap/retriever_bootstrap.py`
- `intergrax/runtime/decision_plugin_policy.py`
- `intergrax/runtime/decision_plugin_pre_load.py`
- `intergrax/runtime/execution/authority/registry.py`
- `intergrax/runtime/execution/budget/registry.py`
- `intergrax/runtime/execution/host_runtime_config.py`
- `intergrax/runtime/nexus/tools/plan_context_invocation.py`
- `intergrax/runtime/nexus/tools/tool_invocation_pattern.py`
- `intergrax/runtime/nexus/tools/tool_invocation_registry.py`
- `intergrax/runtime/nexus/tools/tool_loop.py`
- `intergrax/runtime/nexus/tools/tool_selection.py`
- `intergrax/runtime/nexus/tools/tool_selection_registry.py`
- `intergrax/runtime/policy/contribution.py`
- `intergrax/runtime/policy/rules/plugin_loader.py`
- `intergrax/runtime/vendor_knowledge/adapter_composition.py`
- `intergrax/runtime/vendor_knowledge/contribution_catalog.py`
- `intergrax/runtime/vendor_knowledge/live/bootstrap.py`
- `intergrax/runtime/vendor_knowledge/plugin_composition.py`
- `intergrax/runtime/vendor_knowledge/provider_composition.py`
- `intergrax/tools/invocation_pattern/registry.py`

### FRZ-DOC-01/03/04 (1 path)

- `scripts/maintenance/check_arch_freeze_manifest_drift.py`

## Checks at the head of the pin change

Run by the delegate on the committed pin change before this output was added to the record. The amendment changes this record only.

```text
$ uv run --frozen python -m scripts.governance.verify_held_path_freeze --repo-root . --head HEAD
FREEZE_HOLD: 0 held path(s) changed since e1d9dc0318f0692d7b4168a1a2a43f21a637d561, 0 without a valid exception
exit 0

$ uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .
OK: the final manifests of G2 e1d9dc0318f0692d7b4168a1a2a43f21a637d561 match the HEAD tree
exit 0
```

## Not covered

- The known limits of the SEC-06 repair stated in the description of pull request 2314 (first-party recognition by distribution name; a permissive trust policy admits an unattested entry point; call sites that pass no admission; no end-to-end run with an admitting admission through the execution authority, budget and tool groups).
- Five `[postgresql]` and `[redis]` nodes of `test_provider_runtime_cutover.py` and one video handler test did not run locally at integration, by the pull request description.
- The R re-bind (RB-2 activation bound to the previous G2), the TENANT-X delta pin (`TENANT_X_DELTA_PIN_SHA` stays at `ac333eac83`), FCS and M3 recorded for earlier G2 values are stale for this G2.

## Not decided here

OD-AF-12 (RB-2 activation), the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.

# DECISION - OD-AF-58 (AFS-W7-05) delegate's G2 pin record, final repair package, re-pin at S3

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-58-G2-REPIN-FINAL-REPAIR-PACKAGE-S3-2026-12-25 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification section 1.8a rule 3 and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin); section 1.8 and [OD-AF-53](./OD-AF-53-G2-CANDIDATE-CHECKPOINT-STAGES-2026-12-23.md) (checkpoint in two stages). |
| **Date** | 2026-12-25 |
| **Written by** | the pin delegate, goal item AFS-W7-05-P131 |

## Status

G2 = `f8085e40f474460bf00fa8cc0357d539f4cecd53` (tree `b98703dd6ed735b4cfa1b2fb7a8e4a9f3db9c625`), called S3 below, **pinned by the delegate under OD-AF-51** (section 1.8a rule 3). Not ratified by the Operator; no Operator statement concerns this SHA. It takes effect only when the carrying pull request (PR 2314) is merged as a merge commit. It is void if a held path changes before that. This record declares no PASS of G2, of the checkpoint, of PT-Q02, of any FRZ row or of any qualification status.

The G2 on `development` before this pin is `ac333eac83a428f0db1f986fe63234cfb826320f` ([OD-AF-50 record](./OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23.md)); it is superseded by this re-pin, not void by defect.

## The pin at e1d9dc0318 is void

The pin at `e1d9dc0318f0692d7b4168a1a2a43f21a637d561` ([OD-AF-57](./OD-AF-57-G2-REPIN-FINAL-REPAIR-PACKAGE-2026-12-24.md), pin commit `1e4fb847a7`) was voided before any merge by a change of the held path `intergrax/core/plugins/first_party.py`. It never reached `development` (`1b75241d53` still, PR 2314 not merged).

1. The independent review of PR 2314 at `1e4fb847a7` returned FAIL with one blocking finding: FRZ-SEC-06 first-party bypass, an entry point was first-party by distribution name only (session file `.tmp/proof/review/2314-1e4fb847/result.json`, not committed). OD-AF-57 listed this as a known limit.
2. Correction round 2 (AFS-W7-05-P126): `b8e7db9db103c187fea55e54ba0b48afd498abfa` and `fca028eaa196ae85e531a765109afaaebdbe738c` (recognition; product file and tests), `67d5041eeabfa3f91ad73301678490551f56dc9f` (COMPAT-X inventory re-pin; tests, fixtures, two ECS-S2-01 documents).
3. The pre-pin section A audit, round 2, at `67d5041eea` returned FAIL with one BLOCKING finding, A2-B1: a platform-named foreign distribution could have any platform module or top-level platform object recognised as first-party.
4. Correction round 3 (AFS-W7-05-P128): `f8085e40f474460bf00fa8cc0357d539f4cecd53` (recognition bound to the platform's declared entry points; `first_party.py` and four test-side files).

## First-party recognition at S3

An entry point is first-party only when its distribution name normalises to `intergrax-ai` and its `(group, name, value)` is exactly one of the three `intergrax.*` entry points of `pyproject.toml`, listed in `first_party.py`. The check imports nothing. Limit, as the module docstring states it: an installed distribution that writes files into the platform's own package directory, or code that already runs in the process, is outside what this recognition detects.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, acting through the commissioned pin agent of goal items AFS-W7-05-P125 and P131. That agent implemented neither the package nor the corrections.
- Implementers: goal items AFS-W7-05-P89, P107 to P118, P123, P126 and P128.
- Auditors (preparation only, read-only sessions, not the AFS-W4-01 verdict, which is owed after the merge): PT-Q02 pre-pin sections A to D of `ac333eac83..e1d9dc0318` (A PASS; B PASS; C PASS in round 1 after finding C-01; D PASS with three MINOR); then section A alone, round 2 FAIL (A2-B1) and round 3 PASS at S3 with BLOCKING 0, MAJOR 0, MINOR 0, INFO 4. `e1d9dc0318..S3` holds no held change of sections B, C or D. No PT-Q02 PASS is claimed. Reports are session files, not committed.

## Commands

| Command (run by the delegate, checkout of S3) | Exit | Result |
| --- | --- | --- |
| `uv run --frozen python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; the validator states that it performs no independent plan audit |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/final-pkg/g2-pin/b1-s3` | 0 | `ok=true`, `strict_pass=true`, `strict_fail_reasons=[]`, `unresolved_mandatory_pairs=0`, `execution_sha` = S3; summary file (session artifact, not committed) SHA-256 `fa364b0ecca9682b3e06f22dc2389eb6db19b458a042da2c19439831a6c1f1f0` |
| `git merge-base --is-ancestor` of `ac333eac83`, `1b75241d53` and `e1d9dc0318` against S3 | 0, 0, 0 | previous G2, pull request base and voided candidate are ancestors |
| `git diff --stat ac333eac83 S3` over the node ledger, `docs/**/AFS_W3*.md` and `docs/**/*known_red*` | 0 | one added evidence file (`known_red_counts.txt`); the landing records and the known-red register are unchanged; later reverts of landed work were not searched for |
| `git diff --name-only ac333eac83 1b75241d53 -- <held set>` | 0 | empty: every held change since the previous G2 comes from pull request 2314 |
| `git diff --name-only e1d9dc0318 S3 -- <held set>` | 0 | one path, `intergrax/core/plugins/first_party.py` |

## CI runs at S3

Each read by the delegate with `gh run view` or `gh run list` (`headSha` = S3).

| Run | Event, name | Conclusion |
| --- | --- | --- |
| [51688923401](https://github.com/jakbuczarnecki/intergrax/actions/runs/51688923401) | `workflow_dispatch`, `ci full @ S3` | success: 16 jobs success, 14 skipped, none failed |
| [51688397197](https://github.com/jakbuczarnecki/intergrax/actions/runs/51688397197) | `pull_request`, Regression gate | success |
| [51688397171](https://github.com/jakbuczarnecki/intergrax/actions/runs/51688397171) | `pull_request`, boundary-gates | success |
| 51688397158 | `pull_request`, arch-freeze-manifest-drift | success |
| 51688397148 | `pull_request`, Enterprise audit (ENT-AUDIT-X) | success |
| 51688397207 | `pull_request`, enterprise-debt-register | success |
| 51688397235 | `pull_request`, RAG guard | success |
| 51688397132 | `pull_request`, held-path-freeze | **failure**: one held path (`first_party.py`) changed since `e1d9dc0318`, the state before this pin change |

The failure is not a pass. The check is run again on the pin change (below) and by the pull request after the push.

`governance-fast` did not run at S3. The dispatch does not admit that job; on the pull request `governance-changes` succeeded and `governance-fast` was skipped, because the pull request changes no path under `scripts/governance/`, `scripts/hooks/` or `tests/unit/governance/`.

## Checkpoint (section 1.8, OD-AF-53)

Candidate stage, by OD-AF-53 decision point 6: it rests on item (2) at S3 alone, run 51688923401 (`ci full`), with `pull_request` run 51688397197 as the CI head run. No result is claimed for item (1). The development stage is owed after the merge: the `push` run on `development` executes `governance-fast`. No checkpoint PASS is claimed.

## AFS-G2-01 conditions at S3

| Condition | State at S3 |
| --- | --- |
| Pre-G2 phase check | exit 0, re-run at S3 |
| SCOPE predecessors, W3 landed, W3G merged, S1.6 dispositions, absorbed scope | carried over: the landing records are unchanged since the previous G2 (command table) |
| Closed-world `strict-certify` | re-run at S3 (command table) |
| PT-G01 gates | in the `governance-quality` shard of run 51688923401, success |
| CI head run green except the expected-red set | run 51688397197 success; known-red register unchanged, expected-red set empty |

## Selective requalification (specification 1.8a rule 2)

The delta changes runtime, memory, RAG, plugin admission, integration and tool code, so input identity does not hold for product-tree evidence. The delegate did not map each earlier pin and evidence item one by one; it treats them as affected (fail closed).

- Repeated at S3: the pre-G2 phase check, `strict-certify`, the ancestry and landed-work checks, the final manifests, and the gate tests of `ci full`.
- **Not run at S3 by the delegate or by the runs above, and not carried over:** PT-B01, PT-B02, PT-V03, `tests/qualification/roadmap_replay_x`, `evol_x`, `dist_scale_x`, the EVOL-X B4 preflight file, the EVOL-X and EBH-7 L3 replays, `governance-fast`. No result of an earlier SHA is claimed for S3. They are not conditions that AFS-G2-01 names at the candidate (the delegate's reading of the task block); each is owed where its rung or task requires it at this G2.
- **PT-B01 is not green.** The early-warning run [51681767544](https://github.com/jakbuczarnecki/intergrax/actions/runs/51681767544) titled `ci pt_b01 @ 67d5041eea` failed (its `headSha` field reads `1b75241d53`; that it tested `67d5041eea` rests on the title). By the implementer's note, one replay-X node also fails at S3: the package's product paths have no replay-X production-delta disposition rows. Those rows are test-side and are prepared for a pull request after the merge (orchestrator's statement).
- Carried over as mismatched, not as a pass: EBH-7 B5 executable identity (DF-029) and the F10 normative matrix (DF-044).

## Scope: the held delta and the BLOCKER each path repairs

`git diff --name-only ac333eac83a428f0db1f986fe63234cfb826320f S3 -- intergrax agents applications scripts .github pyproject.toml uv.lock` names 64 paths, the same set as for the voided candidate. Every one is mapped; none is left unmapped. The one held path changed after `e1d9dc0318`, `first_party.py`, repairs FRZ-SEC-06 (the review finding and A2-B1 concern that repair). The findings are those of the independent W7 row audits at `9d91c8120c` and the evidence of AFS-W7-05-P95; the delegate classifies each as BLOCKER (section 1.8a rule 4). The repairs are **not** re-rated by a row auditor at S3: the rows are not claimed to pass.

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
FREEZE_HOLD: 0 held path(s) changed since f8085e40f474460bf00fa8cc0357d539f4cecd53, 0 without a valid exception
exit 0

$ uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .
OK: the final manifests of G2 f8085e40f474460bf00fa8cc0357d539f4cecd53 match the HEAD tree
exit 0
```

## Not covered

- The limit of the first-party recognition stated above.
- Other known limits of the SEC-06 repair stated in the description of pull request 2314: a permissive trust policy admits an unattested entry point; call sites that pass no admission; no end-to-end run with an admitting admission through the execution authority, budget and tool groups.
- Five `[postgresql]` and `[redis]` nodes of `test_provider_runtime_cutover.py` and one video handler test did not run locally at integration, by the pull request description.
- The R re-bind (RB-2 activation bound to the previous G2), the TENANT-X delta pin (`TENANT_X_DELTA_PIN_SHA` stays at `ac333eac83`), FCS and M3 recorded for earlier G2 values are stale for this G2.

## Not decided here

- The COMPAT-X shim heuristic hit on `intergrax/integrations/contracts/document_parser.py` is recorded as "PENDING OPERATOR DECISION (not accepted by the Operator)" (`67d5041eea`). This pin does not take or imply that decision.
- OD-AF-12 (RB-2 activation), the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.

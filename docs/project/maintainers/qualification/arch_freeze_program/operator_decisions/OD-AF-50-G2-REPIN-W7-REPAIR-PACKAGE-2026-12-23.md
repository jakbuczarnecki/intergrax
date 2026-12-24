# DECISION - OD-AF-50 (AFS-W7-05) delegate's G2 pin record

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-50-G2-REPIN-W7-REPAIR-PACKAGE-2026-12-23 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | Specification section 1.8a rule 3 and [OD-AF-51](./OD-AF-51-CLOSURE-CONTRACT-CORRECTION-2026-12-23.md) (delegated pin); section 1.8a rule 5 and [OD-AF-53](./OD-AF-53-G2-CANDIDATE-CHECKPOINT-STAGES-2026-12-23.md) (checkpoint in two stages); [OD-AF-48](./OD-AF-48-W7-REPAIR-BEFORE-NEW-FREEZE-2026-12-22.md), OD-AF-49 and [OD-AF-54](./OD-AF-54-G2-HELD-CHANGES-WITHOUT-BLOCKER-2026-12-23.md) (held changes). |
| **Date** | 2026-12-23 |
| **Written by** | the pin delegate: AFS-W7-05-P37 (pin of S2), AFS-W7-05-P59 (re-pin to S3) |

## Status

G2 = `ac333eac83a428f0db1f986fe63234cfb826320f` (tree `0d24673a8c6912150763e363e8e57d82e831c000`), called S3 below, **pinned by the delegate under OD-AF-51** (section 1.8a rule 3). Not ratified by the Operator. In effect only when the carrying pull request (PR 2299) is merged as a merge commit. Void if a held path changes before it takes effect. This record declares no PASS of G2, of the checkpoint or of any qualification status.

The delegate's earlier pin of `3369b19d159fece383f96c6abb856ae0f4045bf8` (tree `48d7b34a28c94b9e636f7c8abc8ddf9f2c356c87`, called S2 below; commit `d6aac8f244`) is void: a held path changed (`212fe74d52`, `afa2dc63fd`, `ac333eac83`) before it took effect. `afa2dc63fd` was an intermediate candidate: superseded, never pinned. The sections below that say "at S2" are the evidence of that pin and are kept; what of it carries over to S3 is stated under **Re-pin at S3**.

An earlier text of this record claimed that the Operator ratified the pin `21a03723e541e36bde5b506f1333601b1265e001` by an order to merge PR 2299; that claim is withdrawn: two reviews refused it, and that SHA is void because held paths changed after it.

## Identities

- Delegate: campaign orchestrator session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, acting through the commissioned pin agent (goal item AFS-W7-05-P37), which produced no repair of the package.
- Implementers: the producers of the package commits (goal items AFS-W7-05-P1 to P45 and P54) and the producer of the D-01 repair commits `212fe74d52`, `afa2dc63fd` and `ac333eac83`.
- Delegate of the re-pin: the same campaign orchestrator session, through the commissioned pin agent of goal item AFS-W7-05-P59 (the agent of P37, continued), which produced no repair.
- Auditor of the pinned S2: the independent PT-Q02 audit (AFS-W4-01), part 1, draft report `PT_Q02_W4_01_AUDIT_a73d15ab3_3369b19d1.md` (not committed here), finding D-01. Its interim re-check of D-01 at S3 (section 13 of the draft; code reading, no verdict) rates it NOT VIOLATED, 0 new violated items, 0 not decidable. The formal PT-Q02 verdict follows the merge.
- Auditors: the five PT-Q02 pre-pin sections (goal items AFS-W7-05-P47 to P51). Audit over `bcb445293..2e641faa`, 195 held files, each section PASS, BLOCKING 0, MAJOR 0, MINOR 6, INFO 18; the held diff from `2e641faa` to S2 is empty; from `2e641faa` to S3 it is `scripts/governance/agent_merge.py`, which those sections did not see. This is preparation only, not the AFS-W4-01 verdict.

## Commands

| Command (run by the delegate, at S2) | Exit | Result |
| --- | --- | --- |
| `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `PRE_G2_OP_B_SETTLEMENT=PASS`, `PLAN_STRUCTURE=PASS`, `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; log sha256 `8270371f7baed5262d677d44d560c6ab80e91b67e7d029dea1456d2859fb58da` |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-pin/s2/b1` | 0 | `strict_pass=true`, `strict_fail_reasons=[]`, `unresolved_mandatory_pairs=0`, `execution_sha` = S2; summary sha256 `e59e39a78bf00f301d8f77d28179295bef262d84ae8004f0fa42052cfa63860a` (DF-145, three stale disposition keys, stays FOLLOW-UP) |
| `git grep -c "S1.6c node dispositions" HEAD -- .../ARCH_FREEZE_NODE_LEDGER.md` | 0 | section present |
| `git merge-base --is-ancestor <commit> HEAD` for `7e329962494b`, `35fbfa7ff5d0`, `e43cfbb4a6`, `8ea37d9075`, `e57c4e3645` | 0 | each an ancestor |
| `git merge-base --is-ancestor <commit> HEAD` for `a07699795568`, `2e641faa1053`, `cd5249230440` | 0 | each an ancestor |
| `git diff 35fbfa7ff HEAD` over the AFS-W2-08 diagnostic record, the AFS-W3-23 disposition, the PT-G01 gate set record, the node ledger and `docs/**/AFS_W3*.md` | 0 | empty; later reverts of landed work were not searched for |
| `git diff --name-only 2e641faa HEAD -- <held set>` | 0 | 0 files |
| `gh run view <id>` for the four runs below | 0 | conclusions as in the table |
| `gh pr checks 2299` | non-zero | only `held-path-freeze` red (run 51436043866), before the pin change |

PT-G01: all ten files carry the `gate` marker and run in the `governance-quality` shard of run 51436232434. Known-red register: 38 FIXED, 8 PROVEN-ENV, no `EXPECTED-RED-UNTIL` entry, so the expected-red set is empty.

The two checks of the pin change (`verify_held_path_freeze.py`, `check_arch_freeze_manifest_drift.py check`) are recorded under **Checks at the head of the pin change**.

## CI runs at S2

| Run | Event, ref, run `headSha` | What it checked out | Conclusion | What it covers |
| --- | --- | --- | --- | --- |
| [51436232434](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436232434) | `workflow_dispatch`, `afs-w7-05-g2-package`, `3369b19d15` | S2 | success (`ci full @ S2`; `governance-fast`, `pt-b01` and `evol-x-b4-preflight` skipped) | checkpoint full gate; the ten PT-G01 files run in its `governance-quality` shard (1977 passed) |
| [51436043798](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436043798) | `pull_request` (PR 2299), `3369b19d15` | pull request head S2 | success, `governance-fast` success | checkpoint governance test set at the candidate stage; CI head run |
| [51436301318](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436301318) | `workflow_dispatch`, `development`, `cd52492304` (the `development` head, not the candidate) | S2 (`QUALIFICATION_SHA`, run log) | success | PT-B01: `tenant_x` 238, `dup_x` 44, R15 node 1, `trace_x` 743 passed |
| [51436043730](https://github.com/jakbuczarnecki/intergrax/actions/runs/51436043730) | `pull_request` (PR 2299), `3369b19d15` | pull request head S2 | success | boundary gates |

## Local runs at S2

Logs of goal item AFS-W7-05-P54 (`.tmp/proof/afs-g2-p54/` of its worktree, not committed).

| Log | Result at S2 | sha256 |
| --- | --- | --- |
| `replay_x.log` (`tests/qualification/roadmap_replay_x`) | 217 passed | `25bb15e3312ac403df8d0e68479c9ac4f8f5b1585d749f2246f35dfb2232a09d` |
| `evol_gates.log` | 62 passed | `77707dabbb04703bf53a6be56a94867123e3322922c62330a88e299de8a68f6c` |
| `dist_scale_review_defects.log` | 75 passed, 1 skipped | `c32536987b804adb5c9015b50088ab52e6a382f89ac8d7f8bfbf4481ea1fa244` |
| `evol_preflight_b4.log` | 8 failed, 497 passed, 3 skipped (`WinError 3` and missing scope baseline under a deep `--basetemp`) | `414b7d66c45507c61591ab43f8d41891ba07c3f84bdb5cb219f454596e2b8191` |
| `evol_preflight_b4_shortpath.log` (short `--basetemp`) | 8 passed; the log itself prints no SHA and no node ids, so the identity of the eight nodes rests on the producer's statement | `9954c68ec898090a5c070954af06b2a814b1fda7578bb574a80e89eaa6c327d6` |

`ci full` does not run `tests/qualification/roadmap_replay_x`, `tests/qualification/evol_x` or `tests/qualification/dist_scale_x`. Their evidence at S2 is these logs and run 51436301318 for what it lists. `test_evol_x_closure_preflight_b4.py` carries only the `unit` marker and its CI job was skipped, so its evidence at S2 is the two local logs only. Also not covered: the model matrix test `test_source_freeze_passes_on_repository` (not selected in CI; the P45 verifier match of 18 checks is the evidence), and no separate classification of the earlier LKW Windows failure marks was received.

## Checkpoint (section 1.8, OD-AF-53)

At S2 the candidate stage was met by the runs above. At S3 it is met by `ci full` run 51457388850 and `pull_request` run 51456259322, both success. Item (1), the push run of `governance-fast` at the merge commit on `development`, is owed at the development stage. No checkpoint PASS is claimed. OD-AF-53 is carried by the same pull request and is in force only when the Operator merges it.

## Conditions not observable before the push

Owed to the pull request and to the post-merge checkpoint run record: the required checks green at the head of the pin change; the publication guard refusing nothing; the pinned SHA an ancestor of `development` after the merge (I-4).

## History entries of the freeze record

Each pin change sets `g2_sha` with one appended history entry naming this record; the re-pin to S3 appends one. The history also keeps the entries of the two void pins: `21a03723e` (commit `e8f969f4fd`) and `3369b19d1` (commit `d6aac8f244`). They cannot be removed: the tamper check of `verify_held_path_freeze.py` refuses any commit that removes or changes an activation history entry. Compared with `development`, the pull request therefore appends three entries, all naming this record.

## Scope

148 held paths differ between the previous G2 `a07699795568a1778e1e7a49528eaccc4d3ee721` and S3: the 147 of the pin of S2 and `scripts/governance/agent_merge.py` (part 0). They fall in four parts. Evidence for part 1 is per commit; many OD-AF-48 ruling 7 rows rest on local, uncommitted session records that name the red node, no node was re-run for this mapping, `52590f4fe3` is mapped by inference from the gates it changes, and the red node of `9a172b9a79` is recorded as undecided (test too slow).

### Part 0: the held change after the pin of S2, BLOCKER D-01 (1 path)

- `scripts/governance/agent_merge.py` (`212fe74d52`, `afa2dc63fd`, `ac333eac83`): 30 lines added, 5 removed between S2 and S3. The other changed file of the three commits, `tests/unit/governance/test_publication_contract.py` (48 lines added), is not held.

Blocker: D-01 of the PT-Q02 audit (AFS-W4-01) part 1, rated violated, class BLOCKER. The merge guard function `_debt_ruled` took an old Operator ruling citation for a new one (a whitespace variant of the same citation, or a copy of it into the other citation key), so a debt row could be accepted, deferred or lowered without a new ruling. The finding rests on code reading; no test reproducing it at S2 was run by the auditor or by the delegate. The auditor still rated D-01 violated after the second commit (a citation the prior row held in another field, for example `closure_evidence`, counted as new). With the third commit a citation in a ruling key is new only when no field of the prior row holds it, compared in one normalised spelling; negative tests are added. The file is byte-identical at `development`, at `a07699795` and at S2 as reported by the order of this item, so the defect predates the package. It is repaired under AFS-W4-01 (a finding returns to W3 and a new G2) and specification section 1.8a rule 4; it needs no Operator acceptance, and OD-AF-54 is unchanged (D-01 is not part of its list).

### Part 1: paths mapped to a BLOCKER (133)

A path repaired under more than one heading is listed under each.

#### OD-AF-48 ruling 1 (1 paths)

- `intergrax/queueing/providers/kafka/confluent_kafka_message_consumer.py` (`500d5c24fd`)

#### OD-AF-48 ruling 2 (31 paths)

- `applications/attestation_demo/serving/fastapi_router.py` (`858144cf4c`, `db0e0139f4`)
- `applications/dispute_sim_application/serving/fastapi_router.py` (`858144cf4c`, `db0e0139f4`)
- `applications/governed_contractor_application/serving/fastapi_router.py` (`db0e0139f4`)
- `applications/intergrax_assistant_application/serving/fastapi_router.py` (`858144cf4c`, `db0e0139f4`)
- `applications/lab_application/serving/fastapi_router.py` (`858144cf4c`, `db0e0139f4`)
- `applications/legal_application/serving/runtime_bridge.py` (`db0e0139f4`)
- `applications/local_workspace_application/serving/fastapi_router.py` (`db0e0139f4`)
- `applications/poc_template_application/serving/fastapi_router.py` (`858144cf4c`, `db0e0139f4`)
- `intergrax/agents/authoring/acp_run.py` (`a0c0f4f2a9`)
- `intergrax/agents/authoring/runtime_tool_helpers.py` (`a0c0f4f2a9`)
- `intergrax/agents/run_environment.py` (`a0c0f4f2a9`)
- `intergrax/applications/_shared/harness_task_routes.py` (`858144cf4c`, `db0e0139f4`)
- `intergrax/applications/_shared/runtime_config_bridge.py` (`a0c0f4f2a9`)
- `intergrax/applications/harness/lab_fastapi.py` (`858144cf4c`, `db0e0139f4`)
- `intergrax/debug/app.py` (`858144cf4c`)
- `intergrax/fastapi_core/app_factory.py` (`858144cf4c`)
- `intergrax/fastapi_core/errors/untrusted_task_state.py` (`858144cf4c`)
- `intergrax/fastapi_core/runs/router.py` (`0babbcf607`, `858144cf4c`, `a0c0f4f2a9`, `db0e0139f4`, `5f15ef377e`)
- `intergrax/runtime/attestation/boundary_emitter.py` (`a0c0f4f2a9`)
- `intergrax/runtime/human/pause.py` (`0babbcf607`)
- `intergrax/runtime/interactions/adapter_contract.py` (`db0e0139f4`)
- `intergrax/runtime/interactions/adapters/lab_json_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/interactions/adapters/slash_command_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/interactions/adapters/teams_activity_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/interactions/router.py` (`858144cf4c`)
- `intergrax/runtime/nexus/agents/runtime_request_bridge.py` (`a0c0f4f2a9`)
- `intergrax/runtime/nexus/context/uaep_assemble.py` (`a0c0f4f2a9`)
- `intergrax/runtime/task/task.py` (`0babbcf607`, `a0c0f4f2a9`)
- `intergrax/runtime/task/task_metadata_bridge.py` (`0babbcf607`, `a0c0f4f2a9`, `db0e0139f4`, `5f15ef377e`)
- `intergrax/runtime/task/task_run_bridge.py` (`5f15ef377e`)
- `intergrax/scaffold/canonical_host_templates.py` (`db0e0139f4`, `158f400850`)

#### OD-AF-48 ruling 3 (12 paths)

- `applications/legal_application/tests/host/test_legal_runs_tenant_binding.py` (`22b82d37a6`)
- `intergrax/fastapi_core/runs/default_service.py` (`22b82d37a6`)
- `intergrax/fastapi_core/runs/router.py` (`22b82d37a6`, `5f15ef377e`)
- `intergrax/fastapi_core/runs/service.py` (`22b82d37a6`)
- `intergrax/fastapi_core/runs/store_base.py` (`22b82d37a6`)
- `intergrax/fastapi_core/runs/store_memory.py` (`22b82d37a6`)
- `intergrax/fastapi_core/runs/store_runtime.py` (`22b82d37a6`)
- `intergrax/runtime/interactions/adapters/lab_json_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/interactions/adapters/slash_command_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/interactions/adapters/teams_activity_adapter.py` (`5f15ef377e`)
- `intergrax/runtime/task/task_metadata_bridge.py` (`5f15ef377e`)
- `intergrax/runtime/task/task_run_bridge.py` (`22b82d37a6`, `5f15ef377e`)

#### OD-AF-48 ruling 4 (12 paths)

- `intergrax/applications/_shared/harness_task_routes.py` (`ee936c2aa9`, `fcf6743849`)
- `intergrax/contracts/execution_continuation.py` (`18ff416da5`)
- `intergrax/debug/router.py` (`fcf6743849`)
- `intergrax/runtime/events/runtime_event_metric_scope.py` (`7f1bb9865c`)
- `intergrax/runtime/execution/debug_lab_nexus_loop.py` (`6750c54641`)
- `intergrax/runtime/execution/host_task.py` (`ee936c2aa9`, `6750c54641`, `fcf6743849`)
- `intergrax/runtime/execution/orchestration.py` (`ee936c2aa9`)
- `intergrax/runtime/human/pause.py` (`49a28d035e`, `ee936c2aa9`, `6750c54641`, `fcf6743849`, `7f1bb9865c`, `18ff416da5`)
- `intergrax/runtime/nexus/nexus_loop.py` (`fcf6743849`, `7f1bb9865c`)
- `intergrax/runtime/nexus/orchestration/hitl_runner.py` (`e52681cd7a`)
- `intergrax/runtime/nexus/orchestration/intake_runner.py` (`fcf6743849`, `7f1bb9865c`, `18ff416da5`)
- `intergrax/runtime/nexus/orchestration/long_running_bridge.py` (`ee936c2aa9`, `fcf6743849`, `7f1bb9865c`)

#### OD-AF-48 ruling 5 (27 paths)

- `applications/lab_application/README.md` (`012401bcf7`, `163e2082c8`, `48ecb35ffa`)
- `applications/lab_application/host/factory.py` (`012401bcf7`, `163e2082c8`, `48ecb35ffa`, `58d0df9895`)
- `applications/lab_application/host/run_tenant_gate.py` (`163e2082c8`, `48ecb35ffa`)
- `applications/lab_application/host/settings.py` (`012401bcf7`, `48ecb35ffa`)
- `applications/lab_application/host/wiring.py` (`012401bcf7`, `48ecb35ffa`)
- `applications/lab_application/serving/fastapi_router.py` (`48ecb35ffa`)
- `intergrax/applications/_shared/environment_wiring.py` (`48ecb35ffa`)
- `intergrax/applications/_shared/harness_host_runtime.py` (`48ecb35ffa`)
- `intergrax/queueing/providers/document_store/document_store_task_queue.py` (`1ebfa861df`, `5508b7b932`)
- `intergrax/runtime/codecraft/autonomous_work_adapter.py` (`88d3b89810`)
- `intergrax/runtime/codecraft/ownership.py` (`88d3b89810`)
- `intergrax/runtime/nexus/orchestration/run_artifact_bundle_builder.py` (`012401bcf7`, `163e2082c8`)
- `intergrax/runtime/nexus/orchestration/workspace_cleanup.py` (`012401bcf7`, `163e2082c8`)
- `intergrax/runtime/nexus/tools/invoker.py` (`88d3b89810`)
- `intergrax/runtime/sandbox/manager.py` (`012401bcf7`)
- `intergrax/runtime/sandbox/session_tenant.py` (`88d3b89810`)
- `intergrax/runtime/workspace/manager.py` (`163e2082c8`)
- `intergrax/tools/core/run_tenant_handler.py` (`88d3b89810`)
- `intergrax/tools/execution_models.py` (`88d3b89810`)
- `intergrax/tools/providers/codecraft/handlers.py` (`88d3b89810`)
- `intergrax/tools/providers/sandbox/USAGE.md` (`88d3b89810`, `012401bcf7`)
- `intergrax/tools/providers/sandbox/_session.py` (`88d3b89810`)
- `intergrax/tools/providers/sandbox/extended_handlers.py` (`88d3b89810`)
- `intergrax/tools/providers/sandbox/extended_service.py` (`88d3b89810`)
- `intergrax/tools/providers/sandbox/handlers.py` (`88d3b89810`)
- `intergrax/tools/providers/sandbox/service.py` (`88d3b89810`)
- `intergrax/tools/registry/wiring.py` (`88d3b89810`)

#### OD-AF-48 ruling 6 (14 paths)

- `intergrax/contracts/idempotency_store.py` (`ec7d72081f`)
- `intergrax/distributed/providers/redis_idempotency_store.py` (`ec7d72081f`)
- `intergrax/queueing/contracts/message_producer.py` (`3985a4325c`)
- `intergrax/queueing/providers/broker_worker_base.py` (`b54d2562f4`, `ec7d72081f`)
- `intergrax/queueing/providers/kafka/confluent_kafka_message_consumer.py` (`b5d07fabfb`)
- `intergrax/queueing/providers/kafka/confluent_kafka_message_producer.py` (`3985a4325c`)
- `intergrax/queueing/providers/kafka/kafka_delivery.py` (`b5d07fabfb`, `b54d2562f4`)
- `intergrax/queueing/providers/kafka/kafka_worker.py` (`b5d07fabfb`, `b54d2562f4`, `ec7d72081f`, `271cecef4c`, `3985a4325c`)
- `intergrax/queueing/task_index.py` (`ec7d72081f`, `271cecef4c`)
- `intergrax/queueing/worker/execution.py` (`b54d2562f4`, `ec7d72081f`)
- `intergrax/queueing/worker/registry.py` (`b54d2562f4`)
- `intergrax/runtime/execution/attempt_lifecycle/persistence.py` (`271cecef4c`)
- `intergrax/runtime/execution/execution_terminal/persistence.py` (`ec7d72081f`)
- `intergrax/runtime/tools/sqlite_idempotency_store.py` (`ec7d72081f`)

#### OD-AF-48 ruling 7 (37 paths)

- `agents/lab/mock_agents.py` (`273621a996`)
- `applications/README.md` (`09a25096ed`)
- `applications/lab_application/README.md` (`922904d930`)
- `applications/legal_application/host/wiring.py` (`25c0df5c58`)
- `applications/local_workspace_application/host/host_runtime_composition.py` (`5dc24fd828`)
- `applications/local_workspace_application/host/indexing_governance.py` (`5dc24fd828`)
- `applications/local_workspace_application/tests/_vendor_knowledge_e2e_plugin.py` (`19419ef153`)
- `applications/local_workspace_application/tests/workspaces/test_slack_connected_source_end_to_end.py` (`d61a2f21e1`)
- `applications/local_workspace_application/tests/workspaces/test_source_candidate_intake.py` (`3715e736fe`)
- `intergrax/agents/authoring/stub_llm.py` (`52590f4fe3`)
- `intergrax/applications/_shared/collaborative_operation_governance_provisioning.py` (`5dc24fd828`, `1f03bf8adc`)
- `intergrax/applications/_shared/package_wiring.py` (`10e92d61c2`)
- `intergrax/applications/cli/apps.py` (`3d3d75d1a2`, `06387df5d6`)
- `intergrax/applications/cli/envs.py` (`3d3d75d1a2`, `06387df5d6`)
- `intergrax/applications/cli/product_catalog.py` (`06387df5d6`)
- `intergrax/autonomous_work/worker_recovery_governed_fulfillment_composition.py` (`57a4b66a21`)
- `intergrax/collaborative_work/repository.py` (`fc44932d4a`)
- `intergrax/integrations/_shared/in_memory_document_store.py` (`9a172b9a79`)
- `intergrax/integrations/_shared/speech_integration_bridge.py` (`74337db7a2`)
- `intergrax/integrations/providers/graph_store/arangodb/__init__.py` (`6659cfc744`)
- `intergrax/integrations/providers/graph_store/neptune/__init__.py` (`6659cfc744`)
- `intergrax/integrations/providers/graph_store/orientdb/__init__.py` (`6659cfc744`)
- `intergrax/integrations/providers/relational_store/postgresql/session.py` (`f29167ef62`)
- `intergrax/integrations/providers/vector_store/qdrant/index_administration.py` (`4bad16023d`)
- `intergrax/rag/embedding/providers/device_availability.py` (`0dfd0aec2a`)
- `intergrax/rag/retrieval/retrieval_result.py` (`52590f4fe3`)
- `intergrax/runtime/architecture/retrieval_security.py` (`0464b3c4b3`, `52590f4fe3`)
- `intergrax/runtime/architecture/retrieval_security_wiring.py` (`0464b3c4b3`, `52590f4fe3`)
- `intergrax/runtime/execution/worker_recovery_governed_fulfillment_composition.py` (`57a4b66a21`)
- `intergrax/runtime/nexus/context/context_builder.py` (`52590f4fe3`)
- `intergrax/scaffold/build_deploy_doc.py` (`09a25096ed`)
- `intergrax/scaffold/new_agent.py` (`7108a1c598`, `52590f4fe3`)
- `intergrax/tools/execution_models.py` (`5aaa4f56b7`)
- `intergrax/websearch/capture/service.py` (`4a99d142f3`)
- `pyproject.toml` (`1876b8c4f9`)
- `scripts/maintenance/check_rag_catalog_poisoning_defense.py` (`10876e4769`, `52590f4fe3`)
- `scripts/observer/obs_lifecycle.py` (`782fe98ff8`)

#### OD-AF-49 ruling 1 (2 paths)

- `intergrax/runtime/architecture/retrieval_security.py` (`0464b3c4b3`)
- `intergrax/runtime/architecture/retrieval_security_wiring.py` (`0464b3c4b3`)

#### AFS-G2-01 closed list: impact map coverage gate (2 paths)

- `intergrax/platform/enterprise_audit/data/changed_since_impact_map.v1.json` (`12a4042867`, `e3f3b16b2f`)
- `intergrax/platform/enterprise_audit/impact_map.py` (`12a4042867`, `e3f3b16b2f`)

#### FRZ-BND-03 (2 paths)

- `intergrax/applications/cli/doctor_diff_app.py` (`06387df5d6`)
- `intergrax/applications/cli/doctor_health_app.py` (`06387df5d6`)

#### DF-081 (2 paths)

- `intergrax/runtime/sandbox/manager.py` (`7e32996249`)
- `intergrax/runtime/sandbox/session.py` (`7e32996249`)

#### DF-097 (3 paths)

- `applications/legal_application/.env.example` (`14a9e07a47`)
- `applications/legal_application/README.md` (`14a9e07a47`)
- `applications/legal_application/docs/BUILD_AND_DEPLOY.md` (`14a9e07a47`)

#### DF-115 (5 paths)

- `intergrax/runtime/execution/suspended_operation/hitl_resume_claim_preparation.py` (`8f22371805`)
- `intergrax/runtime/human/pause.py` (`8f22371805`)
- `intergrax/runtime/nexus/orchestration/graph_runner.py` (`8f22371805`)
- `intergrax/runtime/nexus/orchestration/intake_runner.py` (`8f22371805`)
- `intergrax/runtime/nexus/orchestration/internal_continuation_orchestration.py` (`8f22371805`)

#### DF-117 (1 paths)

- `intergrax/debug/router.py` (`1061459aa1`)

Evidence for the changes the delegate accepted on the orchestrator's residue check:

- `package_wiring.py` (`10e92d61c2`): three nodes of `test_gr10_r13_r3_production_host_reliability_adoption.py` red with `asyncio.run() cannot be called from a running event loop` in runs 51107300416 and 51118642026, absent from the next run log; OD-AF-48 ruling 7.
- `doctor_diff_app.py`, `doctor_health_app.py` (`06387df5d6`): at the previous G2 both loaded a Tier-3 module by name from Tier-0 (FRZ-BND-03); the same commit adds the gate `test_tier0_names_no_top_level_tier2_tier3_module`. The violation was not re-run here.
- Hunk of `f89abcaa30` on `intake_runner.py`: return annotation of `_continuation_identity`, a method added by the OD-AF-48 ruling 4 repair `fcf6743849`; it completes that repair.
- Hunk of `a22387f89a` on `legal_application/host/wiring.py`: restores the CRLF line endings that `25c0df5c58` changed; no net change since the previous G2, so no BLOCKER is needed.

### Part 2: covered by OD-AF-49 ruling 2 (accepted limitation)

The hunks of `8600a0faf0` and `912dd14fa1` on `applications/USAGE.md`, `applications/legal_application/README.md`, `applications/local_workspace_application/README.md` and `applications/research_application/README.md`. All four are also named in part 3.

### Part 3: accepted by the Operator in OD-AF-54

The 14 paths:

- `scripts/governance/arch_freeze_counters.py`
- `scripts/governance/arch_freeze_ladder_check.py`
- `scripts/governance/verify_arch_freeze_plan_traceability.py`
- `intergrax/runtime/hooks/parity.py`
- `applications/USAGE.md`
- `applications/legal_application/host/README.md`
- `applications/local_workspace_application/README.md`
- `applications/local_workspace_application/docs/BUILD_AND_DEPLOY.md`
- `applications/local_workspace_application/docs/README.md`
- `applications/local_workspace_application/docs/product/QUICKSTART.md`
- `applications/local_workspace_application/docs/product/USER_JOURNEY.md`
- `applications/local_workspace_application/docs/proof/LKW_PLATFORM_PROOF.md`
- `applications/research_application/README.md`
- `applications/research_application/docs/BUILD_AND_DEPLOY.md`

Hunks without a BLOCKER on mapped paths, and what covers each:

- `applications/legal_application/README.md` (mapped by DF-097): `d7cddf98da` by OD-AF-54; `8600a0faf0`, `912dd14fa1` by OD-AF-49 ruling 2 and OD-AF-54.
- `applications/legal_application/docs/BUILD_AND_DEPLOY.md` (mapped by DF-097): `d7cddf98da` by OD-AF-54.
- `intergrax/runtime/architecture/retrieval_security_wiring.py` (mapped by the repair `0464b3c4b3`): `912dd14fa1` by OD-AF-54.
- `applications/legal_application/host/wiring.py`: `a22387f89a`, part 1 evidence above.
- `intergrax/runtime/nexus/orchestration/intake_runner.py`: `f89abcaa30`, part 1 evidence above.

`pyproject.toml` also had eight commits of dependency bumps and their reverts with no net effect; `uv.lock` is unchanged since the previous G2.

## Other effects of the pin

The R re-bind (RB-2), FCS and M3 recorded for earlier G2 values are stale for this G2.

## Not decided here

OD-AF-12 (RB-2 activation), the R re-bind, FCS, M3, ENTRY, CLOSED, any PASS claim and any qualification status.

## Re-pin at S3 (AFS-W7-05-P59)

`git diff --stat afa2dc63fd ac333eac83` names the same two files as the change since S2 (`scripts/governance/agent_merge.py`, `tests/unit/governance/test_publication_contract.py`), so the changed-file set of the rule 2 identification is unchanged.

| Command (run by the delegate, detached checkout of S3) | Exit | Result |
| --- | --- | --- |
| `uv run python -m scripts.governance.verify_rw_plan_phase_check3 --pre-g2` | 0 | `CODE_FIX_OWNERSHIP=39/39`, `NAMED_NEGATIVE_TESTS=39/39`, `RED_FIRST_EVIDENCE=COMPLETE`; log sha256 `8270371f7baed5262d677d44d560c6ab80e91b67e7d029dea1456d2859fb58da` |
| `uv run python scripts/governance/arch_freeze_b1_closed_world_inventory.py --strict-certify --output-dir .tmp/proof/afs-g2-pin/s3c/b1` | 0 | `strict_pass=true`, `unresolved_mandatory_pairs=0`, `execution_sha` = S3; summary sha256 `6a398f0952aa9f0c8b9ceb4329716407c1f89503bfec66a0a6197e03ee7c0938` |

| Run at S3 | Conclusion |
| --- | --- |
| [51457388850](https://github.com/jakbuczarnecki/intergrax/actions/runs/51457388850) `ci full` | success |
| [51456259322](https://github.com/jakbuczarnecki/intergrax/actions/runs/51456259322) `pull_request` Regression gate with `governance-fast` | success |
| [51456259188](https://github.com/jakbuczarnecki/intergrax/actions/runs/51456259188) boundary gates | success |

The B4 preflight file was run whole at S3 (506 passed, 2 skipped). Selective requalification (specification 1.8a rule 2), the carry-over of evidence from S2, the run table and the B4 logs are in `AFS_G2_01_CANDIDATE_GATES_RECORD.md`, sections of AFS-W7-05-P59.

## Checks at the head of the pin change

At the pin of S2 (void) they ran at the pin commit `d6aac8f2443ba6d21570d26dc9f5afb127c3da0e`. Both checks are run again at the pushed head and reported in the pull request.

| Command | Exit | Result |
| --- | --- | --- |
| `uv run python scripts/governance/verify_held_path_freeze.py --repo-root . --head HEAD` | 0 | `FREEZE_HOLD: 0 held path(s) changed since 3369b19d159fece383f96c6abb856ae0f4045bf8, 0 without a valid exception` |
| `uv run python scripts/maintenance/check_arch_freeze_manifest_drift.py check --root .` | 0 | `OK: the final manifests of G2 3369b19d159fece383f96c6abb856ae0f4045bf8 match the HEAD tree` |

Tests of the files that read the changed documents, at the same commit, all exit 0: four governance files 195 passed, the manifest drift file 20 passed, two qualification files 13 passed. Files that only name these paths as strings were not run.

Re-pin to S3, run at the pin commit `241454a51c`, both exit 0: `FREEZE_HOLD: 0 held path(s) changed since ac333eac83a428f0db1f986fe63234cfb826320f, 0 without a valid exception`; `OK: the final manifests of G2 ac333eac83a428f0db1f986fe63234cfb826320f match the HEAD tree`. Both are run again at the pushed head.

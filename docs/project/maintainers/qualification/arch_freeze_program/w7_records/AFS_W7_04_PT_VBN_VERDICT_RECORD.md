# AFS-W7-04 VBN independent acceptance (PT-VBN) at M3'

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-04).

## Subject

M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412` (OD-AF-14A). The dossier is `AFS_W5_10_VBN_DOSSIER_FINAL.md`.

## Audit history

- The first independent audit gave 2/7 PASS: 2.1 and 2.3 passed.
- 2.5 and 2.6 lacked replays at M3'.
- 2.2, 2.4 and 2.7 lacked Operator rulings.

## Replays at M3'

Run in a worktree checked out exactly at `4ca3faaa`, after `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (as in `enterprise-audit-nightly.yml` l.31).

- EBH-5 reachability, behavioral_proofs and package_c: 74 passed, 0 skipped, exit 0 (`AFS_W7_04_evidence/ebh5_replay_m3prime.txt`).
- 12 ENT VBN acceptance modules with `ENT_AUDIT_X_SEMANTIC=1`: 12 passed, exit 0 (`AFS_W7_04_evidence/ent_vbn_semantic_m3prime.txt`).

Two earlier attempts were environment failures and were superseded:

- The first was a pytest `-p no:cacheprovider` config error in which no tests ran.
- The second lacked the extras (duckdb missing), with 1 failure in each suite.

## Operator rulings

OD-AF-26 R1-R5: [`operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md`](../operator_decisions/OD-AF-26-W7-04-VBN-RULINGS-2026-12-19.md). Merge commit `271e347f` (PR #2206).

## Independent re-audit verdict

Independent read-only igx-reviewer (not a producer of the dossier), 2026-12-19: `AFS_W7_04_evidence/PT_VBN_INDEPENDENT_VERDICT.md`.

| Artefact | Verdict | Key evidence | Remaining gap |
|---|---|---|---|
| 2.1 Inventory | PASS | test_ebh5_q03_unclassified_zero (test_ebh_5_l2_integrity_gates.py:65) green at M3'; VBN-INVENTORY-DRIFT and ENT-A-VBN-01 green in FREEZE run 50449062897; vbn_domains.v1.json 31 domains (25 QUALIFIED, 6 N/A with evidence), inventory_error_count 0 | none |
| 2.2 Hardcoding | PASS (C1) | PROHIBITED unresolved = 0 (test_ebh6_prohibited_unresolved_zero in FREEZE run, semantic replay, L3); A4-018 fixed: ollama imported only under intergrax/llm_adapters/providers/ (native_ollama_adapter.py:101, ollama_capabilities.py:63, ollama_client.py:24, ollama_vision.py:33), negative gate test_rw_runtime_no_vendor_sdk_outside_providers.py:104; PDC-D3-R019: DEFAULT_MODEL constants N/A (adapter-owned), RAG default embedding fails closed (rag/embedding/registry/profile.py:58-62), LLMProfile.lab() fallback (llm_profile.py:108-110, llm_routing_wiring.py:108) out of scope by OD-AF-26 R3 (DF-055); A4-035/A4-036 fail closed (runtime/capacity/production_adapters.py:115-119, applications/_shared/queue_worker_wiring.py:167-170) | VBN-SILENT-FALLBACK gate does not detect the lab() fallback (DF-055); test_ebh_5_proof_integrity_gates.py not run at M3' (not required by acceptance l.46) |
| 2.3 Matrix | PASS | VBN-REPLACEABILITY-MATRIX 8 passed; test_ebh5_q06 and q07 green at M3'; RPL-H rows QUALIFIED only via green proof nodes (_vendor_backend_inventory.py:138-154) | EBH-7 overlay (_ebh7_terminal_inventory_overlay.py:28-32) still marks the two INTERNAL rows promise=yes; R5 withdrawal is in the record only |
| 2.4 Fixed substrates | PASS (C1, C2) | 5 existing records plus R1/R2 ratified as scoped. R1 matches code: only instance guard hosting/instance/file_guard.py:400 wired at runner.py:174; default SINGLE_INSTANCE (policies.py:348); MULTI_INSTANCE opt-in with non-exclusive guard (runner.py:172-173), outside the claim. R2 matches code: graph_store_bootstrap.py:25-26 and rag_stack_bootstrap.py:101-116 fall back to process-local InMemoryGraphStore (inmemory_graph_store.py:47). The 6 partial-promise concerns are covered by EBH-7 conversational-lab and single-slug-slice substrates with green proofs | C2 recording corrections: (a) runtime-sqlite-persistence-bundle scope_paths glob intergrax/agents/persistence/*sqlite* matches nothing and globs miss 4 of 10 concern files (runtime/long_running/store.py, runtime/human/store.py, agents/persistence/checkpoint_store.py, compensation_queue_store.py); ratified against concern-ID vendor paths (_runtime_platform_concerns.py:109-208) instead; (b) R1 states no review policy; (c) R2 names no code paths, bound to the paths above; R2 default also applies on PRODUCT when graph_rag_enabled and no store is bound |
| 2.5 Reachability | PASS | Replay (A) reachability gates green, 0 skipped (EDER-D-0219 skip no longer occurs); VBN-REACHABILITY 86 passed, VBN-SHADOW-SELECTION 18 passed in the FREEZE run; sandbox providers not claimed (OD-AF-18) | none |
| 2.6 Behavioral | PASS | All 56 registry nodes green at M3': 53 in replay (A), relational_store package_c_v2 half in VBN-REACHABILITY, agent.effective_profile and tool.marketplace_activation in ENT-A-PLG-01..03; VBN-OBS-OPS-COUPLING green; L3 replay run 50340215596 757 passed 0 failed | L3 JUnit (9 skipped) not inspected by the auditor |
| 2.7 Rollup + SQLite annex | PASS (C1) | Semantic replay 12/12; FREEZE 91/91, 0 findings; PROHIBITED unresolved = 0; promised-unqualified = 0 derived from code (every promised row has a green proof node or overlay ratification: 6 fixed, 2 internal withdrawn by R5); 54 SQLite touchpoints closed-world (test_ebh5_q09 green, test_ebh6_exit_sqlite_annex_accountability in L3); annex Q7 closed by R1/R2 plus 2.4; Q8(a)/(c) narrowed by R1; V-01..V-04 accepted by R4 | no executed counter for promised-unqualified; Q8(b) DIST-SCALE-X envelope (#2172/#2173) not re-read |

Final line:

> PT-VBN VERDICT: 7/7 PASS 4ca3faaa6c935424ecfb4ac027ae6222317cb412

## Condition C1

**MET.** PR #2206 (OD-AF-26) was merged unchanged at head `1a266c5c` (merge commit `271e347f`).

## Condition C2: recording corrections for 2.4

Recorded here because the register and test files are frozen after M3 (I-2).

(a) The `runtime-sqlite-persistence-bundle` scope_paths glob `intergrax/agents/persistence/*sqlite*` matches nothing. The globs miss 4 of the record's 10 concern files:

- `intergrax/runtime/long_running/store.py`
- `intergrax/runtime/human/store.py`
- `intergrax/agents/persistence/checkpoint_store.py`
- `intergrax/agents/persistence/compensation_queue_store.py`

The ratification binds to the concern-ID vendor paths in `tests/qualification/ebh_5/_runtime_platform_concerns.py:109-208`.

(b) Review policy for R1: re-review on any change to `intergrax/hosting/instance/file_guard.py`, the instance policy default or a SQLite touchpoint, or on any multi-instance claim.

(c) R2 code paths:

- `intergrax/rag/graph/bootstrap/graph_store_bootstrap.py:25-26`
- `intergrax/rag/bootstrap/rag_stack_bootstrap.py:101-116`
- `intergrax/rag/graph/providers/inmemory_graph_store.py:47`

The R2 default also applies on PRODUCT when graph_rag_enabled is set and no store is bound.

## Recorded gaps (non-blocking)

- VBN-SILENT-FALLBACK does not detect the `lab()` fallback (DF-055).
- The EBH-7 overlay still marks the two INTERNAL rows promise=yes; R5 lives in the record only.
- No executed counter exists for promised-unqualified.
- Q8(b) was not re-read.
- The L3 JUnit (9 skipped) was not inspected by the auditor.

## sha256 of evidence files

All files are under `AFS_W7_04_evidence/`, copied verbatim.

| file | bytes | sha256 |
|---|---|---|
| PT_VBN_INDEPENDENT_VERDICT.md | 4691 | f94afdb06f408ef95c03c016a6ba79e76a5bd2a84ac077c0c8aaa0f42a1b04de |
| ebh5_replay_m3prime.txt | 529 | 392140298edaf6c797770bae8ae1e9ba368886ac26d9582f286e04467ca46a33 |
| ent_vbn_semantic_m3prime.txt | 398 | 80f70567715c3a3f0c455ac6f5633a0e12d56671a9bd986abe68a4fb048fa16d |

## Acceptance

**MET.** 7/7 verdicts PASS. Q2 independence: the auditor is distinct from ECAP-2C, PT-Q02 and W8.

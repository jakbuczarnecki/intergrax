# Preparation read at the candidate head of repair package 2 (not a verdict)

Package WP-D2: families STA (8 rows) and TRC (12 rows).

- Head read: `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548` (branch `afs-final-repair-package-2`, pull request 2317, open, not merged, not pinned).
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- This auditor made no read at G2. "Result at G2" below is the last recorded verdict, at `9d91c8120c83b6de36e1d7f164f78e351ee97002` (20 PASS after leg 2). Both deltas are mapped: `9d91c812..f8085e40` (D1) and `f8085e40..S` (D2).
- Nothing here counts until a verdict at a pinned M3. No status, register or checklist is changed. The candidate head is expected to move before the pin; that delta is not read here.

## Point 2: rows that would fail at G2

| Row | Fact | Still true | file:line | Closing action | Held path |
| --- | --- | --- | --- | --- | --- |
| none | no row of this package is rated as failing | n/a | n/a | n/a | n/a |

## Delta that reaches the package

- D1: plugin provenance admission in application wiring, tool and execution registries and policy loaders (discovery is now closed for a fail-closed host); connected source and vendor knowledge composition; document parser changes. Read by filtered diff: the lines read add admission parameters or reformat.
- D2: capacity names made backend neutral (`runtime/capacity/control_plane_governance.py`, `governed_capacity_mutation.py`, `production_adapters.py`, `queue_depth.py`, `contracts/scaling_policy.py`); trusted redrive bindings moved from `contracts/external_operation_redrive_trusted_effect_contracts.py` to `runtime/external_operations/redrive_trusted_effect_bindings.py`, with `assert_supplied_contract_matches_bound_identity` moved there from `contracts/external_operation_redrive_effect_binding.py` (same checks); KV durability enum members renamed (`distributed/contracts/kv_store.py`, contract otherwise unchanged); web search default providers resolved through the integration registry; observability and document parser neutrality edits.
- Not changed in D1 or D2 (by path list): checkpoint, execution lineage, reconstruction, events, task memory, human, decision, governance runtime, transport adapters, debug receipts.

## Point 3: row results

"Run A" = `tests/qualification/state_x` run by this auditor at `S` in a clean detached worktree: 747 passed, 0 failed, 6 skipped (1 baseline worktree absent, 5 `redis` module absent). "Run B" = `tests/qualification/trace_x`, same tree: 743 passed, 0 failed, 0 skipped. "CI" = run 51717038298 at `S`: unit shards succeeded; the run failed only in the two governance jobs; `pt-b01-qualification` was skipped.

| Row | At G2 | At S | Places read | Reason | Confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| STA-01 | PASS | WOULD PASS | D1, D2 path lists; run A | moved and new modules; closed-world discovery and single-owner nodes pass | state_x run on the M3 tree |
| STA-02 | PASS | WOULD PASS | same | duplicate semantic store and unclassified candidate nodes pass | state_x run |
| STA-03 | PASS | WOULD PASS | diff of `kv_store.py`, `redis_kv_store.py`; run A | enum member names and docstrings only; no change to compare-and-set; Redis nodes skipped as module is absent | state_x run; state whether the 5 Redis skips are accepted |
| STA-04 | PASS | WOULD PASS | diff of `control_plane_governance.py`, lab router; run A | tenant resolver methods and scope string renamed, the tenant binding check is kept; debug receipt code not touched | state_x run; `tests/unit/debug/test_afs_w7_05_receipt_tenant_scope.py` |
| STA-05 | PASS | WOULD PASS | diffs of capacity revision tokens and redrive bindings | revision token prefixes renamed, checks identical; a token with an old prefix is rejected, not accepted | state_x run; unit shards |
| STA-06 | PASS | WOULD PASS | D1 memory and context wiring (filtered diff); CI | provenance parameters and strict posture discovery gate; persistence selection not changed in the lines read; named unit nodes are in shards that succeeded | unit shards on M3 |
| STA-07 | PASS | WOULD PASS | D1 policy loaders; D2 durability rename; run A | admission of policy plugins added; no persistence change; no code in `intergrax`, `applications` or `agents` parses the renamed mechanism values | state_x run |
| STA-08 | PASS | untouched: no checkpoint or identity minting path in D1 or D2; run A passes | path lists | | state_x run |
| TRC-01 | PASS | untouched: reconstruction and context builder not in D1 or D2 | path lists; run B | trace_x passes, closed-world gates included | trace_x run at M3 |
| TRC-02 | PASS | untouched: lineage and child admission not in D1 or D2 | path lists; run B | trace_x passes, closed-world gates included | trace_x run |
| TRC-03 | PASS | WOULD PASS | D1 `runtime/nexus/tools` diff; D2 `websearch_executor.py`; run B | plugin admission added to tool registries; no change to invocation trace emission in the lines read | trace_x run |
| TRC-04 | PASS | WOULD PASS | D2 redrive and provider changes; run B | governed boundary event contract not changed; provider renames and descriptions only | trace_x run |
| TRC-05 | PASS | WOULD PASS | D1 `host_runtime_config.py`; run B | admission only; model call and context attribution code not changed | trace_x run |
| TRC-06 | PASS | WOULD PASS | capacity and redrive diffs; run B | authorization boundary calls kept under new names; mutation type and resource type strings renamed | trace_x run; unit shards (capacity) |
| TRC-07 | PASS | WOULD PASS | D1 policy loaders; run B | admission only; revision provenance code not changed | trace_x run |
| TRC-08 | PASS | untouched: profile revision admission and binding not in D1 or D2 | path lists; run B | trace_x passes, closed-world gates included | trace_x run |
| TRC-09 | PASS | WOULD PASS | capacity `resume_*` renames, redrive move; run B | restart and resume inventory parity is decided by the trace_x gates | trace_x run |
| TRC-10 | PASS | untouched: terminal producers not in D1 or D2 | path lists; run B | trace_x passes, closed-world gates included | trace_x run |
| TRC-11 | PASS | WOULD PASS | D1 wiring; D2 registry resolution; run B | configured execution path inventory parity is decided by the trace_x gates | trace_x run |
| TRC-12 | PASS | untouched: transport adapters not in D1 or D2 | path lists; run B | trace_x passes, closed-world gates included | trace_x run |

## Facts that would by themselves fail a row at S

None found for this package.

The list is complete within these bounds: the two path lists, run A, run B and the diffs named above. Not read: documentation changes of the delta beyond a search for the removed symbol names, the body of the D1 connected source and vendor knowledge changes, and the whole of each D1 wiring diff (read filtered).

## Fingerprint pins these rows depend on

None. A search of `tests/qualification/state_x` and `trace_x` at `S` finds no reference to the changed or moved production files other than an import of the unchanged `DistributedKVStore` contract. No node of this package is in `roadmap_replay_x` or `ebh_7`.

## Limits

- Deferred finding notes, implementer notes and the known facts list were used as pointers only.
- The open Operator points (COMPAT-X hit on `integrations/contracts/document_parser.py`; scope and RESIDUAL points) carry no rating of this package.
- Capacity pending authorizations persisted before the rename carry old revision tokens and scopes and cannot be resumed afterwards. This is an upgrade compatibility matter, not a criterion of a row of this package.

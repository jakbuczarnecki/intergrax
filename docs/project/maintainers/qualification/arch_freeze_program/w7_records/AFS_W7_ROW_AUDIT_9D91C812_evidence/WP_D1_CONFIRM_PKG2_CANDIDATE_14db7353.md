# Confirmation of the second repair set at the candidate head (not a verdict)

Work package WP-D1 (FRZ-EXE, FRZ-GOV, FRZ-REC; 27 rows). Item AFS-W7-05-P177. Independent row auditor.

This read counts for nothing until a verdict is stated at a pinned M3. It rates no open Operator point.

## Head

- Read at `S2 = 14db7353cbb8aa74cf25cd76210d3f368e660809` (branch `afs-final-repair-package-2`, pull request 2317,
  not merged, not pinned). The branch head equalled `S2` when this file was written.
- Delta read: `S..S2`, with `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548`. It holds three units of the second
  repair set (log search capability, web search provider selection, document names) and one unit of a third one
  (composition manifest marks).

## Point 2: facts named at S as failing a row

| Row | Fact label | Still true | File and line |
|---|---|---|---|
| none (none was named at `S`) | - | - | - |

No fact that by itself would fail one of the 27 rows at `S2` was found, within the limits below.

## Changed paths of S..S2 against the rows

- `intergrax/integrations` observability contract and Elasticsearch / OpenSearch providers, and
  `intergrax/tools/providers/observability`: a typed log search capability; a backend without it is refused. No
  execution, authorization or recovery path changed.
- `intergrax/websearch` and `integrations/registry/web_search_resolution.py`: default provider construction, the
  `enable_*` flags and the silent skip are removed; a missing selection raises `ValueError`; a failing selected
  provider now fails the search. No construction of `WebSearchExecutor` was found outside its tests; the runtime
  receives a host-supplied instance (`runtime/execution/agent_runtime_context.py`, lines 366-369), and that file did
  not change. The LangChain compatibility gate asserts `add_messages` on the changed node module; the name is still
  there (`langgraph_nodes.py:15`).
- `scripts/maintenance/check_arch_freeze_manifest_drift.py` (held path) and its test: the composition manifest reads
  later facts from the residual document. No row of this package cites the composition manifest.
- Documents (`docs/project/architecture`, `docs/project/technical`, one capability review): symbol and import names.
  No changed file is named by the verdict, by the read at `S` or by a FRZ-EXE, FRZ-GOV or FRZ-REC checklist row.
  Nothing under `docs/project/maintainers` changed.
- Tests: the public contract boundary gate (EBH-2A, one expression rewritten) and the observability, web search and
  manifest drift unit tests. None is a test file the verdict names.
- Nothing changed under `agents/`, `applications/`, `intergrax/runtime`, `intergrax/queueing`, `tests/qualification`,
  `governance` or `.github`. No file under `tests/qualification` or `testing_support` names a changed product or
  script path.

## Point 3: all 27 rows

"At S" is the result of the read at `S`; "untouched" there means the verdict PASS was carried. "At M3" for every row:
green `ci full` on the M3 product tree (the row's unit nodes), the row's qualification runs where its evidence is
under `tests/qualification`, and the checklist citation refresh (document record).

| Row | Result at S | Result at S2 | Places read | Reason | Confirm at M3 in addition |
|---|---|---|---|---|---|
| FRZ-EXE-01 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | launcher and authorization nodes |
| FRZ-EXE-02 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-EXE-03 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | EBH-4 and EBH-2B gates; `harness_01` Nexus import inventory |
| FRZ-EXE-04 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-EXE-05 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | child admission nodes |
| FRZ-EXE-06 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-EXE-07 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | EE-B1.3 and SCHED-01 gates |
| FRZ-GOV-01 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-GOV-02 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | capacity governance nodes |
| FRZ-GOV-03 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | child authority policy nodes |
| FRZ-GOV-04 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | child authority policy nodes |
| FRZ-GOV-05 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | capacity stale-state nodes |
| FRZ-GOV-06 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | capacity HITL nodes, invariant 27 |
| FRZ-GOV-07 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-GOV-08 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | P5-R1 provenance nodes |
| FRZ-GOV-09 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | pluginability and admission nodes |
| FRZ-GOV-10 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | GR-12 runs, `test_ecp_control_plane_governance.py`, control-plane mutation policy nodes |
| FRZ-REC-01 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-02 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-03 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-04 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-05 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-06 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | KV durability nodes |
| FRZ-REC-07 | WOULD PASS | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | redrive nodes under `tests/unit/runtime/external_operations` |
| FRZ-REC-08 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-09 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |
| FRZ-REC-10 | untouched | untouched by S..S2: result at S stands | path list | no path of the row's surface changed | - |

## Checks made at S2

- The 47 test files that the verdict at `9d91c8120c83b6de36e1d7f164f78e351ee97002` names are present and unchanged
  since that commit; 194 test names it quotes resolve; all 70 proof nodes of the GR-12 catalog resolve.
- Pull request 2317 checks at `S2`: `held-path-freeze` and `arch-freeze-manifest-drift` fail (pin-time items, rated by
  no row here); `boundary-gates`, `ci-smoke`, `adas-tests`, `governance-changes`, `governance-policy-pin`, `rag-gate`,
  `ent-audit-pr-gate` and `enterprise-debt-register` pass; the remaining jobs are skipped, so `ci full` is not shown
  by these checks.

## Limits

- No test was run and nothing was executed from the `S2` tree. No row needed a run to be read.
- The provider internals of the log search and web search changes were mapped by path, by caller search and by the
  diffs of the contract and resolution modules, not reviewed for their own correctness.
- Document changes were screened for statements about execution, governance and recovery, not proofread.
- The manifest generator was not run; its output at `S2` was not read.
- Statements of the implementers were not used as evidence.

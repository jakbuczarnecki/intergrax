# Confirmation of the second repair set at the candidate head (not a verdict)

Package WP-D2: families STA (8 rows) and TRC (12 rows).

- Head read: `14db7353cbb8aa74cf25cd76210d3f368e660809` (branch `afs-final-repair-package-2`, pull request 2317, not merged, not pinned). Delta from `S = f8aae0177bdcdbaa61a29ed19fac6b20faf94548`, taken from git.
- G2 in force: `f8085e40f474460bf00fa8cc0357d539f4cecd53`.
- Nothing here counts until a verdict at a pinned M3. No status, register or checklist is changed.

## Point 2: facts named at S as failing a row

| Row | Fact label | Still true | file:line |
| --- | --- | --- | --- |
| none | the read at `S` named no failing fact | n/a | n/a |

## Delta that reaches the package

- `tools/providers/observability/service.py`: log search now calls the `LogSearchBackend.search_logs` capability; the Elasticsearch and OpenSearch providers implement it (new `observability_backend/_log_search_wire.py`); a backend without the capability is refused.
- `integrations/registry/web_search_resolution.py`, `websearch/service/websearch_executor.py`, `websearch/integration/langgraph_nodes.py`, `websearch/pipeline/search_and_read.py`: provider selection is explicit; the two default slugs and the silent skip of a provider that cannot be built are removed.
- `scripts/maintenance/check_arch_freeze_manifest_drift.py` and its test, one architecture gate test, observability and web search tests, documentation: no input of a STA or TRC criterion found.

## Point 3: row results

Runs at the candidate, clean detached worktree of this auditor:

- Run A: `tests/qualification/state_x/test_state_x_final_parent.py`, `test_state_x_final_r1_closed_world.py`, `test_state_x_final_r1_r1_soundness.py`: exit 0, 96 passed, 1 skipped (baseline worktree absent).
- Run B: `tests/qualification/trace_x/test_trace_x_p5_r2_closed_world_gates.py`, `test_trace_x_p6_closed_world_gates.py`, `test_trace_x_p5_r1_qualification_gates.py`: exit 0, 143 passed.

| Row | At S | At the candidate | Places read | Reason | Confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| STA-01 | WOULD PASS | WOULD PASS | path list; run A | new module and capability types; single-owner and unclassified-candidate nodes pass | full state_x on M3 |
| STA-02 | WOULD PASS | WOULD PASS | path list; run A | no store added | full state_x |
| STA-03 to STA-08 | WOULD PASS | untouched by S..candidate: result at S stands | path list | no persistence, tenant, staleness, policy or checkpoint path | full state_x; as named in the read at S |
| TRC-01, TRC-02, TRC-08, TRC-10, TRC-12 | WOULD PASS | untouched by S..candidate: result at S stands | path list | no reconstruction, lineage, profile, terminal or transport path | full trace_x |
| TRC-03 | WOULD PASS | WOULD PASS | `observability/service.py`, `websearch_executor.py`; run B | the change is behind the tool handler and in executor construction; no invocation trace emission changed | full trace_x |
| TRC-04 | WOULD PASS | WOULD PASS | provider and resolution diffs | provider calls moved behind a capability and an explicit selection; governed boundary event contract not in the delta | full trace_x |
| TRC-05, TRC-06, TRC-07 | WOULD PASS | untouched by S..candidate: result at S stands | path list; run B | no model call, authorization or policy revision path | full trace_x |
| TRC-09 | WOULD PASS | untouched by S..candidate: result at S stands | path list; run B | no restart or resume path; parity gates pass | full trace_x |
| TRC-11 | WOULD PASS | WOULD PASS | `web_search_resolution.py`, `langgraph_nodes.py`; run B | the selection is supplied by the caller, no silent default or skip; configured execution path parity passes | full trace_x |

## Facts that would by themselves fail a row at the candidate

None found for this package.

## Limits

- Only the closed-world and qualification gate files named above were run at the candidate; the complete state_x and trace_x directories passed at `S` and were not repeated.
- Documentation in the delta was searched for statements on trace and state subjects, not read in full.
- Implementer notes were not used as evidence.

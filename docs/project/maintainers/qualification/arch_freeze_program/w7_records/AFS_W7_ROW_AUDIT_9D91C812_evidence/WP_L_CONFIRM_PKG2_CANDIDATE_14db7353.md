# Confirmation of the second repair set at the candidate head (not a verdict)

Work package WP-L, family PRD (FRZ-PRD-01..12). Item AFS-W7-05-P186. This read counts for nothing until a verdict is stated at a pinned M3.

- Candidate head, S2: `14db7353cbb8aa74cf25cd76210d3f368e660809` (branch `afs-final-repair-package-2`, PR 2317, not merged, not pinned). It holds the second repair set and the third one.
- Previous read: `WP_L_PREP_READ_PKG2_CANDIDATE_f8aae017.md` at S = `f8aae0177bdcdbaa61a29ed19fac6b20faf94548`.
- Delta `S..S2` taken from git: 38 paths (3 added, 1 deleted, 34 modified). No change under `intergrax/applications`, `applications`, `intergrax/runtime`, `intergrax/hosting`, `intergrax/queueing` or `tests/qualification`.

## Point 2: facts named at S as failing a row

None were named at S.

| Row | Fact label | Still true at S2 | file:line |
| --- | --- | --- | --- |
| (none) | | | |

## Point 3: rows against `S..S2`

X-1 is the excluded live sub-row; this read says nothing on it.

| Row | Result at S | Result at S2 | Places read | Reason | To confirm at M3 |
| --- | --- | --- | --- | --- | --- |
| PRD-01 | excluded X-1 | excluded X-1 | delta paths | untouched by S..S2: result at S stands | nothing |
| PRD-02 | excluded X-1 | excluded X-1 | delta paths | untouched by S..S2: result at S stands | nothing |
| PRD-03 | WOULD PASS | WOULD PASS | `web_search_resolution.py`, `websearch_executor.py:67` | Touched, stricter: no built-in provider default, no silent skip; a missing or empty selection raises. No construction of `WebSearchExecutor` found outside tests. | runs: prod_q, PRD-03 nodes, `test_provider_selection.py`, ci full |
| PRD-04 | WOULD PASS | WOULD PASS | delta paths | untouched by S..S2: result at S stands (no startup composition path changed) | as at S |
| PRD-05 | WOULD PASS | WOULD PASS | delta paths | untouched by S..S2: result at S stands | as at S |
| PRD-06 | untouched | WOULD PASS | `search_and_read.py`, `tools/providers/observability/service.py:80-81` | Touched, explicit: a failing selected search provider now propagates instead of contributing zero results; a backend without log search is refused. Health and readiness code unchanged. | runs: health readiness nodes, websearch and observability unit files |
| PRD-07 | WOULD PASS | WOULD PASS | delta paths | untouched by S..S2: result at S stands | as at S |
| PRD-08 | WOULD PASS | WOULD PASS | delta paths; PRD gate trees for the drift script name (no hit) | untouched by S..S2: result at S stands | as at S |
| PRD-09 | WOULD PASS | WOULD PASS | delta paths | untouched by S..S2: result at S stands | as at S |
| PRD-10 | WOULD PASS | WOULD PASS | `search_and_read.py`, observability `service.py` | Touched only in tool error paths, which now raise to the caller; no Kafka, middleware, resilience or drain path changed. | as at S |
| PRD-11 | WOULD PASS | WOULD PASS | delta paths | untouched by S..S2: result at S stands (capacity and scaling files unchanged) | as at S |
| PRD-12 | untouched | untouched | delta paths | untouched by S..S2: procedure and cited files unchanged | as at S |

No fact that by itself fails a WP-L row was found at S2.

## Observed, not rated as a PRD failure

`intergrax/websearch/integration/langgraph_nodes.py:83` passes `serialize=True` to `WebSearchExecutor.search_sync`, whose signature (`websearch_executor.py:195-204`) has no such parameter, so `WebSearchNode.run` raises on a non-empty query. It predates this delta, sits in a legacy node that no host composes as far as the search went, and fails loudly; no PRD row reads it.

## Limits

- No test was run; no row was in doubt on a record. CI at S2 was not read.
- The delta was read by path list and targeted diffs of the web search modules; observability, documents and the manifest drift script were judged from their paths, and documents and manifests were not read line by line.
- The later unit on the drift script and its test is not part of this read.
- Implementer statements (known facts 22 to 25) were not taken as evidence.

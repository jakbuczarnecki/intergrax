# EC-25 evidence receipt (cross-cutting findings)

Mandate: `M-003`. Revision examined: `1d212213e`. This receipt records dispositions per the
[finding disposition rules](ENTERPRISE_CAMPAIGN_CLOSURE_CRITERIA.md#finding-disposition-c01-c04).
It does not close EC-25: an exact blocker keeps the criterion unmet.

## Findings

| ID | State | Basis |
|---|---|---|
| `EQOA-A4-003`, `A4-004`, `A4-007` | Delivered elsewhere | PR #1209 is merged. No gate was re-run for this receipt. |
| `EQOA-A2-025` | Merge identity verified | Its row in `campaign_a/findings/FINDINGS.jsonl` has status `MERGED` and `merged_into: EQOA-A2-002`. It follows the disposition of `A2-002`; the roadmap statement that no merge identity is recorded is outdated. |
| `EQOA-A2-001` | Blocked: Operator | Needs independent exact-SHA evidence for TOOL-LIFE-X (and the related SKILL-X, DIST-SCALE-X condition), or an Operator decision stating which independence is accepted. |
| `EQOA-A2-002` (BLOCKER) | Blocked: Operator | Same condition (roadmap L499 "independent exact-SHA evidence"). |
| `EQOA-A0-007` | Blocked: Operator | Closes only with IIAC policy activation in force. |

## Known-red rows run

Five test files, one run: 64 passed, 11 failed.

| Rows / tests | Result | Disposition |
|---|---|---|
| `KR-03` (`test_reference_harness_strict.py`) | Pass | Not reproducible on the examined revision. |
| `KR-04` (`test_acp_token_budget_enforcement.py`) | Pass | The named file is green; the rest of the governance tier was not run. |
| `KR-14` (finalized-trace orchestration test, `test_trace_bridge.py`) | Pass | Not reproducible on the examined revision. |
| `KR-11` (`test_trace_x_p6_closed_world_gates.py`: q02, q08, q11) | Red | Blocked: ARCH-FREEZE. q02 and q08 name unclassified files under `applications/local_workspace_application/host/` (`background_worker_factory.py`, `background_worker_main.py`, `continuation_state.py`, `host_runtime_composition.py`), which that work stream owns. q11 fails in the same gate file; its cause was not diagnosed. |
| `test_scenario_runtime_baseline.py` (8 tests) | Red | Environment: `LLMAdapterDependencyError`, optional dependency `ollama` is not installed (`KR-21` class). Not proven green with the extra installed. |

## Not verified

The other known-red rows and the other open BLOCKS impacts (`A1-017`, `A2-017`, `A3-021`,
`A7-005`, `A7-029`) were not re-run or re-verified for this receipt. They remain open.

# EC-25 recheck receipt (cross-cutting findings)

Mandate: `M-003`. Base: `development` at `6107dc26f`. Host: Windows 11,
`uv sync --extra dev-ci --extra dev-unit-cert --frozen`. Complements
[EC25_EVIDENCE_RECEIPT.md](EC25_EVIDENCE_RECEIPT.md), [EC25_BLOCKS_EVIDENCE_RECEIPT.md](EC25_BLOCKS_EVIDENCE_RECEIPT.md)
and [EC25_KNOWN_RED_CLASSIFICATION.md](EC25_KNOWN_RED_CLASSIFICATION.md). It does not close EC-25 and edits no
campaign document. No product code changed.

| Item | Result now | Disposition |
|---|---|---|
| `test_hook_parity_b06.py`, `test_tool_and_selection_hooks.py` (4 red in the BLOCKS receipt) | 6 passed | Not reproducible on this base; no action. |
| `KR-11` gate file `tests/qualification/trace_x/test_trace_x_p6_closed_world_gates.py` (q02, q08, q11 were red) | 17 passed | Green on this base; the earlier red is gone. Register row stays with ARCH-FREEZE. |
| `KR-13` AI incident investigation set | Still red (earlier count 78 failed) | Exact blocker: scope. Root cause (main): `platform_proofs/scenarios/ai_incident_investigation/application/scenario.py:415` calls `platform.nexus_loop.finalize_deferred_persisted_trace(...)`; `ScenarioRuntimeComposition` has no `nexus_loop` but has `orchestration_session` (`ApplicationHostOrchestrationSession.finalize_deferred_persisted_trace`). Proposed one-line fix: call it on `platform.orchestration_session`, with a test that an unaccepted terminal state still finalizes the held trace. `platform_proofs/` is outside this mandate's paths, so it was not edited. |
| `A2-001`, `A2-002`, `A0-007`, `A1-017`, `A2-017`, `A3-021`, `A7-005`, `A7-029` | Unchanged | Operator-reserved (independent evidence, label, IIAC activation, owner decision, BLOCKS impact); nothing decided here. |
| `A4-003`, `A4-004`, `A2-025` | Unchanged | Delivered / merge identity verified as in the first receipt. |
| `KR-01/02/05/06/12/21` | Not run | Environment, secret or Docker (C10/C15). |

Tests run: 3 runs, 23 passed, KR-13 set red as described (one defect, not fixed).

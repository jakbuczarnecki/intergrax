# DECISION - OD-AF-77 (AFS-W7-05) option A on both M3 points for T3, chosen by the orchestrator on the Operator's instruction

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-77-ORCHESTRATOR-OPTION-A-ON-OPERATOR-INSTRUCTION-M3-T3-2026-12-26 |
| **Stage** | ARCH-FREEZE AFS-W7-05 |
| **Basis** | The Operator's answer in chat to an `ESCALATION: scope-cost` of the campaign orchestrator, session `local_c1bf33ea-94f4-4b21-8fdb-e94cbb991fd1`, about the M3 candidate T3 `ef79ae447d20f71099aea0a045c25c93f777cbe8` (final G2 `75879377930b61c29c420ae3ab7aad2db47abc4e`). |
| **Date** | 2026-12-26 (escalation 10:43:57 UTC, answer 11:03:35 UTC) |
| **Written by** | goal item AFS-W7-05-P277, on the orchestrator's instruction. The writer read the escalation and the answer in the orchestrator session log. |

## Who chose the option

The Operator did not name an option. The choice of option A on both points was made by the orchestrator, on the Operator's instruction to answer on the Operator's behalf, and follows the option the escalation recommended.

The Operator's confirmation of that choice is the Operator's own merge of the pull request that records this decision. The orchestrator does not merge that pull request, and a merge by anyone else confirms nothing. `governance/merge_policy/protected_paths.yaml` classes the decision register and this record as `elevated` (a new row may be appended), so this condition rests on this record and is not claimed to be enforced by the merge guard.

## The answer

The Operator's whole answer, in Polish: "odpowiedz za mnie" (English translation by the transcriber: "answer for me").

## The points and options that were put to the Operator

English statement of the Polish text of the escalation.

1. "Product tree equals G2" (I-3, the M3 row, AFS-W6-11/12, N2). T3 differs from G2 outside `docs/` in 13 files, all under `tests/` and `testing_support/`; the held paths equal G2.
   - A (recommended): for this candidate the product tree means the held paths, and the 13 files are a documented deviation.
   - B: tests belong to the product tree; a new G2 is pinned and its qualification repeated.
2. Independence of the AI auditor for the B6 audit at T3 (OD-AF-55 names an earlier SHA).
   - A (recommended): the recognition is extended to the candidate T3.
   - B: a human performs the B6 audit and M3 waits for that verdict.

## What is decided

For the candidate T3 `ef79ae447d20f71099aea0a045c25c93f777cbe8` only:

1. Point 1, option A. The product tree means the held paths (`intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml`, `uv.lock`), which equal G2. The 13 files below are a documented deviation.
2. Point 2, option A. The AI auditor is recognized as independent for the B6 audit at T3.

The 13 files (`git diff --name-only G2 T3 -- . ':!docs'`):

- `testing_support/npsc5f_final_evidence_plane_drift.py`
- `testing_support/npsc5f_r3_h1_upstream_event_drift.py`
- `tests/qualification/ebh_7/_constants.py`
- `tests/qualification/ebh_7/_ebh7_f10_canonical_inputs.py`
- `tests/qualification/roadmap_replay_x/_afs_w7_05_p233_prod_delta.py`
- `tests/qualification/roadmap_replay_x/_prod_delta_disposition.py`
- `tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py`
- `tests/qualification/roadmap_replay_x/test_roadmap_replay_x_row_head_freshness.py`
- `tests/unit/governance/test_igx_goal_spec.py`
- `tests/unit/runtime/architecture/test_npsc5f_final_evidence_plane_qualification.py`
- `tests/unit/runtime/architecture/test_npsc5f_r3_final_h1_upstream_runtime_event_drift_reconciliation.py`
- `tests/unit/runtime/capacity/test_capacity_events_gate.py`
- `tests/unit/testing_support/test_npsc5f_final_protected_drift.py`

## Scope limits

- This candidate only.
- Not decided: the M3 pin signature (the delegate's act), ENTRY, CLOSED, any RESIDUAL acceptance.
- No change of the specification text.
- No red node is tolerated.
- No B6 verdict is changed, and no PASS of any checkpoint, FRZ row or qualification status is declared.

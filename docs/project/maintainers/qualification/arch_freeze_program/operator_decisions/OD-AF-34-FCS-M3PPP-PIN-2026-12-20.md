# DECISION - OD-AF-34 (W7-05) FCS'''' and M3''' pin at the squash merge of #2229

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-34-FCS-M3PPP-PIN-2026-12-20 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (return to W6/W7 under I-2 per OD-AF-28, after the governance merge-policy changes of #2224, #2225 and #2227 and the G2 re-pin of OD-AF-33) |
| **Basis** | Operator chat reply on 2026-12-20, verbatim (Polish): "Daję wszystkie niezbędne zgody, a ty wykonaj do końca całą roadmapę autonomicznie. Nie zatrzymuj się." It answers the coordinator's proposal "FCS'''' = M3''' = 0f115ea7684f3a1c630f84266b5abe06755ba7cd" (superseding FCS''' = M3'' = 6059d634 of OD-AF-31, together with DF-058 and a DF-057 recurrence note; ENTRY, CLOSED, PASS claims and qualification statuses left undecided), put as "Ratyfikujesz OD-AF-34?". Authority: Operator. |
| **Date** | 2026-12-20 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

RATIFIED (Operator, 2026-12-20).

## Decision

**FCS'''' = M3''' = `0f115ea7684f3a1c630f84266b5abe06755ba7cd`**, the squash merge commit of pull request #2229 on development.

- G2 = `4c31055ce0e62b054d867f93489153c2b52f5fbc` (OD-AF-33) is an ancestor of it.
- This supersedes FCS''' = M3'' = `6059d63488b0feb773a036c3c32e3c69a90781ec` (OD-AF-31). The prior candidates `00c9801f` (#2224) and `d1eafca3` (#2225) were superseded because governance merge-policy changes landed after them (see OD-AF-33).

## Evidence at `0f115ea7`

- Regression gate workflow_dispatch full run 50602739178: success on attempt 3. Attempt 1 failed 1 test, `tests/unit/runtime/external_operations/test_tool_life_x_l3_r8_sqlite_durable_revocation_shared_store.py::test_l3r8_cross_process_terminal_wins_before_revocation` (the full file passes 6/6 locally; DF-058). Attempt 2 failed 1 test, `tests/unit/runtime/resilience/test_dependency_attempt_execution_boundary.py::test_ba_f12_exactly_one_release_when_cleanup_claims_before_sync_grant` (DF-057 recurrence). Each attempt had 8041 passing.
- Push runs, all success: held-path-freeze 50602642566, arch-freeze-manifest-drift 50602642763, boundary-gates 50602642654, enterprise-debt-register 50602642625.
- ENT-AUDIT-X FREEZE: certifying run 50602742077 and AUD-08 repeat 50605194220, both success.

## Findings

DF-058 (l3_r8 cross-process race flake) is recorded as a deferred test-stability finding, and a DF-057 recurrence note is appended, in [`../ARCH_FREEZE_DEFERRED_FINDINGS.md`](../ARCH_FREEZE_DEFERRED_FINDINGS.md). No repair task.

## Not decided here

ENTRY, CLOSED, any PASS claim, any qualification status and any known-red acceptance.

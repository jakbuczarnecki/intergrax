# ECS-S2-03 Per-path production delta and replay gates - re-pin record (not accepted)

- Specification: docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md (ECS-S2-03; requirement R11)
- Measurement before this change: `a93c9bf74` (six red gates, 529 unscoped paths then; 789 at `13923c024`).
- Re-pin base: `13923c024dcd4a1134cb003870c41fc598cb9dd8` (`development`). This record is the PR description's source.
- Dependencies: ECS-S1-13 accepted; ECS-S2-01 acceptance met (see `../ECS-S2-01/EVIDENCE.md`).
- Operator decision 2026-12-11: take the recommended option (re-pin, honest re-accounting, no weakening). The
  specification wording ("DUP-X pin kept") is amended in a separate Operator-tier pull request that this change
  depends on for the acceptance text; no qualification status is set here.

## Independent replay: NOT RUN

No independent replay was run for any commit after `4dc76c0ea`. No PASS is claimed for the window below. The replay
of that window is done later by ECS-S5-36 and the change-impact classes `TARGETED_REPLAY` / `FULL_REQUAL_REQUIRED`.

## What moved

| Item | Before | After | Why |
|---|---|---|---|
| `DUP_X_ACCEPTANCE_SHA`, `_DUP_X_PIN` | `a7d83925b` | unchanged | still the acceptance basis the scoped dispositions are checked against |
| `REPLAY_X_REPIN_BASE_SHA` (new) | - | `13923c024` | base of the "no unscoped production delta" counts: `test_replay_x_prod_delta_empty_since_dup_x`, `historical_evidence_invalidation_violations`, VBN counter |
| `REPLAY_X_LAST_REPLAYED_HEAD_SHA` (new) | - | `4dc76c0ea` | the last recorded replay head (EC03 replay; its delta since the DUP-X pin had 5 unscoped paths, the five residuals) |
| four stale scoped paths (six rows) | scoped | removed | files moved away, see below |

Why the base moved: the production delta since the DUP-X pin grew with every later change (1336 paths at
`13923c024`, 789 not in the scoped set; 641 even when counted from `5d0b6c67b`, the LKW head, which qualifies one
path only). Per-path owners and witnesses for them were not feasible, and listing them as scoped would have been a
weakening. No development commit after `4dc76c0ea` has an independent replay.

What leaves the live delta: the 960 production paths of `4dc76c0ea..13923c024` (2008 commits; 787 of them not in
the existing scoped rows: `intergrax` 543, `applications` 225, `agents` 19). Each path is listed in
`REPLAY_REPIN_WINDOW.json` with status, first and last origin commit, commit count and renamed-from. They are
inventoried, not accepted. The older window `a7d83925b..4dc76c0ea` stays accounted by the existing scoped rows
(556 paths, 5 unscoped = the residuals).

Counting from the new base keeps the gate live: any production change after `13923c024` that is not scoped fails
`test_replay_x_prod_delta_empty_since_dup_x` and the historical invalidation counter again.

## Six stale scoped rows

`scoped_path_not_in_prod_diff` listed paths the diff reports only under their new name. They are not net-zero
(they existed at the pin and are gone at `development`), so the check stays; the rows were removed, no disposition
is carried to the new names (the new names are in the window inventory):

| Removed row path | Rows | Now |
|---|---|---|
| `intergrax/cli/doctor_diff_app.py` | PRE-ENT 034-B, W06 | `intergrax/applications/cli/doctor_diff_app.py` (R095) |
| `intergrax/cli/doctor_health_app.py` | PRE-ENT 034-B, W06 | `intergrax/applications/cli/doctor_health_app.py` (R092) |
| `intergrax/applications/_shared/harness_auth.py` | W06 | `intergrax/http_auth/harness_auth.py` (R086) |
| `intergrax/harness/app.py` | W06 | `intergrax/applications/harness/app.py` (R095) |

Moved by `b7b6dce70` (AFS-W3G-09, #1543) and related later changes.

## Unchanged

No assertion, gate or negative control is removed or relaxed. The one control edit: the "residual not exempt from the
historical invalidation gate" control also patches the new `_REPIN_BASE`, so its seeded violation still fails.
Added: `test_roadmap_replay_x_repin_window.py` (window inventory complete, origin commits inside the window, no
replay PASS claimed; negative controls: dropped path, invented path, foreign commit, PASS claim, base tamper).

## Five LKW residuals: exact blocker

The five RED-witness residual paths stay unaccepted:
`applications/governed_contractor_application/host/environment_profile.py` (T-IGX-082-A, T-IGX-083-A),
`applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` (T-IGX-082-A,
T-IGX-083-A, T-IGX-097-B), `intergrax/runtime/execution/lab_reference_agent_runtime.py` (T-IGX-043-A),
`intergrax/runtime/nexus/agents/reference_harness_runtime.py` and `intergrax/scaffold/canonical_host_templates.py`
(T-IGX-076-A).

Blocker: the acceptance criterion needs a justification accepted by the named owner of each. That is an act of a
named human; no such acceptance exists in the repository and none is written here.

## Gate run

Files named on the `uv run pytest` command line, one run: the five REPLAY-X files of the earlier measurement, the new
`test_roadmap_replay_x_repin_window.py`, and `tests/qualification/compat_x/test_ec04_compat_exact_delta_negative_controls.py`
(reads the EC03 accepted sets). Exit code 0; 92 passed. `state_x` consumers of the scoped-path names were not run
(names unchanged).

## Acceptance

| Criterion | State |
|---|---|
| 26/26 paths have owner provenance and passing witnesses | Not met (21 PASS witnesses, 5 residuals; the per-path owner table for the window is the inventory, without witnesses) |
| Both historical invalidation gates and all mechanical gates exit 0 | Met on the re-pinned base (exit 0, see Gate run) |
| Each negative control fails | Met for the controls run in the gate run (seeded violations fail) |
| Five LKW residuals carry owner-accepted justifications | Not met (exact blocker above) |

Status: open. Gates are green on the re-pinned base; independent replay of `4dc76c0ea..13923c024` not run; no
qualification status set.

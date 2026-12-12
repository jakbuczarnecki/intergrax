# EC-08 evidence receipt (R10-R12)

**Verdict: NOT ACCEPTED.** 12 gates stay red (B1, B2). Author evidence only; no independent verification.

Mandate: M-003. Base `20702f53465c253b04db3d66c620bea31b04d6b8`. Qualified code revision `947c3a36013ec4b4b51904ed40c181533c4cdf43` (tree `045ab32680759e810d407f47d598c0185e27329d`).

## Runs

All commands are `uv run pytest <paths> -q --tb=...` on Windows, one at a time.

| # | Paths | Revision | Exit | Result |
|---|---|---|---|---|
| 1 | `tests/qualification/roadmap_replay_x`, `tests/qualification/compat_x/test_compat_x_pdc_x_p7_repin_delta.py` | base | 1 | 68 pass / 12 fail |
| 2 | residual witnesses (below) and `compat_x/test_ec04_compat_exact_delta_negative_controls.py` | base | 1 | 23 pass / 1 fail |
| 3 | paths of run 1 and `compat_x/test_ec04_compat_exact_delta_negative_controls.py` | `947c3a36` | 1 | 90 pass / 12 fail |

The historical "97 pass / 11 fail" set was not reconstructed; the numbers above are for the listed paths only.

## Classification

| Failures | Class | Disposition |
|---|---|---|
| `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero` | product delta since the DUP-X pin `a7d83925` | blocker B1 |
| `test_r2_reconciliation_clean_at_head`, `test_r2_ecap_counter_matches_mechanical_counters` | derived from the same counters | blocker B1 |
| 7 tests in `test_compat_x_pdc_x_p7_repin_delta.py` | compatibility inventory drift against accepted pins | blocker B2 |
| `test_ec04_fixture_matches_ec03_exact_accepted_membership` (run 2) | stale test: the T-IGX-236-A re-pin (`2d599ce3f`) changed the fixture, not this test | fixed |

No product defect was found behind these failures.

## Exact blockers

**B1 - ROADMAP-REPLAY-X pin `a7d83925b375b5f08eb0f175ced2c17fa026bba9`.** Owner: ARCH-FREEZE (PT-Q04, `ROADMAP-REPLAY-X dispositions or re-pin`); the re-certification decision is the Operator's. Not re-pinned here.

| Tier | Paths changed since the pin | Unscoped |
|---|---|---|
| `intergrax/` | 808 | 342 |
| `agents/` | 27 | 5 |
| `applications/` | 181 | 118 |

- `historical_evidence_invalidated_by_later_changes` = 3 counts one violation per tier, not three paths.
- `vendor_neutrality_replay_failures` = 1 (`unexpected_prod_delta_for_vbn`, first path `agents/external_contractor_adapter/strict_host_dependency_injection.py`).
- Consequence: the "per-path production delta accounted" and "two historical invalidation gates green" conditions are not met. The per-path list is reproducible with `git diff --name-only a7d83925..HEAD -- <tier>` minus `REPLAY_X_L2_SCOPED_PROD_DELTA_PATHS`.

**B2 - KR-15 `compat_x` re-pin.** Owner: ARCH-FREEZE, which performs the single re-pin. Not re-pinned here; DUP-X untouched.

Membership delta observed at `947c3a36` (current vs accepted): raw candidates 7554 vs 7505; legacy projected 1980 vs 1971; `compat.shim` 508 vs 505; remainder fingerprint `035bdce4...` vs `75e5daa5...`; at least one recorded added candidate (`wire:intergrax/runtime/adaptive/agent_design_search/sqlite_archive.py:module_level:model_dump:12`) is no longer present under that identity. If the re-pin changes `accepted_shim_delta_replay_x_05549f9.json`, the explicit sets in the EC04 membership test must change with it.

**B3 - independent verification** of this receipt is missing. Owner: EC.

## The five residual paths of `ec03_residual_scoped_paths()`

The roadmap calls them "LKW residuals"; none of the five is a Local Workspace path (the one LKW path moved RED to PASS in EC04-R11).

| Path | Witness at base | Commits since `4dc76c0e` |
|---|---|---|
| `applications/governed_contractor_application/host/environment_profile.py` | GCA host smoke: PASS | 0 |
| `applications/governed_contractor_application/tests/host/test_governed_contractor_host_smoke.py` | itself: PASS | 1 |
| `intergrax/runtime/execution/lab_reference_agent_runtime.py` | `tests/unit/agents/test_reference_harness_strict.py`: PASS | 2 |
| `intergrax/runtime/nexus/agents/reference_harness_runtime.py` | `tests/unit/agents/test_reference_harness_strict.py`: PASS | 0 |
| `intergrax/scaffold/canonical_host_templates.py` | `tests/unit/applications/test_scaffold_product_lifecycle.py`: PASS | 3 |

Disposition: **remain unscoped residuals.** The recorded `witness=RED` is history at `4dc76c0e`; the witnesses are green now, but this is author evidence and promotion needs a path-exact qualification head, which belongs to the B1 decision. No promotion was made.

## Negative controls

`scoped_prod_delta_disposition_violations` now reports `unauthorized_residual_scoped:<path>` for any scoped row naming a residual path, whatever head it carries. `test_ec08_residual_path_cannot_be_scoped` covers all five paths with a stale head, a cross-path head and an unauthorized head (15 cases, PASS in run 3). This only tightens the classifier.

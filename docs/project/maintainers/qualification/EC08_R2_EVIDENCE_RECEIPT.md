# EC-08 evidence receipt, second measurement

**Verdict: NOT ACCEPTED.** 5 replay gates are red and `compat_x` was not measured. Partial author evidence; no independent verification.

Mandate: M-003. Measured revision `fc97e23573f4c5923b0140d1fb72e187cdf41131` (`development`). Previous record: [EC08_EVIDENCE_RECEIPT.md](EC08_EVIDENCE_RECEIPT.md).

## Runs

`uv run pytest <path> -q --tb=short` on Windows, one at a time.

| # | Path | Exit | Result |
|---|---|---|---|
| 1 | `tests/qualification/roadmap_replay_x` | 1 | 65 pass / 5 fail |
| 2 | `tests/qualification/compat_x` | - | NOT RUN |

Run 2 was not started: free RAM stayed between 2.1 and 2.7 GB, below the 3 GB start threshold, with other sessions' pytest processes active. An earlier attempt on both directories collected no tests (`-p no:cacheprovider` conflicts with the `cache_dir` option) and is not evidence.

The historical "97 pass / 11 fail" path set was not reconstructed.

## Classification

| Failures | Cause | Owner |
|---|---|---|
| `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`, `test_r2_reconciliation_clean_at_head`, `test_r2_ecap_counter_matches_mechanical_counters` | Production delta since the DUP-X pin `a7d83925` (`historical_evidence_invalidated_by_later_changes` = 3, one per tier; `vendor_neutrality_replay_failures` = 1) | ROADMAP-REPLAY-X (ARCH-FREEZE, PT-Q04); re-certification is the Operator's decision |

No pin, fixture, classifier or DUP-X record was changed.

## Open items

- Run and classify `tests/qualification/compat_x` when free RAM allows: EC.
- Re-pin or disposition of ROADMAP-REPLAY-X: ARCH-FREEZE / Operator.
- `compat_x` membership re-pin (KR-15): ARCH-FREEZE.
- Independent verification of this receipt: EC.

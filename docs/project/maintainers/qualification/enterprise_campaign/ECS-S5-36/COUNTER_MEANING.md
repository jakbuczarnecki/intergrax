# ECS-S5-36 - what a zero counter proves, and what it does not

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-36).
Independent verdict: PENDING.

## Proves (at run revision `7b85af7ae`, for the gate code as it is there)

- The six counters, computed by `all_counters()`, are 0 and the 82 tests of the six replay-x files pass.
- `reopened_historical_stages`, `unresolved_replay_blockers`, `roadmap_drift`, `unclassified_replay_findings`: the
  registers, ledgers and roadmap strings the gate parses are internally consistent.
- `historical_evidence_invalidated_by_later_changes` and `vendor_neutrality_replay_failures`: no production path
  changed between the re-pin base `4cc2afcb9` and `7b85af7ae` outside the scoped dispositions (the delta is empty).
- The window inventory still matches git (`test_roadmap_replay_x_repin_window.py`).

## Does not prove

- That the 962 paths of `4dc76c0ea..4cc2afcb9` were replayed or still qualify. The re-pin moved the base of the
  counting forward, so the delta since the DUP-X pin is no longer counted for them. Zero means "nothing new since
  `4cc2afcb9`", not "nothing changed since the last independent replay". Of those 962 paths, 951 have no evidence in
  `PATH_REQUALIFICATION.json` and none has a replay PASS.
- Anything about a revision after `7b85af7ae`. On later `development` one unscoped production path exists, so the
  counter is expected to be non-zero there; this was not run.
- That the product-final or FCS revision is clean; counters 0 at FCS from an executed run is the register closure
  and is not met.
- That the product behaves correctly: the counters are accounting and consistency gates, not behavioural tests.
- That the previous executor's run exists as evidence: its logs were lost.
- An independent verdict: PENDING.

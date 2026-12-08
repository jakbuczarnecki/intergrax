# EC-15 / EC-16 evidence receipt (M-003)

No acceptance is claimed. EC-15 final classification depends on EC-01..14, EC-19 and EC-20; EC-16 depends on EC-17 and EC-24.

## Delivered

`intergrax/core/qualification/campaign_c_requalification.py` (tests: `tests/unit/core/qualification/test_campaign_c_requalification.py`):

- rejects a Campaign C layer record unless all 18 surfaces appear exactly once, each with a real classification (no `UNKNOWN`), a PT-Q owner gate, a formal blocker and, for `TARGETED_REPLAY`, test-module witnesses;
- states at the target revision whether each classification still rests on evidence, under the EC-15 rules (`INVALIDATED`, `REEXECUTED`, `REVALIDATION_REQUIRED`; never reused, because the record holds no environment);
- runs the targeted replays on a clean tree and stops the whole process tree on timeout;
- a replay never settles a `FULL_REQUAL_REQUIRED` layer.

```bash
uv run python -m intergrax.core.qualification.campaign_c_requalification --layers docs/project/maintainers/qualification/enterprise_quality_oversight/eqo_closure/runs/ec_acceleration_03_4dc76c0e/CAMPAIGN_C_18_LAYERS.jsonl --replay --timeout 3600
```

## Results at `408a4965ae42e32d47e5c440e0c95dfa6a375823` (Windows, Python 3.12)

The command exited 1 because two replays did not pass.

| Layer | Class | Owner gate | Result |
|---|---|---|---|
| CTRL-X | TARGETED_REPLAY | PT-Q12 | REEXECUTED, 5 passed |
| DUP-X | TARGETED_REPLAY | PT-Q05 | REEXECUTED, 12 passed |
| PDC-X | TARGETED_REPLAY | PT-Q13 | REEXECUTED, 28 passed |
| COMPAT-X | TARGETED_REPLAY | PT-Q12 | REEXECUTED, **1 failed**, 41 passed (24 min) |
| ROADMAP-REPLAY-X | TARGETED_REPLAY | PT-Q05 | REEXECUTED, **3 failed**, 21 passed |
| other 13 layers | 12 FULL_REQUAL_REQUIRED, 1 NO_PRODUCT_DELTA | per record | INVALIDATED: product inputs changed since the record revision `57e8bf769` |

ROADMAP-REPLAY-X failures: `test_replay_x_prod_delta_empty_since_dup_x`, `test_replay_x_closure_counters_computed`, `test_replay_x_b6_r2_reconciliation_zero`. The first reports production paths without a disposition since the DUP-X acceptance pin. No pin, ledger or assertion was changed.

EC-15 workstream and W2 probes (`scripts/qualification/ec_evidence_reuse.py classify` at the same revision): 20 `INVALIDATED`, 5 `REVALIDATION_REQUIRED`, 0 `REUSED`. The probes were not re-executed in this change.

## Findings

- EQOA-A6-004: the audit coverage artifact already states the stage-gate-only families (`intergrax/platform/enterprise_audit/digests.py`). Disposition stays with ENT-AUDIT-X.
- EQOA-A3-004: open. Re-judging the three disputed HIST-85 rows needs the owner and an independent audit.

## Remaining blockers

- EC-17 and EC-24 prerequisites; PT-Q05..PT-Q13 formal gates and independent audit (Operator-reserved items stay open).
- The two red replays (COMPAT-X, ROADMAP-REPLAY-X) need their owners.
- The committed classification predates 1271 changed input paths; the layer owners must reclassify.
- `ec_evidence_reuse.classify_all` does not compare a result's `command_sha256` with the probe command. The file is on an elevated path and was not edited.

# ECS-S5-36 - ROADMAP-REPLAY-X counter requalification run record

Contract C-RUN / C-AUD, verification V-RUN / V-AUD. Gap class G-IQ. Legacy refs: EC-25, EQO-X-04, EQOA-A5-007.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-36).

**Independent verdict (V-AUD):** see `INDEPENDENT_VERDICT.md` (FAIL on the earlier A5-007 wording; counter evidence accepted). This record is the producer's run evidence. It is not a verdict.

## Subject

| Field | Value |
|---|---|
| Run revision | `7b85af7aea8b54cb4e2b24cfb9b922cab2ccc607` (an ancestor of `development`; contains ECS-S2-03) |
| Worktree | clean at run time (`git status` empty; evidence written after the runs) |
| Date | 2026-12-12 |
| Platform | win32, CPython 3.12.11, `uv run`, no xdist, about 15 GB free RAM |
| Claim | `igx_goal test-claim enterprise-campaign` answered `run` |

The result holds only for `7b85af7ae`. It says nothing about any later revision (see Drift).

## Commands and exit codes

Command 1, the six test files of `tests/qualification/roadmap_replay_x/test_*.py`, run once by explicit path, exit code
**0**: 82 passed, 0 failed, 0 errors, 0 skipped (JUnit attributes `tests=82 failures=0 errors=0 skipped=0`).

```text
uv run python scripts/hooks/igx_bounded.py run --name s536 --limit 900 -- uv run pytest
  tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_b6_r2_reconciliation.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_closure_counter_integrity.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_repin_window.py
  tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py
  -v -rs --junitxml=<evidence>/junit_replay_x.xml
```

`evidence/replay_x.log` is the bounded runner's capture of the pytest output (the runner reported success, exit 0).

Command 2, `all_counters()` from `tests/qualification/roadmap_replay_x/_closure_counters.py`, exit code 0
(`evidence/counters.txt`):

| Counter | Value |
|---|---|
| reopened_historical_stages | 0 |
| unresolved_replay_blockers | 0 |
| roadmap_drift | 0 |
| historical_evidence_invalidated_by_later_changes | 0 |
| unclassified_replay_findings | 0 |
| vendor_neutrality_replay_failures | 0 |

The counters are recomputed by the gate code, not edited (R: "counter recomputed, not edited"); no counter, constant,
gate or test was changed by this item.

## Evidence digests

SHA-256 of the committed blobs under `evidence/` (also in `evidence/SHA256SUMS`).

| File | SHA-256 |
|---|---|
| `evidence/replay_x.log` | `80621c8b44936390d9d1dfcd1736a510a4d572c0364ac7d0009ddba871f26de4` |
| `evidence/junit_replay_x.xml` | `22bd397134300c6ffb84f1638ba7ece3c66011c11f25fdd28a29bcc48f3e043d` |
| `evidence/counters.txt` | `0f633aa0ae9295c4f04ea5b9a08715da41e497c1f922f90687129a9c715192e5` |

## Previous run is not evidence

A previous executor of this item reported 82 passed and six zero counters on the same revision. Its logs were lost
with its worktree. That run is not evidence and none of its digests is quoted here. The numbers above come from this
run only. The two runs agreeing is a coincidence of a deterministic gate, not a proof.

## Drift after the run revision

Re-checked against `origin/development` = `16533be31f118bfc6b41fa1d23b0c96661dceefb` (fetched 2026-12-12, refreshed after the verdict; the earlier check at `68e4100e7` gave the same result):

| Check | Result |
|---|---|
| Production delta `4cc2afcb9` (re-pin base) .. `7b85af7ae` (`intergrax`, `agents`, `applications`) | empty |
| Production delta `4cc2afcb9` .. `origin/development` | one path: `intergrax/runtime/enterprise_reliability/sqlite_provider_invocation_store.py` (M) |
| Commit of that path | `b7cc95a8bcbeb771c44f4ff81f816fdcd067d7e0` (AFS-W2-09, PR 1649) |
| Other later commits (6 after `7b85af7ae`) | no production path; not listed |

So the unscoped-delta gate (`test_replay_x_prod_delta_empty_since_dup_x`) and the counter
`historical_evidence_invalidated_by_later_changes` are **expected red on later development** because of that one
path. This was **not run** on `development` or on any revision after `7b85af7ae`; the statement is derived from the
`git diff` above, not from a run. Current-revision replay is owned by ECS-S5-30 (classification of the 18 surfaces,
ROADMAP-REPLAY-X among them), ECS-S5-31 (targeted replays and requalification binding) and ECS-S6-01 (joint
qualification on one revision).

## Window mapping (962 paths, `4dc76c0ea..4cc2afcb9`)

`map_window_paths.py` (`--check` reproduces `PATH_REQUALIFICATION.json` and exits 1 on any difference; a tampered
row was verified to fail) maps each path of `../ECS-S2-03/REPLAY_REPIN_WINDOW.json` to a class and evidence.
Inputs are git objects only: blobs at `7b85af7ae` and at the last replayed head, and the executed-run records
(`EVIDENCE*`, `RUN_RECORD`, `RUN_MANIFEST`, `GATE_RUN_RECORD`, `EXE_RECORD`, `BASELINE_RECORD`, `*_RUN`) in the
`7b85af7ae` tree, excluding ECS-S2-03 and this item. `EC16_CAMPAIGN_C_RECEIPT.md` (its classification is
INVALIDATED) is not used.

| Class | Covered | Open |
|---|---|---|
| NO_PRODUCT_DELTA | 0 | 0 |
| TARGETED_REPLAY | 0 | 0 |
| FULL_REQUAL_REQUIRED | 0 | 0 |
| UNKNOWN | 11 | 951 |
| Total | 11 | 951 |

Why: no path has bytes equal to the last replayed head (a window path was changed by definition), so
NO_PRODUCT_DELTA is empty. No justification for TARGETED_REPLAY or FULL_REQUAL_REQUIRED exists per path without
the per-surface change-impact analysis, so those stay UNKNOWN; ECS-S5-30 owns the final classification. 11 paths are
named by an executed-run record bound to a commit whose bytes of that path equal the bytes at `7b85af7ae`;
that is bookkeeping, not proof that the path was exercised. 951 paths are open, owner: ECS-S5-30, then ECS-S5-31 or
ECS-S6-01. **No replay PASS is claimed for the window.**

## Limits

- One revision, one platform, one run. Independent verdict recorded: `INDEPENDENT_VERDICT_2.md` (second round, bound to PR 1660 head `ddaf1d8c5`), PASS with limits, scoped to the counters at `7b85af7ae`; not a replay PASS, the zero does not hold on later development, and the EQOA-A5-007 register row stays open.
- The tests were run on `7b85af7ae`, not on the revision that carries this record.

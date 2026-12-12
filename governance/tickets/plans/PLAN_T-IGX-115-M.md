# PLAN T-IGX-115-M — KR-15 order-dependent reds: polluter hunt

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-15 (G-24, PDC debt A-13): in one process with the contract suites, 14 `tests/qualification/compat_x/` tests (raw candidate count 7420 vs 7417, schema-id registry mismatch), `test_audit_ideal_13_1_integration_marketplace` (`tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py`) and `tests/unit/applications/test_harness_evaluation_wiring.py` (unknown embedding slug `ollama`) fail; all are reported to pass alone. The polluter and the 14 node ids are not identified. Not re-run for this plan.

## 2. Scope and write set

This plan authorizes **diagnosis only**. Frozen write set:

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/kr/KR-15_POLLUTER.md
```

The record file is **new**. Plus the ticket file. No file under `tests/`, `intergrax/` or elsewhere changes. Any fix (test or product) needs a plan amendment with an exact write set and a new Operator digest.

Bounded hunt: reproduce the red set at a recorded base SHA, then bisect the preceding test files by halves; at most 12 pytest runs. The record holds base SHA, commands, the 14 node ids, the polluting node and mutated registry, the proposed fix with its files, or `NOT FOUND` with the remaining candidate set.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. `uv run pytest tests/unit/applications/test_harness_evaluation_wiring.py -q` (isolation baseline)
2. Combined-run reproduce (candidate, not run for this plan; counts against the 12 runs): `uv run pytest tests/contract tests/qualification/compat_x tests/unit/runtime/architecture/test_audit_ideal_depth_gate.py tests/unit/applications/test_harness_evaluation_wiring.py -q`. If it does not reproduce the red set, record that.
3. Bisect runs, one command each, listed verbatim in the record.
4. `uv run python -m scripts.governance.igx_gov ticket`

Run serially with `T-IGX-115-F` (both order-dependent).

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-M.md` and no AI-tool attribution.

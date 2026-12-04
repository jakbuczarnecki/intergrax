# PLAN T-IGX-115-F — KR-19 import cycle and order-dependent cases: diagnosis

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-19 (Z-D4): `tests/unit/test_dep1_dependency_foundation.py::test_default_embedding_bootstrap_imports_provider_only_on_selection` and two `p6_repair` strict-xfail cases, attributed to an import cycle through `observability_otlp` and `export_boundary`. The module is `intergrax/runtime/observability/export_boundary.py` (late imports near lines 269 and 499); the register path under `runtime/observability_otlp/` is stale. A search of `tests/qualification/pdc_x/p6_repair/` at base `993c071ae` found no `xfail` marker, so the two cases and their ids are unresolved. Nothing was run for this plan.

## 2. Scope and write set

This plan authorizes **diagnosis only**. Frozen write set:

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/kr/KR-19_IMPORT_CYCLE.md
```

The record file is **new**. Plus the ticket file. No file under `tests/` or `intergrax/` changes. Any fix (test or product) needs a plan amendment with an exact write set and a new Operator digest.

The record holds base SHA, isolation and combined-run results, the history of the two xfail cases (commits that added or removed them), the cycle path if reproduced, and a proposed fix or `CLOSURE CANDIDATE`. At most 8 pytest runs.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. `uv run pytest tests/unit/test_dep1_dependency_foundation.py -q`
2. `uv run pytest tests/qualification/pdc_x/p6_repair/test_p6r_observability_import.py -q`
3. Combined-order run (candidate, not run for this plan): `uv run pytest tests/qualification/pdc_x/p6_repair tests/unit/test_dep1_dependency_foundation.py -q`. Any further order is listed verbatim in the record.
4. `uv run python -m scripts.governance.igx_gov ticket`

Run serially with `T-IGX-115-M`.

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-F.md` and no AI-tool attribution.

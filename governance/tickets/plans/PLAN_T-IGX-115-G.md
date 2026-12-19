# PLAN T-IGX-115-G — KR-24 MCP opt-in strict xfail: diagnosis

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-24 (AF-05 / AF-16): `tests/unit/applications/test_mcp_surface_opt_in.py::test_scaffold_defaults_mcp_to_opt_in[product]` carries a strict `xfail`: the product scaffold fails the STRICT agent-contract authority during package emission. `T-IGX-039-A` (draft handoff, owner: the operator) already holds this item. Operator decision needed: this ticket does the work for that owner (recommended), or the plan moves to `T-IGX-039-A` and this ticket is closed. Nothing was run for this plan.

## 2. Scope and write set

This plan authorizes **diagnosis only**. Frozen write set:

```text
docs/project/maintainers/qualification/arch_freeze_program/continuation/kr/KR-24_SCAFFOLD_AUTHORITY.md
```

The record file is **new**. Plus the ticket file. The `xfail` marker, the scaffold and the authority stay unchanged. Any fix (test or product) needs a plan amendment with an exact write set and a new Operator digest.

The record holds base SHA, the failure under `--runxfail`, the failing authority rule, the owning module and the proposed fix with its files. Weakening the STRICT authority is not a proposal option.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. `uv run pytest "tests/unit/applications/test_mcp_surface_opt_in.py::test_scaffold_defaults_mcp_to_opt_in[product]" --runxfail -q` (expected red)
2. `uv run python -m scripts.governance.igx_gov ticket`

`T-IGX-039-A` files are not edited.

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-G.md` and no AI-tool attribution.

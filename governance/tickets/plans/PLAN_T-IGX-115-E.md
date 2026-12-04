# PLAN T-IGX-115-E — KR-18 contract-to-implementation edge: closure verification

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-18 (Z-D3): reported edge from `intergrax/applications/contracts/environment_profile/root.py` to `applications._shared`. At base `993c071ae` that file has no `_shared` import (one docstring mention); `e79f17f8a` and `5a13d33cc` on `development` address KR-18. The test was not run for this plan.

## 2. Scope and write set

Verification only. Frozen write set: the ticket file. If the node is green, record base SHA and output in the ticket and send the register closure request. If it is red, stop and report the edges; a fix needs a new plan and digest.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. `uv run pytest tests/unit/architecture/test_ebh_2d_d_application_contract_surface_recertification.py::test_whole_surface_forbids_contract_to_implementation_edges -q`
2. `uv run python -m scripts.governance.igx_gov ticket`

No red-first is claimed: the fix predates this ticket.

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-E.md` and no AI-tool attribution.

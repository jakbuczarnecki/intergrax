# PLAN T-IGX-115-D — KR-17 pymongo import outside the declared opens

Status: **FINAL FOR APPROVAL** (batch S1.4c, KR FIX). Not approved. Base read: `993c071ae`. FRZ rows: none identified for this known red.

## 1. State

KR-17 (Z-D2): `tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py::test_vendor_sdk_imports_stay_inside_provider_packages` allows `pymongo` only in modules named `.opens`; `intergrax/integrations/providers/document_store/mongodb/client.py` imports `pymongo.errors` inside a function (line 323 at base). The register `file_scope` names `relational_store/mongodb`, which is stale (correction request). Not re-run for this plan.

## 2. Scope and write set

Choice: fix the product, do not change the gate meaning (recommendation; the other option is an Operator decision and a different plan). Phase: **pre-G2**; product path, so it lands only when the RW train and the development hold allow it (ACT-N11). Frozen write set:

```text
intergrax/integrations/providers/document_store/mongodb/client.py
intergrax/integrations/providers/document_store/mongodb/opens.py
```

Plus the ticket file. `opens.py` gets a lazy accessor for the needed `pymongo.errors` classes; `client.py` uses it. Exception handling behaviour and lazy import (no `pymongo` import at module import) stay the same. The gate test is not edited.

## 3. Test contract

One pytest or ruff command per verification step; pytest only behind `D:\Projekty\_wt\_locks\pytest.lock` (`_acquire.py`).

1. Red-first at base and verification (same command): `uv run pytest tests/unit/runtime/integrations/test_document_store_vendor_category_cutover.py -q`
2. `uv run ruff check intergrax/integrations/providers/document_store/mongodb`
3. `uv run python -m scripts.governance.igx_gov ticket`

Live MongoDB behaviour is not proven by these commands; the reviewer names any further store test to run.

## Review and limits

Independent V reviewer (not the implementer, not the plan author). Register closure in `KNOWN_RED_REGISTER.md` and `known_red_register.v1.json` is a request to the ledger writer, never a write of this ticket. No skip, xfail, allowlist or waiver is added. Nothing here claims PASS, FRZ promotion, G2 or M3. Push, PR, merge and integration are human-only. Commits carry `Ref: governance/tickets/T-IGX-115-D.md` and no AI-tool attribution.

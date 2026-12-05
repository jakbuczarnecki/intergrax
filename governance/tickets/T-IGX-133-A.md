# T-IGX-133-A - EC04 definitions and EC program hygiene (NEW-DEF)

## Scope

ENTERPRISE CAMPAIGN stream S7, tasks EC-P-17, EC-P-19, EC-P-21 and EC-P-22. Documentation only.

## Plan digest

Plan digest: b23319f2f25376c7160b6991eceab229ffe224783d5de4c0c65202c6103c1d06

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-133-A.md`](plans/PLAN_T-IGX-133-A.md). Approved below.

## Renamed from T-IGX-122-A

This ticket was drafted as T-IGX-122-A. That id was already used on `development` (`b67131ca9`), so the orchestrator
assigned T-IGX-133-A. The approval recorded at `8a1439f3dc3bccaf21d489c3510a59f21e2621a1` covers the old id and the old
plan digest and is not carried over. Earlier commits keep their original `Ref:` trailer in history.

## Approved

Approved: operator-delegate @ 2026-12-05T09:37:13+01:00
Delegation: docs/project/maintainers/qualification/DELEGATION_RECORD_T-IGX-098-D_T-IGX-133-A.md@ab0242709664960b31c49b588030d28941c84d23
Delegate session: local_dad47e73-f77b-4eda-a0e3-05b9b8b9d520

Implementer session: local_d8e69df6-b08a-4ac7-8b9a-b92888262c49

Note dated 2026-12-05 (Operator decisions O-1 and O-5, commission in the delegation record): approves the plan digest
above and adopts the R15-R18 and R20 definitions of the EC04 document as canonical. The documents were drafted before
this approval. Documentation only; no gate is attested.

## Test contract

- `uv run python -m scripts.governance.igx_gov ticket` (run on the publication branch before push)

## Out of scope

Product, test and roadmap changes; EVOL-X and ARCH-FREEZE work; any G6, IIAC or FRZ verdict.

## Lifecycle state

plan_approved

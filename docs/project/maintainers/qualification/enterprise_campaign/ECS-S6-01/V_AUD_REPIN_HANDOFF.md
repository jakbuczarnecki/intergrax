# ECS-S6-01 — scoped V-AUD handoff (producer repin #2077)

Commission a **separate** V-AUD session (not the implementer). Do not mutate `independent_confirmation` in producer JSON.

## Subject

Producer joint qualification repinned to `6751dafefa564812cd8720680385490ee3d5c224` (#2077). Prior [INDEPENDENT_STATEMENT.md](INDEPENDENT_STATEMENT.md) binds to `8d35a86…` (#2072).

## In scope

- Confirm `qualification_revision` == worktree HEAD (or metadata-only ancestry rule in `check_joint_qualification.py`)
- `check_joint_qualification.py`, `test_ecs_s6_01_joint_qualification_gate.py`, S5-43/S5-44 structural checkers
- Spot re-run policy: at minimum manifest **R08** (authenticated strict); optional delta pytest for rows changed in git history `8d35a86…`..`0ccb6ac…` (governance-only path may allow structural confirmation without full R01–R19 repeat — auditor decides)
- Re-assess §4.1 P1–P4 @ `0ccb6ac…`; do not claim **EC PRODUCT COMPLETE** if P1/P3 remain open
- Publish updated `INDEPENDENT_STATEMENT.md` (new section or successor file) with explicit pin

## Out of scope

- Setting `independent_confirmation` in `JOINT_QUALIFICATION.json`
- ARCH-FREEZE FCS/M3 execution; **EC CLOSED**

## Producer inputs

- [JOINT_QUALIFICATION.json](JOINT_QUALIFICATION.json), [R01_R19_PRODUCER_BINDING.md](R01_R19_PRODUCER_BINDING.md)
- [EC_PRODUCT_COMPLETE_RECORD.md](EC_PRODUCT_COMPLETE_RECORD.md)
- Proof log: `.tmp/proof/ecs-s6-repin-head/run.log`
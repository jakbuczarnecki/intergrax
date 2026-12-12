# ECS-S5-37 - TENANT-X requalification: independent verdict (V-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md`
(task ECS-S5-37; sections 1.6, 1.8).

**Overall verdict: PASS.** The ECS-S5-37 acceptance is met on revision `38e9470039f09c5166c9295fc9fa484c6537fe5a`,
with the non-blocking limits and observations below. This report changes no qualification status, no findings
register and no producer file. It does not qualify any FRZ-TEN row.

## Independence

The verifier is a separate agent session that did not produce PR 1580, its runs or its records. Producer claims were
re-derived from the repository or rerun; none is accepted on the record's word. The verifier wrote only this file.

## Revision and scope

| Field | Value |
|---|---|
| Revision under test | `38e9470039f09c5166c9295fc9fa484c6537fe5a`, tree `1532203b6b48047bd82a259786bd015c30035992` |
| Audited PR head | `2d156d4fd1726dc564a03d8368f48de060489881` (adds only the files of this directory to the revision under test) |
| `origin/development` at audit time | `e4f72c4ec`; differs from the revision under test by one ECS-S2-02 evidence document, no product, test or gate file |
| Scope | gate set completeness, rerun, A3-012 disposition and its regression file, tenant isolation after S1 (C17), recorded limits |
| Platform | win32, CPython 3.12, `uv run pytest`, no xdist, named files only |
| Date | 2026-12-11 |

## Runs by the verifier

| Run | Target | Exit | Result | JUnit SHA-256 |
|---|---|---|---|---|
| V1 | the 16 `tests/qualification/tenant_x/test_*.py` files and `tests/qualification/pdc_x/d2_repair/test_d2r_task_scope_tenant.py` | 0 | 221 passed, 0 failed, 0 errors, 0 skipped (213 gate tests, 8 A3-012 tests) | `aa71435f2dd50e6e3cff24470fdfa389f4a96f82c15e71bd81851c3027e54fa9` |
| V2 | `s1_08`, `s1_12`, `s1_13` test files under `tests/qualification/enterprise_campaign/` | 0 | 26 passed | `6d3ba9ca4514c5be54e6491f0cfcdf865cf88d092bb529fc3476a8d56f92ca63` |
| V3 | the A3-012 regression file on the pre-fix code (`de384336d^` = `4397bfea0`), separate detached worktree | 1 | 6 failed, 2 passed | none |

V3 ran as `python -m pytest` with the audit worktree's virtual environment from the baseline worktree
(`PYTHONPATH=.`); the test file there is byte-identical to the current one. The baseline worktree was removed afterwards.

JUnit files and logs are session artifacts under `.tmp/session/ECS-S5-37-v/` and are not committed.
`igx_goal test-claim` answered `run` for V1 and V2; `test-record` was refused (`stale lease`, the goal is owned by
another session), so the goal record does not hold these two runs.

## Per-item verdict

| # | Item | Verdict | Basis |
|---|---|---|---|
| 1 | Set of TENANT-X gate files is complete | PASS | Derived independently: `tests/qualification/tenant_x/` holds exactly 16 collected `test_*.py` files and no other test-named file; they match the record's command 1 and the certification document's mechanical SSOT. Other references to `tenant_x` (EBH, QUAL-X, ROADMAP-REPLAY-X, PROD-Q, catalogues) are consumers owned by other stages, not TENANT-X gates. |
| 2 | Gates exit 0 on the revision under test | PASS | V1. Producer counts (213 and 8) and the four evidence SHA-256 digests match the committed blobs. |
| 3 | The regression file really tests A3-012 | PASS | It drives the real `build_default_memory_control_plane` with a fake only at the task-memory store port. V3: red on the pre-fix code for cross-tenant overwrite, cross-tenant forget, forget isolation, namespace injectivity, governance and the bound-tenant guard; V1: green. The 2 tests green before and after are controls. |
| 4 | A3-012 disposition "completed requalification" follows from the evidence | PASS | The defect is corrected by `de384336d`, a descendant of `5ccb72fc`; the missing tenant revalidation after that fix is supplied by V1; section 1.8 lists this disposition. It disposes the finding for ECS-S5-37 only (see limit L1). |
| 5 | Tenant isolation after the S1 changes (C17) is covered | PASS | V1 current-HEAD gates walk `intergrax/`, `agents/` and `applications/` of the present tree; V2 covers durable tenant-bound stores, foreign-tenant refusal at run-record write with no metric, and wrong-tenant HTTP requests. |
| 6 | Acceptance: gates exit 0 with an independent verdict; A3-012 dispositioned | PASS | Items 1-5. |

## Judgement on the recorded limits

**L1 - memory control plane in TENANT-X. Does not block.** The record is narrower than the facts allow in one respect:
no gate file names the memory control plane and no TENANT-X gate asserts TASK-scope behaviour, but the current-HEAD
mechanical inventory does discover its tenant carriers (4 records in `intergrax/memory/contracts/memory_control.py`,
2 in `intergrax/memory/default_memory_control_plane.py`). The behaviour is held by the PDC D2 regression file, proven
red/green above. The residual is real: that file is not a TENANT-X gate, so a TENANT-X-only run would not detect a
regression of the TASK namespace or guard. It stays with the tenant re-validation (T-B7-TEN-REVAL).

**L2 - production-delta gate pinned to `940e6219..5ccb72fc`. Does not block.** The pin is intentional in the gate and
confirmed in `_final_production_delta.py`; `5ccb72fc..38e94700` touches 1457 product paths (recounted) that this gate
does not see. The ECS-S5-37 acceptance asks for gate exit 0 on the revision, and the current-HEAD gates and V2 do run
against present code. The pin is EQOA-A5-011 (ECS-S3-07) and DP-59 (AFS-W5-01). This PASS is therefore not a claim
that all post-certification changes were reviewed for tenant isolation, nor that FRZ-TEN rows hold at the freeze SHA.

## Observations (non-blocking, producer files not edited)

- O1: `A3_012_DISPOSITION_RECORD.md` places T-B7-TEN-REVAL with `AFS-W5-01` and `AFS-W6-06`. In the ARCH-FREEZE
  specification its legacy reference is `AFS-W7-06` (inputs in `AFS-W6-06`); `AFS-W5-01` holds the DP-59 delta gate.
- O2: the producer records do not disclose the fake task-memory store used by the A3-012 file (Q4); disclosed in item 3.
- O3: Q6 applies. A later product correction (S3 or S5) moves the product-final revision and requires reclassification
  or rerun of this evidence.

# ECS-S5-37 - TENANT-X requalification run record

Contract C-RUN / C-AUD, verification V-RUN / V-AUD. Gap class G-IQ. Legacy refs: EC-25, EQO-X-05, EQOA-A3-012.
Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-37, sections 1.6, 1.9, 1.10).

**Independent verdict (V-AUD): PENDING.** This record is the producer's run evidence. It is not a verdict.

## Subject

| Field | Value |
|---|---|
| Revision | `38e9470039f09c5166c9295fc9fa484c6537fe5a` (`origin/development` at run time, after ECS-S1-13, `67c506525`) |
| Tree | `1532203b6b48047bd82a259786bd015c30035992` |
| Worktree | clean at run time (the records in this directory were written after the runs) |
| Date | 2026-12-11 |
| Platform | win32, CPython 3.12.11, `uv run`, no xdist |
| Claim | `igx_goal test-claim enterprise-campaign` answered `run`; both runs recorded with `test-record` |

## Commands and exit codes

Command 1, the sixteen TENANT-X gate test files, exit code **0**: 213 passed, 0 failed, 0 errors, 0 skipped.

```text
uv run pytest tests/qualification/tenant_x/test_r4_call_site_scanner.py
  tests/qualification/tenant_x/test_tenant_x_final_current_head.py
  tests/qualification/tenant_x/test_tenant_x_final_fast.py
  tests/qualification/tenant_x/test_tenant_x_final_r1_integrity.py
  tests/qualification/tenant_x/test_tenant_x_final_r1_r1_integrity.py
  tests/qualification/tenant_x/test_tenant_x_p0_current_head.py
  tests/qualification/tenant_x/test_tenant_x_p0_fast.py
  tests/qualification/tenant_x/test_tenant_x_r1_current_head.py
  tests/qualification/tenant_x/test_tenant_x_r1_fast.py
  tests/qualification/tenant_x/test_tenant_x_r2_current_head.py
  tests/qualification/tenant_x/test_tenant_x_r2_fast.py
  tests/qualification/tenant_x/test_tenant_x_r3_current_head.py
  tests/qualification/tenant_x/test_tenant_x_r3_fast.py
  tests/qualification/tenant_x/test_tenant_x_r4_current_head.py
  tests/qualification/tenant_x/test_tenant_x_r4_fast.py
  tests/qualification/tenant_x/test_tenant_x_replay_carrier_reclassification.py
  -v -rs --junitxml=.tmp/session/ECS-S5-37/junit_tenant_x.xml > .tmp/session/ECS-S5-37/tenant_x.log 2>&1
```

Command 2, the A3-012 regression file, exit code **0**: 8 passed, 0 failed, 0 errors, 0 skipped. It is not a TENANT-X
gate. It is added because the A3-012 disposition needs behavioural proof for the memory control plane, which no
TENANT-X gate exercises.

```text
uv run pytest tests/qualification/pdc_x/d2_repair/test_d2r_task_scope_tenant.py
  -v -rs --junitxml=.tmp/session/ECS-S5-37/junit_a3_012.xml > .tmp/session/ECS-S5-37/a3_012.log 2>&1
```

## Evidence digests

SHA-256 of the committed blobs under `evidence/`.

| File | SHA-256 |
|---|---|
| `evidence/junit_tenant_x.xml` | `a745d5f120a951e83808ec93798b503e672f63a898d4ebea515a02306c22be3d` |
| `evidence/tenant_x.log` | `b15576a1d30089d433683c19787ce6a0b681a130ace4cdeb2e5c534687a09592` |
| `evidence/junit_a3_012.xml` | `8d4c05a20f6081590792c8a444c21fc7c3a3a6c6cf6d124cf496002b63fd184c` |
| `evidence/a3_012.log` | `80d540394da76df2bf702284594b5087cd4ca9dd38f99aa960a5c04376fad18b` |

## Result

The TENANT-X gates exit 0 on the stated revision. No tenant isolation defect was observed by these runs, and no
product, test or gate file was changed. This does not claim more than the gates check; see the limits below.

## Limits for the verifier

- The TENANT-X production-delta gate is pinned to the historical range `940e6219..5ccb72fc`
  (`tests/qualification/tenant_x/_final_production_delta.py`). It does not look at later changes.
- `git diff --name-only 5ccb72fc..38e94700 -- intergrax agents applications` lists 1457 product paths. This run did
  not review that diff file by file. EQOA-A5-011 (open, not dispositioned here) records the pinned-gate weakness.
- No file under `tests/qualification/tenant_x/` refers to the memory control plane or `TaskMemoryCapability`.

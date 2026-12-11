# ECS-S5-37 - EQOA-A3-012 proposed disposition

Contract C-DSP (one disposition per item, section 1.8). Specification:
`docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (task ECS-S5-37).

**Status: PROPOSED. Independent verdict: PENDING.** The producer does not accept or close the finding; the findings
register is not edited by this change.

## Finding

EQOA-A3-012 (HIGH, CERTIFICATION_DRIFT): "TENANT-X closed-world certification missed unqualified TASK-scope memory
namespace (fixed after closure)". At the TENANT-X-FINAL revision `5ccb72fc` the memory control plane wrote TASK
memory under a request-scope namespace without tenant qualification or a bound-tenant guard.

## Proposed disposition: completed requalification

| Part of the finding | State on `38e9470039f09c5166c9295fc9fa484c6537fe5a` | Evidence |
|---|---|---|
| Product defect | Delivered earlier by `de384336d` (T-IGX-041-B): TASK write and delete use `task_namespace_for_tenant`, and the bound-tenant guard covers the task capability | `intergrax/memory/default_memory_control_plane.py`; run record command 2 (8 passed: cross-tenant overwrite, forget, collision, guard and scope-spoof negatives) |
| No tenant revalidation after the fix | TENANT-X gates re-run, exit 0 | `RUN_RECORD.md` command 1 (213 passed) |
| TENANT-X inventory gap | Recorded, not closed: no TENANT-X gate covers the memory control plane. Its tenant behaviour is held by the PDC D2 regression file above | `RUN_RECORD.md`, limits |

No new product correction was needed, so no red-first step applies (Q3). No red run against the pre-fix code was made
in this task.

## Not covered by this disposition

- T-B7-TEN-REVAL and the production-delta gate against the freeze revision (DP-59) stay with ARCH-FREEZE
  (`AFS-W5-01`, `AFS-W6-06`).
- EQOA-A5-011 (pinned production-delta gate, untenanted evaluation registry) is a separate finding and is not
  dispositioned here.

## What the independent verifier decides

1. Whether the gates exit 0 on the revision (acceptance of ECS-S5-37).
2. Whether "completed requalification" is a valid disposition of A3-012 given the recorded inventory gap.

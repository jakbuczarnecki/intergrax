# ECS-S6-01 — joint qualification (producer evidence)

## Status

**PENDING OPERATOR / V-AUD** — producer run records real exit codes at HEAD; implementer does not claim PASS or independent confirmation.

## Artifacts

| Artifact | Role |
|---|---|
| `joint_qualification_manifest.json` | R01–R19 command manifest |
| `run_joint_qualification.py` | Producer runner (`IGX_OPERATOR_HEAVY_TESTS=1`, checkpoint `ecs_s6_01_joint_qualification`) |
| `JOINT_QUALIFICATION.json` | Consolidated R01–R20 results + external gate placeholders |
| `check_joint_qualification.py` | Structural gate (20 IDs, PENDING independent confirmation only) |
| `JOINT_QUALIFICATION_RECORD.md` | Human-readable run summary |

## Gate

```text
uv run pytest tests/qualification/enterprise_campaign/s6_01/test_ecs_s6_01_joint_qualification_gate.py -q
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/check_joint_qualification.py
```

Re-run producer (Operator-mode heavy tests; long-running):

```text
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S6-01/run_joint_qualification.py
```

## Producer run @ `1d5f41c13068ec6d66ba112bac13d7cef9567972`

| Result | Count |
|---|---:|
| Green (exit 0) | 16 / 19 |
| `all_gates_green` | false |

**Residuals (R20):** R01, R16, R17

| ID | ECS | Symptom |
|---|---|---|
| R01 | ECS-S1-01 | `test_real_product_tree_passes` — registry projection scan exit 1 on product tree |
| R16 | ECS-S5-32 | Campaign C dossier committed JSON ≠ builder output |
| R17 | ECS-S5-27 | Campaign B closure — refresh anchor moved (`fastapi_router.py` tenant_id line) |

All other manifest gates (R02–R15, R18–R19) recorded exit 0 at this revision.

## Blockers to acceptance

- Clear R01, R16, R17 on the joint revision; then `all_gates_green` and V-AUD independent confirmation.
- External gates remain `UNAVAILABLE` until ARCH-FREEZE / EVOL-X / TRACE-X inputs exist.
- Publication on integration branch (C21) — campaign branch push may require Operator or guard parity (P5).
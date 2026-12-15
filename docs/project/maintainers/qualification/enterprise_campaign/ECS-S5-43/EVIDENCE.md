# ECS-S5-43 Evidence reuse classification (final) — evidence record

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-43)
- Rules: `ECS-S5-01/classify_evidence_reuse.py` (ECS-S5-01 equality dimensions)
- Joint qualification comparison revision: `8d35a86a6e0638d6c043137ba5c66acac83d42ca` (inventory pin `a3ca484201a870039925a07d756c21c3fc34400a`)

## Commands

```
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-01/classify_evidence_reuse.py \
  --revision a3ca484201a870039925a07d756c21c3fc34400a \
  --comparison-revision 8d35a86a6e0638d6c043137ba5c66acac83d42ca \
  --record-schema ecs_s5_43_final_classification.v1 \
  --record-title "ECS-S5-43 Evidence reuse classification (final)" \
  --s0-dir docs/project/maintainers/qualification/enterprise_campaign/ECS-S0-01 \
  --out-dir docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43

uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/annotate_invalidated_blockers.py
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/check_final_classification.py
```

## Results

- Items: 122; unclassified: 0
- INVALIDATED: 88 (each carries `exact_blocker` naming ECS-S6-01 rerun/rebind)
- REVALIDATION_REQUIRED: 34
- REUSED: 0
- `check_final_classification.py`: exit 0
- `tests/qualification/enterprise_campaign/s5_43/test_ecs_s5_43_final_classification_gate.py`: pass (recorded table plus seeded negative)

## Status

Producer evidence only. Task acceptance still requires upstream ECS-S5-01 rules satisfied at the true joint qualification revision, dependency tasks (ECS-S5-27, ECS-S5-32, ECS-S5-42, S3-09, S3-15, S1-14..16, S2-02/03) accepted, and an independent V-DOC review. INVALIDATED rows are named blockers, not reruns.
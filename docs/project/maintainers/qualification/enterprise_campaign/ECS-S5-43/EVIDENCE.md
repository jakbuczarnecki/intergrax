# ECS-S5-43 Evidence reuse classification (final) — evidence record

- Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S5-43)
- Rules: `ECS-S5-01/classify_evidence_reuse.py` (ECS-S5-01 equality dimensions)
- Joint qualification comparison revision: `20ce093db85b8ca13f1ccb24ff03dfcfc7a76d9e` (inventory pin `a3ca484201a870039925a07d756c21c3fc34400a`)

## Commands

```
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-01/classify_evidence_reuse.py \
  --revision a3ca484201a870039925a07d756c21c3fc34400a \
  --comparison-revision 20ce093db85b8ca13f1ccb24ff03dfcfc7a76d9e \
  --record-schema ecs_s5_43_final_classification.v1 \
  --record-title "ECS-S5-43 Evidence reuse classification (final)" \
  --s0-dir docs/project/maintainers/qualification/enterprise_campaign/ECS-S0-01 \
  --out-dir docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43

uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/annotate_invalidated_blockers.py
uv run python docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-43/check_final_classification.py
```

## Results

- Items: 122; unclassified: 0
- INVALIDATED: 101 (each carries `exact_blocker` naming ECS-S6-01 rerun/rebind)
- REVALIDATION_REQUIRED: 21
- REUSED: 0
- `check_final_classification.py`: exit 0
- `tests/qualification/enterprise_campaign/s5_43/test_ecs_s5_43_final_classification_gate.py`: pass (recorded table plus seeded negative)

## Status

Producer evidence only. Independent V-DOC handoff: [V_DOC_HANDOFF.md](V_DOC_HANDOFF.md). INVALIDATED rows carry exact blockers (P1 milestone still open). P1 index: [../ECS-S6-01/R01_R19_INDEPENDENT_INDEX.md](../ECS-S6-01/R01_R19_INDEPENDENT_INDEX.md).
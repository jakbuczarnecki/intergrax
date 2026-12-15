# ECS-S6-01 — R01–R19 producer binding (joint qualification)

Producer index for Part IV §4.1 **P1** (separate per-R acceptance with evidence). This file does **not** claim independent acceptance or **EC PRODUCT COMPLETE**.

- Joint qualification revision: `2dc892d22b01effc730df01e396c1ee16da97021` ([JOINT_QUALIFICATION.json](JOINT_QUALIFICATION.json), post-#2084 producer re-run)
- Independent ECS-S6-01 task acceptance: [INDEPENDENT_STATEMENT.md](INDEPENDENT_STATEMENT.md) @ `8d35a86…` (#2072); scoped re-V-AUD required to bind this repin
- Reuse posture @ comparison pin: [ECS-S5-43/CLASSIFICATION_RECORD.md](../ECS-S5-43/CLASSIFICATION_RECORD.md) (**0 REUSED**; P1 milestone still **NOT_MET**)

| R | ECS tasks | Exit @ pin | Gate command (from record) |
|---|---|---:|---|
| R01 | ECS-S1-01 | 0 | `uv run pytest tests/qualification/enterprise_campaign/s1_01/test_ecs_s1_01_registry_projection_absence_gate.py -q` |
| R02 | ECS-S1-02 | 0 | `uv run pytest tests/qualification/enterprise_campaign/s1_02/test_ecs_s1_02_real_collector_lifecycle.py -q` |
| R03 | ECS-S1-03 | 0 | `uv run pytest …/s1_03/test_ecs_s1_03_otlp_nonblocking_admission.py …/test_ecs_s1_03_admission_vs_execution_outcome.py -q` |
| R04 | ECS-S1-04 | 0 | `uv run pytest tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py -q` |
| R05 | ECS-S1-05 | 0 | `uv run pytest …/s1_05/test_ecs_s1_05_strict_composition_authority.py -q` |
| R06 | ECS-S1-06 | 0 | `uv run pytest …/s1_06/test_ecs_s1_06_policy_bundle_identity_provenance.py -q` |
| R07 | ECS-S1-07, ECS-S1-08 | 0 | See [JOINT_QUALIFICATION.json](JOINT_QUALIFICATION.json) `requirements[id=R07].command` |
| R08 | ECS-S1-13 | 0 | `uv run pytest …/s1_13/test_ecs_s1_13_authenticated_strict_gca_execution.py -q` |
| R09 | ECS-S1-09, ECS-S1-10, ECS-S1-12 | 0 | See record `R09` |
| R10 | ECS-S2-01 | 0 | See record `R10` |
| R11 | ECS-S2-03 | 0 | See record `R11` |
| R12 | ECS-S2-02 | 0 | See record `R12` |
| R13 | ECS-S3-09 | 0 | See record `R13` |
| R14 | ECS-S3-15 | 0 | See record `R14` |
| R15 | ECS-S5-43 | 0 | See record `R15` |
| R16 | ECS-S5-32 | 0 | See record `R16` |
| R17 | ECS-S5-27 | 0 | See record `R17` |
| R18 | ECS-S5-44 | 0 | See record `R18` |
| R19 | ECS-S1-16 | 0 | See record `R19` |

**P1 gap (unchanged):** producer green rows above do not transfer historical receipt/task V-AUD at older revisions; see [R01_R19_INDEPENDENT_INDEX.md](R01_R19_INDEPENDENT_INDEX.md). ECS-S5-43: 101 INVALIDATED / 21 REVALIDATION_REQUIRED @ comparison pin. Closing P1 requires independent per-R acceptance @ this pin and/or reuse closure per spec ECS-S5-43.
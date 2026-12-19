# ECS-S3-11 Mechanical classification and severity rating

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-11; contract C-DOC; evidence V-RUN, V-DOC).

## 1. Existing Code First

The register (`enterprise_debt_register/register.jsonl`, 1073 rows, sha256 `2e836568af97e4f5d88cf6b7bf32b42663a2a82f9ef586ffcf79ca9a21ad484a`) already carries `severity`, `severity_source` and `next_track`. It has no `classification` field (`register_class` is the nearest). `check_enterprise_debt_register` validates the register against `register_schema.json`, so adding fields would change a governed artifact. **The derivation is therefore a separate file** (`derivation.jsonl`); the register is untouched and no status was edited.

## 2. Derivation (`derive_classification.py`)

- classification = `register_class`; `UNKNOWN` if the row's `source_dossier_path` is absent or its file does not exist (4 rows: EDER-N-0001..0004, untracked `ws:` source).
- severity = the existing rating when `severity_source` is `AUDIT_FINDING` or `REGISTER_TOKEN`, or `OWNER_RATED` with a matching `severity_rating_log.jsonl` record; otherwise `UNKNOWN` (the 37 `UNRATED` rows). Per `SEVERITY_RATING_RUBRIC.md` section 3 no severity is computed from other fields; the derivation carries authority ratings only.
- track = `next_track`; `UNCLASSIFIED` becomes `UNKNOWN` (423 rows).
- `lifecycle_state` is copied unchanged; `closed_by_derivation` is 0.

## 3. Run record

| Item | Value |
|---|---|
| Command | `python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-11/derive_classification.py --output-dir <dir>` |
| Run 1 `derivation.jsonl` sha256 | `1314fd2a6fa494ca740e0a14c0c484e15d3c1e0918199831f7241624978830ed` |
| Run 2 `derivation.jsonl` sha256 | `1314fd2a6fa494ca740e0a14c0c484e15d3c1e0918199831f7241624978830ed` (identical) |
| Run 1 / 2 `delta.json` sha256 | `3dd1d1d07a54b1caaab2fac0de73b567d9fd3794f6e6ae108bd0c5ca58488cca` (identical) |
| `check_enterprise_debt_register` | `OK`, exit 0 |

## 4. Delta (from `delta.json`)

| Field | Before | After | Rows changed |
|---|---|---|---|
| classification | absent on 1073 | 1069 classified, 4 UNKNOWN | 1073 |
| severity | 1036 rated, 37 UNRATED | 1036 carried, 37 UNKNOWN | 37 (label only) |
| track | 650 tracked, 423 UNCLASSIFIED | 650 tracked, 423 UNKNOWN | 423 (label only) |

Every row has a classification, severity and track value (UNKNOWN where the input is missing). No row closed: `lifecycle_state` unchanged on all 1073.

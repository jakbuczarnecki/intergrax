# ECS-S3-12 Evidence-debt owner confirmation

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-12; gap class G-DEC; contract C-DEC; evidence V-DEC; decision D-2, OD-EQO-09).

**Status: owner confirmation recorded for 1073/1073 rows. Acceptance of the task still needs the independent V-DEC review; none is claimed here.** This task took no new Operator decision and invented no owner: every confirmation cites an existing Operator decision record. The register (`register.jsonl`, sha256 `2e836568af97e4f5d88cf6b7bf32b42663a2a82f9ef586ffcf79ca9a21ad484a`, 1073 rows, elevated path) and every row status are unchanged.

## 1. Method (`confirm_owners.py`)

Rows are split into cohorts. The five owner-gap lists are parsed from `EQO_E03_OPERATOR_PACKET_DRAFT.md` (MISSING 15, UNMAPPED 14, SHARED_UNRESOLVED 75, ROLE_NOT_OWNER 12, GENERIC_NOT_AN_OWNER 4 = 120 rows; they equal the pre-apply `owner_status` buckets at DOC_PIN 8cee3c5a9). Of the remaining 953 rows, those with owner `OPERATOR` are the 132 `OPERATOR_ONLY` cohort; the other 821 are `SINGLE_PROPOSED`.

| Cohort | Rows | Existing record cited | State |
|---|---|---|---|
| SINGLE_PROPOSED | 821 | OD-EQO-09=A (Operator, 2026-11-26, OP-EC-01): `eqo_closure/orchestration/EQO_ORCHESTRATION_STATE.json` (`OD-EQO-09`), authority also in `eqo_closure/EQO_PIN_BIND.json`; vocabulary DP-47 | CONFIRMED (owner in the 55-ID vocabulary, register `owner_status=CONFIRMED`) |
| OPERATOR_ONLY | 132 | EC-14 D1 (Operator, 2026-12-07): `enterprise_debt_register/README.md` section 11 | CONFIRMED |
| Gap lists | 120 | OD-EQO-09=A (Operator, 2026-11-26, OP-EC-01): "confirm 821 SINGLE_PROPOSED + 120 gap owners = 941 CONFIRMED; keep 132 OPERATOR_ONLY" (`EQO_ORCHESTRATION_STATE.json`) | CONFIRMED |

Why the 120 gap rows are now CONFIRMED (revision of the earlier conservative reading): the Operator's recorded decision OD-EQO-09=A names the 120 gap owners explicitly and the arithmetic closes (821 + 120 = 941 confirmed; 941 + 132 OPERATOR_ONLY = 1073). The `owner_ref` of each of the 120 is in the 55-ID vocabulary and the register `owner_status` is CONFIRMED (applied under that decision, T-IGX-090-B). The earlier pending reading rested on the packet draft listing no proposed `owner_ref` for them; the later accepted decision supersedes the draft. A row is confirmed only if its register owner is in the vocabulary and `owner_status=CONFIRMED`, otherwise it stays INGESTED_PENDING. `accountable_person` is null on all 1073 rows (no person assigned; program owners only, a separate Operator assignment per README section 6).

## 2. Counts

| Measure | Value |
|---|---|
| Rows | 1073 |
| CONFIRMED | 1073 |
| INGESTED_PENDING | 0 |
| Missing rows (register id absent from output) | 0 |
| Double rows | 0 |

With no row pending, no owner-gap blocker remains; `pending_by_owner.json` is `{}`. A pending row, if the check ever finds one, would carry an exact blocker in `owner_confirmation.jsonl`.

## 3. Run record

| Item | Value |
|---|---|
| Command | `python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-12/confirm_owners.py --output-dir <dir>` |
| Run 1 exit / Run 2 exit | 0 / 0 |
| Run 1 and 2 `owner_confirmation.jsonl` sha256 | `b1e460c6b9e20ddda67408c220c1da7e5a008681d122b262b27b575228a2a8ad` (identical) |
| Run 1 and 2 `pending_by_owner.json` sha256 | `ca3d163bab055381827226140568f3bef7eaac187cebd76878e0b63e9e442356` (identical) |
| Output | rows 1073, confirmed 1073, pending 0, missing 0, double 0 |
| `uv run python -m scripts.governance.check_enterprise_debt_register` | `OK: enterprise debt register check`, exit 0 |

## 4. Downstream

ECS-S3-14 and ECS-S3-15 are no longer blocked by owner confirmation (their dependency ECS-S3-12 holds a confirmed owner for every row). ECS-S3-14 still needs D-2 for any new accepted exception or BLOCKS change; ECS-S3-15 still needs its other criteria (decided audit need, impact).

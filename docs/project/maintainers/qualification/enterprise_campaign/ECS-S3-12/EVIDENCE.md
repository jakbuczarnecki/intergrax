# ECS-S3-12 Evidence-debt owner confirmation

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-12; gap class G-DEC; contract C-DEC; evidence V-DEC; decision D-2, OD-EQO-09).

**Status: record only. Acceptance is not claimed.** No owner was confirmed by this task and no Operator decision was taken. The register (`register.jsonl`, sha256 `2e836568af97e4f5d88cf6b7bf32b42663a2a82f9ef586ffcf79ca9a21ad484a`, 1073 rows, elevated path) and every row status are unchanged.

## 1. Method (`confirm_owners.py`)

Rows are split into cohorts. The five owner-gap lists are parsed from `EQO_E03_OPERATOR_PACKET_DRAFT.md` (MISSING 15, UNMAPPED 14, SHARED_UNRESOLVED 75, ROLE_NOT_OWNER 12, GENERIC_NOT_AN_OWNER 4 = 120 rows; they equal the pre-apply `owner_status` buckets at DOC_PIN 8cee3c5a9). Of the remaining 953 rows, those with owner `OPERATOR` are the 132 `OPERATOR_ONLY` cohort; the other 821 are `SINGLE_PROPOSED`.

| Cohort | Rows | Existing record cited | State |
|---|---|---|---|
| SINGLE_PROPOSED | 821 | OD-EQO-09=A (Operator, 2026-11-26, OP-EC-01): `eqo_closure/orchestration/EQO_ORCHESTRATION_STATE.json` (`OD-EQO-09`), authority also in `eqo_closure/EQO_PIN_BIND.json`; vocabulary DP-47 | CONFIRMED (owner in the 55-ID vocabulary, register `owner_status=CONFIRMED`) |
| OPERATOR_ONLY | 132 | EC-14 D1 (Operator, 2026-12-07): `enterprise_debt_register/README.md` section 11 | CONFIRMED |
| Gap lists | 120 | OD-EQO-09=A states "120 gap owners" in batch, but see below | INGESTED_PENDING |

Why the 120 gap rows stay pending (conservative reading): the packet lists them with no proposed `owner_ref` (`—`) and `README.md` section 10 says the 14 `OWNER_MISSING` rows need assignments by the Operator; no record names a per-row owner for any of the 120. The `owner_ref` now in the register was set by the T-IGX-090-B apply. If the Operator states that OD-EQO-09=A already settled these owners row by row, the 120 become CONFIRMED by that statement; this task does not decide that. `accountable_person` is null on all 1073 rows (no person assigned).

## 2. Counts

| Measure | Value |
|---|---|
| Rows | 1073 |
| CONFIRMED | 953 |
| INGESTED_PENDING | 120 |
| Missing rows (register id absent from output) | 0 |
| Double rows | 0 |

Each pending row carries an exact blocker (who: Operator, decision D-2 / OD-EQO-09 row-level; what: a record naming the row id and the owner; unblocks: that record) in `owner_confirmation.jsonl`.

## 3. Pending owner confirmations per owner (Operator/owner decision package input)

Owner shown is the register `owner_ref` to be confirmed; the gap bucket is in parentheses. Decision-maker for every entry: the Operator (D-2), or the named owner program with an Operator-assigned `accountable_person` (README section 6).

| Owner | Rows | Pending rows (gap bucket) |
|---|---|---|
| `ARCH-FREEZE` | 20 | EDER-F-0018 (SHARED_UNRESOLVED), EDER-F-0024 (SHARED_UNRESOLVED), EDER-F-0034 (SHARED_UNRESOLVED), EDER-F-0037 (SHARED_UNRESOLVED), EDER-F-0101 (SHARED_UNRESOLVED), EDER-F-0121 (SHARED_UNRESOLVED), EDER-F-0122 (SHARED_UNRESOLVED), EDER-F-0181 (SHARED_UNRESOLVED), EDER-F-0183 (GENERIC_NOT_AN_OWNER), EDER-F-0235 (UNMAPPED), EDER-F-0239 (UNMAPPED), EDER-D-0002 (MISSING), EDER-D-0009 (ROLE_NOT_OWNER), EDER-D-0010 (ROLE_NOT_OWNER), EDER-D-0011 (ROLE_NOT_OWNER), EDER-D-0019 (MISSING), EDER-D-0039 (GENERIC_NOT_AN_OWNER), EDER-D-0042 (GENERIC_NOT_AN_OWNER), EDER-D-0084 (SHARED_UNRESOLVED), EDER-X-0044 (MISSING) |
| `COMPAT-X` | 1 | EDER-F-0094 (SHARED_UNRESOLVED) |
| `CONFIG-X` | 1 | EDER-D-0022 (GENERIC_NOT_AN_OWNER) |
| `CTRL-X` | 2 | EDER-F-0096 (SHARED_UNRESOLVED), EDER-F-0104 (SHARED_UNRESOLVED) |
| `DIST-SCALE-X` | 1 | EDER-F-0026 (SHARED_UNRESOLVED) |
| `DOMAIN:GOVERNANCE` | 1 | EDER-F-0124 (UNMAPPED) |
| `DOMAIN:INTEGRATIONS` | 2 | EDER-F-0129 (SHARED_UNRESOLVED), EDER-F-0157 (SHARED_UNRESOLVED) |
| `DOMAIN:LLM-BOUNDARY` | 1 | EDER-F-0125 (SHARED_UNRESOLVED) |
| `DOMAIN:OBSERVABILITY` | 3 | EDER-D-0709 (SHARED_UNRESOLVED), EDER-D-0710 (SHARED_UNRESOLVED), EDER-D-0711 (SHARED_UNRESOLVED) |
| `DOMAIN:PLATFORM-PLUGINS` | 1 | EDER-F-0232 (UNMAPPED) |
| `DOMAIN:RAG` | 1 | EDER-F-0236 (UNMAPPED) |
| `DUP-X` | 2 | EDER-F-0190 (SHARED_UNRESOLVED), EDER-D-0633 (SHARED_UNRESOLVED) |
| `EBH-5` | 8 | EDER-D-0217 (UNMAPPED), EDER-D-0218 (UNMAPPED), EDER-D-0219 (UNMAPPED), EDER-D-0220 (UNMAPPED), EDER-D-0763 (UNMAPPED), EDER-D-0764 (UNMAPPED), EDER-D-0765 (UNMAPPED), EDER-D-0766 (UNMAPPED) |
| `EBH-6` | 6 | EDER-F-0058 (SHARED_UNRESOLVED), EDER-F-0211 (SHARED_UNRESOLVED), EDER-D-0035 (ROLE_NOT_OWNER), EDER-D-0036 (ROLE_NOT_OWNER), EDER-D-0037 (ROLE_NOT_OWNER), EDER-D-0644 (SHARED_UNRESOLVED) |
| `EBH-7` | 4 | EDER-F-0099 (SHARED_UNRESOLVED), EDER-F-0187 (SHARED_UNRESOLVED), EDER-F-0189 (SHARED_UNRESOLVED), EDER-F-0207 (SHARED_UNRESOLVED) |
| `EVOL-X` | 2 | EDER-F-0147 (SHARED_UNRESOLVED), EDER-F-0234 (SHARED_UNRESOLVED) |
| `HARNESS` | 4 | EDER-F-0017 (SHARED_UNRESOLVED), EDER-F-0097 (SHARED_UNRESOLVED), EDER-F-0143 (SHARED_UNRESOLVED), EDER-F-0160 (SHARED_UNRESOLVED) |
| `HIST-CAMPAIGN` | 8 | EDER-F-0035 (SHARED_UNRESOLVED), EDER-F-0084 (SHARED_UNRESOLVED), EDER-F-0203 (SHARED_UNRESOLVED), EDER-D-0072 (ROLE_NOT_OWNER), EDER-D-0073 (ROLE_NOT_OWNER), EDER-D-0074 (ROLE_NOT_OWNER), EDER-D-0075 (ROLE_NOT_OWNER), EDER-D-0086 (ROLE_NOT_OWNER) |
| `IIAC-GOV-1` | 1 | EDER-F-0036 (SHARED_UNRESOLVED) |
| `MCP-SERVER-X` | 2 | EDER-F-0238 (SHARED_UNRESOLVED), EDER-D-0105 (MISSING) |
| `OPERATOR` | 2 | EDER-D-0168 (ROLE_NOT_OWNER), EDER-D-0171 (UNMAPPED) |
| `PDC-X` | 2 | EDER-F-0007 (SHARED_UNRESOLVED), EDER-F-0215 (SHARED_UNRESOLVED) |
| `PDC-X:D4` | 1 | EDER-F-0149 (SHARED_UNRESOLVED) |
| `PDC-X:D6` | 4 | EDER-F-0039 (SHARED_UNRESOLVED), EDER-F-0159 (SHARED_UNRESOLVED), EDER-F-0169 (SHARED_UNRESOLVED), EDER-F-0192 (SHARED_UNRESOLVED) |
| `PDC-X:D8` | 1 | EDER-F-0148 (SHARED_UNRESOLVED) |
| `PRE-ENT` | 1 | EDER-F-0170 (SHARED_UNRESOLVED) |
| `PROD-Q` | 15 | EDER-F-0010 (SHARED_UNRESOLVED), EDER-F-0105 (SHARED_UNRESOLVED), EDER-D-0046 (MISSING), EDER-D-0048 (MISSING), EDER-D-0050 (MISSING), EDER-D-0051 (MISSING), EDER-D-0052 (MISSING), EDER-D-0053 (MISSING), EDER-D-0054 (MISSING), EDER-D-0055 (MISSING), EDER-D-0056 (MISSING), EDER-D-0060 (MISSING), EDER-D-0061 (MISSING), EDER-D-0474 (SHARED_UNRESOLVED), EDER-D-0475 (SHARED_UNRESOLVED) |
| `QUAL-X` | 8 | EDER-F-0055 (SHARED_UNRESOLVED), EDER-F-0076 (SHARED_UNRESOLVED), EDER-F-0103 (SHARED_UNRESOLVED), EDER-F-0216 (SHARED_UNRESOLVED), EDER-X-0040 (SHARED_UNRESOLVED), EDER-X-0041 (SHARED_UNRESOLVED), EDER-X-0042 (SHARED_UNRESOLVED), EDER-X-0043 (SHARED_UNRESOLVED) |
| `ROADMAP-REPLAY-X` | 1 | EDER-F-0163 (SHARED_UNRESOLVED) |
| `STATE-X` | 2 | EDER-F-0133 (SHARED_UNRESOLVED), EDER-F-0168 (SHARED_UNRESOLVED) |
| `TENANT-X` | 5 | EDER-F-0092 (SHARED_UNRESOLVED), EDER-F-0093 (SHARED_UNRESOLVED), EDER-F-0115 (SHARED_UNRESOLVED), EDER-F-0136 (SHARED_UNRESOLVED), EDER-F-0167 (SHARED_UNRESOLVED) |
| `TOOL-LIFE-X` | 3 | EDER-F-0025 (SHARED_UNRESOLVED), EDER-F-0033 (SHARED_UNRESOLVED), EDER-F-0209 (SHARED_UNRESOLVED) |
| `TRACE-X` | 4 | EDER-F-0011 (SHARED_UNRESOLVED), EDER-F-0049 (SHARED_UNRESOLVED), EDER-F-0078 (SHARED_UNRESOLVED), EDER-F-0199 (SHARED_UNRESOLVED) |

## 4. Run record

| Item | Value |
|---|---|
| Command | `python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-12/confirm_owners.py --output-dir <dir>` |
| Run 1 exit / Run 2 exit | 0 / 0 |
| Run 1 `owner_confirmation.jsonl` sha256 | `6b65f56b6ec782a90d0d6d3501250661cb850c67e6320a9461555718073755c9` |
| Run 2 `owner_confirmation.jsonl` sha256 | `6b65f56b6ec782a90d0d6d3501250661cb850c67e6320a9461555718073755c9` (identical) |
| Run 1 / 2 `pending_by_owner.json` sha256 | `9cb8fce5881e13f5de991d247b27613b9ad35207ca000961268cc8f85c7207a3` (identical) |
| `uv run python -m scripts.governance.check_enterprise_debt_register` | `OK: enterprise debt register check`, exit 0 |

## 5. Pending

- Operator decision D-2 on the 120 gap-list owners (section 3). Until then those rows stay INGESTED; ECS-S3-15 cannot mark them TRIAGED.
- Acceptance of this task needs an independent V-DEC review; none is claimed here.

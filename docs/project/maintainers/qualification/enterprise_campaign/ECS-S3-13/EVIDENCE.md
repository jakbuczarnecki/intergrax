# ECS-S3-13 Independent audit references

Specification: `docs/project/maintainers/delivery-specifications/ENTERPRISE_CAMPAIGN_DELIVERY_SPECIFICATION.md` (ECS-S3-13; contract C-AUD; evidence V-AUD).

Status: evidence only. Acceptance is not claimed; no audit is marked done. The register and every status are untouched (elevated path).

## 1. Method

`derive_audit_refs.py` reads `enterprise_debt_register/register.jsonl`, the ECS-S3-11 `derivation.jsonl` and `ARCH_FREEZE_SHA_LADDER.md`, and writes `audit_refs.jsonl` (one row per in-scope row, sorted by `reg_id`, sorted keys, no clock, no git).

- `RESOLVED`: `independent_audit_binding.existing_audit_ref` is an existing file naming an exact revision on its `Evidence pin` / `Source SHA` line; recorded as `<path> @ <sha>`.
- `FREEZE_BLOCKER`: binding campaign is `ARCH-FREEZE`; the named audit (`ARCH-FREEZE:<node>`) has no exact revision because the ladder rungs G2, R, FCS, M3 are `NOT SET` (read at run time from the ladder: all four unset). Settled in ECS-S7-07.
- `MISSING_REF_BLOCKER`: audit need yes without a reference, or an existing-audit file that is missing or names no revision.

## 2. How "audit need = yes" was determined

Field `needs_independent_audit` in the register (reason in `needs_independent_audit_reason`, mostly "WP-12 effective audit need 'yes'" and "ARCH-FREEZE BLOCKS or severity BLOCKER/HIGH"). Counts over 1073 rows: yes 174, no 417, tbd 482. The 174 `yes` rows are exactly the 174 rows carrying `independent_audit_ref` (no `yes` row lacks a reference; no `no`/`tbd` row carries one).

Exact blocker (undecided): 482 rows are `tbd` (415 + 48 "impact class UNKNOWN: decide after the impact is classified" and others). Their audit need is not decided, so they are not in the "decided yes" scope; the decision is owned by the ECS-S3-14 impact work and the ECS-S3-15 TRIAGED criterion "decided audit need". This task takes no decision on them.

## 3. Counts per resolution (174 rows)

| Resolution | Rows |
|---|---|
| RESOLVED | 47 |
| FREEZE_BLOCKER | 127 |
| MISSING_REF_BLOCKER | 0 |
| unresolved without blocker | 0 |

RESOLVED, by audit (pin): WB11 10, WB04 7, WB02 6, WB05 5, WB01 3, WB03 3, WB07 3, WB09 2, WB10 3, WB12 3 (all `@ 28c27cb896d02e0185b9fa02047411fa152f6469`); EQO-C-01-AUD 1 and EQO-C-02-AUD 1 (`@ 8bdb0038d7a8fe506b5490a0ec2acad227e6b938`). Their historical verdicts are FAIL 30, BLOCKED 15, SESSION_E_RECORDED 2, and all carry `re_audit_on_freeze_sha=true`: they resolve to a revision-bound audit, but that audit is not a pass and a freeze-SHA re-audit remains (ECS-S7-07).

FREEZE_BLOCKER, by named audit: PT-Q02-W4 39, PT-Q12 21, W8-PROMOTE-ADM 16, PT-FC-REPLAY 12, PT-Q06 9, W7-IIAC-EVOL-ENT 8, PT-Q10 6, PT-Q08-Q09-Q11 4, PT-Q07 4, PT-S01-S06-CI 4, PT-VBN 4.

Observation: the specification text says all 174 are bound to ARCH-FREEZE audits; the register binds 47 to Campaign B-1 / C EQO audits and 127 to ARCH-FREEZE. The register was followed.

## 4. Runs

| Command | Exit | Result |
|---|---|---|
| `python docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-13/derive_audit_refs.py --output-dir .tmp/s313/r1` | 0 | rows 174 |
| same, `--output-dir .tmp/s313/r2` | 0 | rows 174 |
| `uv run python -m scripts.governance.check_enterprise_debt_register` | 0 | `OK: enterprise debt register check` |

`audit_refs.jsonl` sha256, run 1 and run 2 (identical): `0a02072bfdb27b0ecaf93e1fdce94c19cc95aa72e0f74403a681459cce63706d`.

## 5. Addendum: references without a binding (ECS-S3-13-FIX, development at 24a990d15)

The register now carries 23 rows with `independent_audit_ref` set and `independent_audit_binding` null, all `CLOSED_VERIFIED`; the script crashed on them (`TypeError` at the `audit_campaign` read). Sections 1 to 4 and `audit_refs.jsonl` remain the point-in-time record of the earlier 174-row run and are not regenerated.

New class `REF_WITHOUT_BINDING`: reference present, binding missing. It is never `RESOLVED` and never counted as a bound audit (fail-closed: the binding is the only source of the audit campaign and revision rule; the spec does not settle this case). Like every other blocker class it is reported and does not change the exit status, which the script's contract keeps at 0. Run at 24a990d15: rows 197 = RESOLVED 47, FREEZE_BLOCKER 127, REF_WITHOUT_BINDING 23.

Rows (reference set by): EDER-F-0035, 0036, 0042, 0046, 0083, 0108, 0131, 0137, 0142, 0147, 0150, 0170, 0201, 0218, 0227, 0231, 0239 (#1648, 17a23cd94); EDER-F-0091, 0134, 0158, 0159 (#1583, a402a40c5); EDER-N-0001, EDER-N-0002 (56eaa3275, ECS-S5-39). The references are closure verification records pinned `<path>@<sha>`; they carry no binding data (campaign, node, re-audit flag), so the binding is owed by the row owners. The register is not edited here.

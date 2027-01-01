# W8-02 FREEZE evidence bundle and post-freeze ENT baseline

**DRAFT - PREPARED BEFORE ENTRY - NOT EVIDENCE**

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, AFS-W8-02 (N1, N2, N12).

`AFP/` = `docs/project/maintainers/qualification/arch_freeze_program/`; `Q/` = `docs/project/maintainers/qualification/`. M3 = `af686cd497310f2133eae49caac86428a2a77546`, G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, R = `24831cb8d05be44ae176e6b7445c55ebad2aa9da`, FCS = M3.

Acceptance (specification): "bundle digests verify; baseline JSON changed only via allowlist." Results: evidence bundle; post-freeze ENT baseline; OD-AF-16b row.

## Bundle manifest

A listed path is an existing record, not a verdict of this task. `sha256` is computed when the bundle is assembled.

| Item | Task | Existing record | sha256 |
| --- | --- | --- | --- |
| certifying run and lock | W7-01, W7-02 | `Q/ARCH_FREEZE_SHA_LADDER.md`; `AFP/w7_records/AFS_W7_02_FREEZE_CERTIFYING_RUN_RECORD.md`; `AFP/w7_records/AFS_W7_05_FINAL_CERT_RUN_RESULTS_M3.md` | `<sha256>` |
| B6 at M3 | W6-11 | `Q/EBH_7_B6_G9_VERDICT_RECORD.md` | `<sha256>` |
| ECAP 2.C | W7-03 | `AFP/w7_records/AFS_W7_03_ECAP_2C_M3_AF686CD4_RECORD.md` | `<sha256>` |
| VBN verdicts (7) | W7-04 | `AFP/w7_records/AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md` | `<sha256>` |
| family row verdicts | W7-05..W7-20 | `AFP/w7_records/AFS_W7_21_PROMOTION_MAP_M3.md` and the rulings it cites | `<sha256>` |
| counters and entry map | W7-21, W7-22 | `AFP/w7_records/AFS_W7_21_COUNTERS_RECORD_M3.md`, `AFS_W7_22_RM499_ENTRY_MAP_M3.md`, `AFS_W7_22_L499_CHECK_FIRST_VERDICT_M3.md`; second L499 check `<path>` | `<sha256>` |
| ENTRY record | W7-22 | `<path>` (not recorded) | `<sha256>` |
| publication ladder rows | W7-23 | `Q/ARCH_FREEZE_SHA_LADDER.md` | `<sha256>` |
| PFP-VERIFY record | W8-01 | `<path>` | `<sha256>` |
| IIAC activation and RB-2 g9 | W4-02 | `Q/IIAC_OD_ACTIVATION_ARCH_FREEZE_RB2_G9_2026-12-28.md`, `Q/IIAC_POLICY_ACTIVATION_RECORD.json`, `Q/iiac_evidence/ARCH-FREEZE/RB-2/g9/` | `<sha256>` |
| R and FCS records | W4-03, W4-04 | `AFP/AFS_W4_03_R_DIFF_RECORD.md`, `AFP/AFS_W4_04_FCS_G9_RECORD.md` | `<sha256>` |
| frozen manifests | W3G-05 | `AFP/manifests/FINAL_INDEX.json` (`g2_commit` = G2) | `<sha256>` |
| pre-freeze ENT baseline | W5-11 | `AFP/AFS_W5_11_PRE_FREEZE_BASELINE_RECORD.md`, `AFS_W5_11_BASELINE_ARCHIVE_RECORD.md` | `<sha256>` |

A result produced at another SHA is listed with its original SHA and the independent equivalence confirmation (section 1.8a rule 2).

## Post-freeze ENT baseline

| Field | Value |
| --- | --- |
| location (OD-AF-17 A) | `tests/qualification/ent_audit_x/ENTERPRISE_AUDIT_BASELINE.json` |
| accepted baseline today (pre-freeze) | `38db01540ecb797108ae6d9a054f23205f96f675` (OD-ENT-01, ladder row `ACCEPTED_BASELINE_SHA`) |
| new accepted SHA, digest, run id | `<values>` |
| OD-AF-16b row | `<decision id>`; OPEN in the register |

`promote_accepted_baseline` (`intergrax/platform/enterprise_audit/baseline.py`, read only) requires: a candidate baseline from a certifying FREEZE bootstrap, a closed evidence bundle whose `qualification_sha` equals the record's `test_execution_sha`, and a signed operator-decision record in the OD-ENT-01 form. So this task needs:

- a FREEZE run at M3 with `--bootstrap-candidate --evidence-bundle`, unless an existing bundle meets these conditions (not determined). The Operator is told before it starts;
- an OD-ENT-01-form record for the post-freeze promotion in addition to the OD-AF-16b row. Who signs it is not determined.

Command forms (not run; `<...>` open):

```text
uv run python -m scripts.enterprise_audit.run_enterprise_audit --mode FREEZE --bootstrap-candidate --evidence-bundle --output-dir <dir>
uv run python -m scripts.enterprise_audit.run_enterprise_audit promote-baseline --od-record <od.json> --evidence-dir <dir>
```

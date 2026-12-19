# AFS-W7-03 ECAP section 2.C independent verdict record at M3'

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-03).

## Subject

M3' = `4ca3faaa6c935424ecfb4ac027ae6222317cb412`, per OD-AF-14A.

## Run

- GHA run `50449062897`, workflow `enterprise-audit-nightly.yml`, `workflow_dispatch` with mode=FREEZE.
- Ref `qual/w7-02-m3prime` = `4ca3faaa`; conclusion `success`.
- Dispatched by the orchestrator on 2026-12-19.

## Report

`AFS_W7_03_evidence/enterprise_audit_report.json`: audit_mode FREEZE, certifying_run true, status PASS, current_sha `4ca3faaa6c935424ecfb4ac027ae6222317cb412`, 0 findings, 91/91 checks executed, 0 skipped, coverage FULL.

## Classification register

Empty (`AFS_W7_03_evidence/ecap_2c_classification.json`: `"findings": []`), because the report has 0 findings.

## Executable

```
uv run python scripts/qualification/ecap_section_2c_gate.py --report .tmp/proof/w7-03/run-50449062897/ent-audit-nightly-FREEZE/nightly-FREEZE/enterprise_audit_report.json --classification .tmp/proof/w7-03/ecap_2c_classification.json --mode FREEZE --expected-sha 4ca3faaa6c935424ecfb4ac027ae6222317cb412 --as-of 2026-12-19 --output .tmp/proof/w7-03/ecap_2c_verdict.json
```

Exit 0 (`AFS_W7_03_evidence/ecap_2c_gate_run.txt`, last line `exit=0`).

## Verdict JSON

```json
{
  "as_of": "2026-12-19",
  "audit_sha": "4ca3faaa6c935424ecfb4ac027ae6222317cb412",
  "blocker": [],
  "expired_debt": [],
  "findings_total": 0,
  "mode": "FREEZE",
  "unclassified": [],
  "verdict": "PASS"
}
```

## Independent verdict (V-AUD)

`AFS_W7_03_evidence/ECAP_2C_INDEPENDENT_VERDICT.md`: independent read-only igx-reviewer (not a producer of the evidence), 2026-12-19. Final line:

> ECAP 2.C VERDICT: PASS 4ca3faaa6c935424ecfb4ac027ae6222317cb412 FREEZE certifying run 91/91 executed, 0 skipped, 0 findings; gate exit 0 with BLOCKER=0, unclassified=0, expired debt=0

## Recorded limitations

- The report's own limitation: Path B, FRZ-PRD live qualification dimension remains OPEN (see QUALIFICATION_LIMITATIONS). It also states that a historical gate PASS at a scoped SHA does not imply current-HEAD PASS (ECAP-P2).
- Six of 91 checks (AUD, CTL, DEBT, FRZ, HRN, TRC) only attribute rows to a family; they do not test the families' criteria (proved by other stages). LOW.
- The three checks of each of DUP, OWN, PLG, EXE, SEC give identical output, so the number of independent tests is below 91; no count changes. LOW. ENT-A-DOC-02 exits 0 with no output (only the exit code is evidence). LOW.
- INFO: baseline_sha `38db0154` does not affect the verdict; no file records the run id (SHA binding is internal).

## sha256 of evidence files

All files are under `AFS_W7_03_evidence/` and are small (largest 30553 bytes), so all are copied verbatim.

| file | bytes | sha256 |
|---|---|---|
| ECAP_2C_INDEPENDENT_VERDICT.md | 2608 | f5b5d65335798a3e2b3eb1d3b46dc8cc6a5e750ad48fe755502745275b7443ae |
| ecap_2c_classification.json | 123 | 45c6aca4d84fd733a7b2146ffd9c8302b924ad2b9cb4464f5a01ebd9b542d8f2 |
| ecap_2c_gate_run.txt | 600 | 3e722312ce49ee219d15d7c7aad4bcad4a2c40425902f312979b352063f98096 |
| ecap_2c_verdict.json | 222 | 9d266179a4c7eef649466dce7e72712a997e2a7e235d0d2a08a8ddbc686d316a |
| enterprise_audit_outcomes.json | 30553 | 93ba5dbb9a026aede84d2fd552c8b79e700bde38ac403c5bd69f68ed6fdf1302 |
| enterprise_audit_report.json | 1143 | d4bb1b1cc6728481691e96f4bf66e097e1b82af7012d7fd78f776f36e90e4245 |
| enterprise_audit_report.md | 548 | ef4b6cb99259150149cb764ae76ee6f526929626a73834e723dd20b65e9f81a0 |
| frz_coverage.v1.json | 19806 | 55782cbf1a3da79bd79090d067d5d524e00a2bcb4379562946f28dba7de32be0 |
| vbn_domains.v1.json | 10969 | b26f1839bc887249e4294db9be984de37c954d2134f94dadca67980c46e29462 |

## Acceptance

**MET.** ECAP executable in FREEZE mode exit 0; BLOCKER 0, unclassified 0, expired debt 0.

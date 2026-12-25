# AFS-W7-03 ECAP section 2.C independent verdict record at the M3 candidate 9d91c8120c

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-03, lines 1159-1167; N6, line 1372).
Item: AFS-W7-03-P01. Audit date: 2026-12-24.

## Subject

Audited SHA: `9d91c8120c83b6de36e1d7f164f78e351ee97002`. It is the **M3 candidate**; M3 is **not pinned** when this record is written.
The verdict below is the AFS-W7-03 verdict only if M3 is pinned to exactly this SHA. AFS-W7-02 is not recorded yet (spec line 1163 lists it as a dependency).

Tools were run at `a804d6593af265adb1da876f7bfa9343d6b3f91d` (`development`). `git diff --stat 9d91c8120c83b6de36e1d7f164f78e351ee97002 HEAD -- scripts intergrax agents applications tests pyproject.toml uv.lock` printed nothing (exit 0).

## Run

| run id | workflow | event | ref | headSha | conclusion | created | url |
|---|---|---|---|---|---|---|---|
| 51549507150 (certifying, FREEZE) | Enterprise audit nightly (ENT-AUDIT-X) | workflow_dispatch | development | `9d91c8120c83b6de36e1d7f164f78e351ee97002` | success | 2026-12-24T08:51:40Z | https://github.com/jakbuczarnecki/intergrax/actions/runs/51549507150 |
| 51549501975 (companion FULL) | Enterprise audit nightly (ENT-AUDIT-X) | workflow_dispatch | development | `9d91c8120c83b6de36e1d7f164f78e351ee97002` | success | 2026-12-24T08:51:38Z | https://github.com/jakbuczarnecki/intergrax/actions/runs/51549501975 |

Read with `gh run view <id> --json headSha,conclusion,event,workflowName,displayTitle,createdAt,url` and `--json headBranch,...` (exit 0).
In run 51549507150 the steps "Qualification suite" and "Enterprise audit run (FREEZE real)" both concluded `success` (attempt 1).
Artifacts of 51549507150 were downloaded by the auditor with `gh run download 51549507150` (exit 0). Run 51549501975 was checked for identity only; its artifacts were not downloaded or audited.

## Report

Source: `AFS_W7_03_9D91C812_evidence/enterprise_audit_report.json`.

- `audit_mode` FREEZE, `certifying_run` true, `status` PASS, `exit_code` 0.
- `current_sha`, `audit_execution_sha` and `qualification_sha` all equal the audited SHA.
- `findings` is empty (0). `run_status` completed; checks planned 91, executed 91, skipped 0; `coverage_label` FULL.
- `baseline_sha` `38db01540ecb797108ae6d9a054f23205f96f675`.
- `check_manifest_digest` `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`; the auditor recomputed the same value from `intergrax/platform/enterprise_audit/data/enterprise_audit_check_manifest.v1.json` by the method of `intergrax/platform/enterprise_audit/digests.py:15-23`.
- Report limitations, verbatim: "Path B: FRZ-PRD live qualification dimension remains OPEN — see QUALIFICATION_LIMITATIONS." and "Historical gate PASS at scoped SHA does not imply current-HEAD PASS (ECAP-P2)."

Outcomes (`enterprise_audit_outcomes.json`): 91 entries, 91 unique ids, the same id set as the manifest. Not executed: 0. Skipped: 0. Non-zero exit: 0. Entries with findings: 0. No pytest summary reports `failed`, `skipped`, `xfailed` or `deselected`.

| family (id prefix) | checks |
|---|---|
| ENT-A-BND, CMP, CTR, DOC, DUP, EVOL, EXE, GOV, INV, OBS, OWN, PLG, PRD, REC, REG, REL, SEC, STA, TEN, TYP, VBN (21 families) | 3 each (63) |
| ENT-A-AUD, CTL, DEBT, FRZ, HRN, TRC (6 families) | 1 each (6) |
| TEN-* | 13 |
| VBN-* | 9 |
| total | 91 |

- Errored checks: none.
- Empty output (stdout and stderr): `ENT-A-DOC-02` only. Its script (`scripts/enterprise_audit/check_manifest_annex_c_alignment.py:34-48`) is silent on success, so exit 0 is the whole evidence.
- Outputs identical to a sibling's in the same family (timings ignored): `BND-01/02`; `CMP-01..03`; `CTR-01..03`; `DOC-01/03`; `DUP-01..03` (12 passed); `EXE-01..03` (3 passed); `GOV-01..03`; `INV-02/03`; `OBS-01..03`; `OWN-01..03` (20 passed); `PLG-01..03` (35 passed); `PRD-01/02`; `REC-01..03`; `REL-01..03`; `SEC-01/02`; `STA-01/02`; `ENT-A-TEN-01..03`; `TYP-02/03`; `VBN-01/02` (all with the `ENT-A-` prefix); and ten `TEN-*` ids (`TEN-ASYNC`, `AUTHORITY`, `CREDENTIALS`, `EVIDENCE`, `IDENTITY`, `PROPAGATION`, `PROVIDER`, `RECOVERY`, `STATE`, `TRACE`). Where the text is only "1 passed", equal output does not show that the same test ran (see L4, L5).
- `frz_coverage.v1.json`: 91 rows, all `executable` true. `vbn_domains.v1.json`: 31 domains, 25 QUALIFIED, 6 NA_WITH_EVIDENCE (D04, D10, D19, D20, D28, D30), inventory errors 0, `qualification_sha` equal to the audited SHA.

## Classification register

Empty (`AFS_W7_03_9D91C812_evidence/ecap_2c_classification.json`: `"findings": []`), because the report has 0 findings. Shape per `scripts/qualification/ecap_section_2c_gate.py:42` (schema id), `:147-149` (`schema`, `audit_sha`) and `:165-167` (`findings` list). The auditor wrote this empty file; it classifies nothing.

## Executable

```
uv run python scripts/qualification/ecap_section_2c_gate.py --report .tmp/proof/w7-03-p01/run-51549507150/ent-audit-nightly-FREEZE/nightly-FREEZE/enterprise_audit_report.json --classification .tmp/proof/w7-03-p01/ecap_2c_classification.json --mode FREEZE --expected-sha 9d91c8120c83b6de36e1d7f164f78e351ee97002 --as-of 2026-12-24 --output .tmp/proof/w7-03-p01/ecap_2c_verdict.json
```

Run once. Exit 0 (`AFS_W7_03_9D91C812_evidence/ecap_2c_gate_run.txt`, last line `exit=0`; the file also holds the `uv` environment setup output).

What exit 0 proves: the given report is a FREEZE, certifying, completed run with zero skipped checks at the expected SHA (`ecap_section_2c_gate.py:103-120`), and no report finding is a BLOCKER, unclassified, or expired debt under the given register (`:182-192`).
What it does not prove: the gate reads only those two files. It does not read the outcomes file, verify the GitHub run, count executed checks, judge what the checks test, read the enterprise debt register, or look for an ECAP section 14 report. With zero findings, the three zero counts follow from the empty finding list.

## Verdict JSON

```json
{
  "as_of": "2026-12-24",
  "audit_sha": "9d91c8120c83b6de36e1d7f164f78e351ee97002",
  "blocker": [],
  "expired_debt": [],
  "findings_total": 0,
  "mode": "FREEZE",
  "unclassified": [],
  "verdict": "PASS"
}
```

## Independent verdict

The certifying run is bound to the audited SHA and succeeded; the report and the outcomes agree (91 executed, 0 skipped, 0 non-zero, 0 findings); the ECAP executable in FREEZE mode exits 0 with BLOCKER = 0, unclassified = 0 and expired debt = 0. The acceptance text of spec line 1165 is satisfied for this SHA. The limitations below bound what the PASS means.

ECAP 2.C VERDICT: PASS 9d91c8120c83b6de36e1d7f164f78e351ee97002 FREEZE run 51549507150, 91/91 executed, 0 skipped, 0 findings; gate exit 0 with BLOCKER=0, unclassified=0, expired debt=0

## Recorded limitations

| # | limitation | severity | blocks the acceptance text |
|---|---|---|---|
| L1 | Six checks (`ENT-A-AUD-01`, `CTL-01`, `DEBT-01`, `FRZ-01`, `HRN-01`, `TRC-01`) assert family attribution only. `frz_coverage.v1.json` `stage_gate_only` lists the criteria they do not exercise: FRZ-AUD-01, 02, 04-10; FRZ-CTL-01..12; FRZ-DEBT-01..06; FRZ-FRZ-01..13; FRZ-HRN-01..08; FRZ-TRC-01..12 (60 ids). Their evidence is assigned to other stages, which this audit did not check. | MEDIUM | no |
| L2 | ECAP section 2.C step C5 requires a section 14 report with a platform scope banner (`ENTERPRISE_CONTINUOUS_ARCHITECTURE_ASSURANCE_PROTOCOL.md:170`, template at `:1037`). The run artifacts hold no such report (`enterprise_audit_report.md` is a short summary). Steps C1-C4 are evidenced only as far as the manifest checks go; no artifact shows a drift comparison against the baseline SHA. | MEDIUM | no (spec line 1165 names the executable); not to be cited as a section 14 report |
| L3 | The gate does not read the enterprise debt register; "expired debt = 0" covers only `TRACKED_FREEZE_DEBT` entries tied to findings of this run, of which there are none. The auditor did not audit the debt register. | MEDIUM | no |
| L4 | 91 check ids map to 66 distinct manifest entrypoints (48 pytest node ids, 14 pytest files, 4 scripts). For example, `ENT-A-CTR-01..03`, `ENT-A-TYP-02`, `ENT-A-TYP-03` and `VBN-CONTRACT-LEAKAGE` run one test node; `ENT-A-PRD-01`, `PRD-02` and `REG-03` run one script; `ENT-A-DUP`, `OWN`, `PLG` and `EXE` run one file each per family. The number of independent tests is below 91. | LOW | no |
| L5 | The outcomes file records no command per check; the binding of id to test rests on the manifest digest. Many outputs are only "1 passed". | LOW | no |
| L6 | The report states that the FRZ-PRD live qualification dimension (Path B) remains OPEN. `ENT-A-PRD-01`, `PRD-02` and `REG-03` print "laboratory posture: no sandbox manager supplied" on stderr. The PASS is no production-live claim. | MEDIUM | no |
| L7 | The six NA_WITH_EVIDENCE VBN domains rest on their coverage notes; D30 is a bounded scan that does not assert absence beyond the scanned paths. All 31 domain rows cite one test file. | LOW | no |
| L8 | The report's `baseline_sha` `38db0154` differs from the audited SHA; it does not affect the gate result. | LOW | no |
| L9 | `enterprise_audit_report.json` does not carry the GitHub run id; the link between file and run rests on the download by run id. | LOW | no |

## What this record does not claim

- No M3 pin. No acceptance of AFS-W7-03. No row status, FRZ promotion or N6.
- No statement that AFS-W7-02 is recorded.
- No verdict for any SHA other than the audited one, including `development` HEAD.
- No audit of run 51549501975, of the other stages named in L1, or of the debt register.

## Auditor statement

I am an independent auditor session commissioned by the campaign orchestrator for this verdict. I authored none of the audited code, runs or records. The agent identifier is added by the recorder, who also confirms the Q2 distinctness from the AFS-W4-01 auditor; this record does not verify it.

## sha256 of evidence files

All files are under `AFS_W7_03_9D91C812_evidence/`, all below 200 KB, copied verbatim. The list is also in `SHA256SUMS.txt`.

| file | bytes | sha256 |
|---|---|---|
| ecap_2c_classification.json | 131 | 4bf4b7e6f3f29f275305756a9a293da057f02a351203e9fd415c82b8b40ad17b |
| ecap_2c_gate_run.txt | 845 | ccee56893528bf8bb33554dacd56278cef55c1efa7876b76f8479268e311215d |
| ecap_2c_verdict.json | 222 | 9123fac2c2390ab8b11542c67479941f4f5b10466defa341e0cfb1ba4c9e33b9 |
| enterprise_audit_outcomes.json | 30588 | aae0ea631d2769f891aae69913f6ec3d8129249ddfe55920d95e47feef79bf84 |
| enterprise_audit_report.json | 1143 | 87a9fb474e94be090925ff1550c8be1ed4b0a92477a1f452362966ebe67f2939 |
| enterprise_audit_report.md | 548 | aab5330a8c5364ace4e516273c8ed9c46e464cf114c866a4a5ad9d9dcdf27c49 |
| frz_coverage.v1.json | 19806 | 55782cbf1a3da79bd79090d067d5d524e00a2bcb4379562946f28dba7de32be0 |
| vbn_domains.v1.json | 10969 | dad4d9adcb17469444c371f30bbd74371860d6b866dbdd178e4446cbd68ffb23 |

# AFS-W7-03 ECAP section 2.C at M3 af686cd4: NOT ESTABLISHED

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W7-03; N6; section 1.8a).
Item: AFS-W7-03-P413. Date: 2026-12-29.

## Subject

M3 = `af686cd497310f2133eae49caac86428a2a77546` (delegate-pinned). G2 = `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`.

## Verdict

**NOT ESTABLISHED.** This is neither a PASS nor a FAIL. The acceptance requires the ECAP executable in FREEZE mode to exit 0 on M3, and no FREEZE-mode audit report for M3 exists.

## The earlier result does not carry

The certifying run on record ([9d91c812 record](AFS_W7_03_ECAP_2C_VERDICT_RECORD_9D91C812.md)) is at `9d91c8120c83b6de36e1d7f164f78e351ee97002`. `git diff --name-only 9d91c8120c af686cd497 -- . ':!docs'` lists 884 files, including `intergrax/runtime`, `intergrax/tools`, `intergrax/integrations` and `tests`. The inputs are not identical, so section 1.8a rule 2 does not support carrying it.

## The FREEZE run at M3 did not complete

- Command, in the auditor's own worktree detached at M3, after `uv sync --frozen --extra dev-ci --extra dev-ci-rag` (exit 0), Windows 11:
  `python scripts/hooks/igx_bounded.py run --name ecap-m3 --limit 3600 --drop-session-env -- uv run python scripts/enterprise_audit/run_enterprise_audit.py --mode FREEZE --output-dir .tmp/proof/w7-03-04-g9/freeze-local`
- Result: state `timeout`, exit 124 after 3600.8 s (`AFS_W7_03_AF686CD4_evidence/freeze_local_task.json`). The log is empty and no `enterprise_audit_report.json` was written; only `vbn_domains.v1.json` existed in the output directory. How many checks had run, and why the run is so much slower than the hosted FULL run, are not established (DF-275).
- The run was not repeated (section 1.8a rule 6: no rerun of an unchanged failure).

## Supporting evidence, not the acceptance

The scheduled ENT-AUDIT-X run `52499075405` (2026-12-29, `development`, head SHA = M3, conclusion success, attempt 1) is a **FULL** run, not FREEZE. Its report: `certifying_run` true, `status` PASS, `exit_code` 0, 91 planned and 91 executed, 0 skipped, 0 findings, manifest digest `81c2635edb720399cb3607ad3a50ebb30c0f5ddece276236cb60587681f1d7ab`. Its limitations, verbatim: "Path B: FRZ-PRD live qualification dimension remains OPEN — see QUALIFICATION_LIMITATIONS." and "Historical gate PASS at scoped SHA does not imply current-HEAD PASS (ECAP-P2)."

Gate on that report with an empty classification register written by the auditor (`AFS_W7_03_AF686CD4_evidence/ecap_2c_gate_runs.txt`):

| mode | exit | result |
| --- | --- | --- |
| FREEZE | 2 | `ECAP 2.C CONTRACT ERROR: FREEZE mode needs audit_mode FREEZE, got 'FULL'` |
| FULL | 0 | PASS; blocker 0, unclassified 0, expired debt 0 |

The FULL-mode exit 0 does not satisfy the acceptance text.

## What closes the item

One certifying FREEZE audit report with `current_sha` = M3, then:

```
uv run python scripts/qualification/ecap_section_2c_gate.py --report <FREEZE report> --classification <register for that report> --mode FREEZE --expected-sha af686cd497310f2133eae49caac86428a2a77546
```

Two ways to obtain the report:

1. A hosted dispatch of `enterprise-audit-nightly.yml` with `mode=FREEZE` on a ref whose head is M3 (the earlier FREEZE run `51549507150` took about 14 minutes). This item's order forbids a workflow dispatch, so it was not done.
2. The local command above with a limit well above 3600 s. Its duration is unknown.

## Auditor statement and limits

- Auditor: independent AI sub-agent. It produced none of the audited code, runs, pins or records. Q2: it is not the auditor of the PT-VBN verdicts, which it only confirms for equivalence in [the VBN record](AFS_W7_04_PT_VBN_M3_AF686CD4_EQUIVALENCE_RECORD.md). The specification names no Operator recognition of auditor independence for this item; OD-AF-106 covers B6 only.
- The debt register was not audited. No section 14 report was produced or checked.
- No row status, FRZ promotion, N6, ENTRY or CLOSED is claimed.

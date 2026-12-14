# ECS-S3-09 audits 2026-12-14 - commands and real exit codes

Pinned SHA `2765679a5e4e388e7de27a083a99325bbfc08d89`. Run from a worktree at that SHA plus the criteria commit (docs only). Exit code is that of the command shown.

## F1-ancestor

```
$ git merge-base --is-ancestor 324ad07d60211cb9c72bcff668e988f180e6ff5b 2765679a5e4e388e7de27a083a99325bbfc08d89

exit=0
```

## F1-files

```
$ git diff-tree --no-commit-id --name-only -r 324ad07d60211cb9c72bcff668e988f180e6ff5b
docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md
exit=0
```

## F3-rows-at-S

```
$ bash -c git show 324ad07d60211cb9c72bcff668e988f180e6ff5b:docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md | grep -c '^| FRZ-'
168
exit=0
```

## F3-families-at-S

```
$ bash -c git show 324ad07d60211cb9c72bcff668e988f180e6ff5b:docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md | grep -o '^| FRZ-[A-Z]*' | sort -u | wc -l
22
exit=0
```

## F3-non-open-at-S

```
$ bash -c git show 324ad07d60211cb9c72bcff668e988f180e6ff5b:docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md | grep '^| FRZ-' | grep -vc ' OPEN '
0
exit=1
```

## F7-audit-record-search

```
$ bash -c git grep -l -I '324ad07d60211cb9c72bcff668e988f180e6ff5b' 2765679a5e4e388e7de27a083a99325bbfc08d89 -- docs/audit_results docs/project/technical coordination | wc -l
0
exit=0
```

## F7-name-search

```
$ bash -c git grep -l -I 'ENTERPRISE-FREEZE-CONTROL-01' 2765679a5e4e388e7de27a083a99325bbfc08d89 -- . | sed 's/^[0-9a-f]*://' | head -30
docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md
docs/project/maintainers/qualification/ROADMAP_REPLAY_X_HISTORICAL_STAGE_MATRIX.md
docs/project/maintainers/qualification/arch_freeze_program/continuation/W5_STATEMENT_HUNK_MAP.md
docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_INDEPENDENT_VERIFICATION_RECORD_AFS_W2_03_B.md
docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_SECOND_OPERATOR_PACKAGE_AFS_W2_03_P28.jsonl
docs/project/maintainers/qualification/arch_freeze_program/eder_triage/EDER_SETTLEMENT_TABLE_AFS_W2_03_P23.jsonl
docs/project/maintainers/qualification/ec14_severity_rating/shard_5.jsonl
docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-05/ECS_S3_05_DISPOSITIONS.jsonl
docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-05/build_dispositions.py
docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/W4_ACCOUNTING.jsonl
docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/W4_ACCOUNTING_RECORD.md
docs/project/maintainers/qualification/enterprise_campaign/ECS-S3-09/W4_BLOCKER_CHECK.jsonl
docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-15/V_AUD_INDEPENDENT_VERIFICATION.md
docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-15/evidence/P01.out
docs/project/maintainers/qualification/enterprise_campaign/ECS-S5-27/CAMPAIGN_B_CLOSURE.jsonl
exit=0
```

## F8-families-now

```
$ bash -c git show 2765679a5e4e388e7de27a083a99325bbfc08d89:docs/project/maintainers/qualification/PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md | grep -o '^| FRZ-[A-Z]*' | sort -u | wc -l
26
exit=0
```

## E2-ancestor-test

```
$ git merge-base --is-ancestor f27bfaf2fa42eba1e114b30982d4682cf1578df7 2765679a5e4e388e7de27a083a99325bbfc08d89

exit=0
```

## E2-ancestor-publication

```
$ git merge-base --is-ancestor 3c8e6122d48f61651494d17e3163cb036d757b4e 2765679a5e4e388e7de27a083a99325bbfc08d89

exit=0
```

## E6-acceptance-commit

```
$ bash -c git show --stat --format='%h %ad %s' --date=format:'%F %H:%M' 8245b7471 | head -22
8245b7471 2026-10-29 11:33 Record OD-EBH6-08 closure and scoped Protocol 03 B6 acceptance @ f27bfaf2f.

 .../PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md      |  4 +--
 .../EBH_6_APP_TYP_DEBT_DISPOSITION_REGISTER.md     |  4 +--
 ...H_6_E01_PRE_01_INDEPENDENT_ACCEPTANCE_RECORD.md | 13 ++++++++
 ...H_6_E02_AUD_01_INDEPENDENT_ACCEPTANCE_RECORD.md | 13 ++++++++
 .../EBH_6_EVIDENCE_FRESHNESS_LEDGER.md             |  6 ++--
 .../EBH_6_OD_EBH6_08_CLOSURE_SIGNATURE_RECORD.md   | 27 ++++++++++------
 .../EBH_6_OPERATOR_DECISION_REGISTER.md            |  2 +-
 .../EBH_6_PRE_CERT_INDEPENDENT_AUDIT_WORKSHEET.md  |  2 +-
 ..._6_PROTOCOL_03_EXACT_FINDINGS_RECONCILIATION.md | 14 ++++-----
 .../EBH_6_PROTOCOL_03_EXECUTION_PACKAGE.md         |  4 +--
 ..._6_PROTOCOL_03_INDEPENDENT_AUDIT_PASS_RECORD.md | 34 +++++++++++---------
 .../ebh_6_p03_independent_replay/MANIFEST.json     | 12 ++++++--
 .../ebh_6_p03_independent_replay/README.md         |  2 +-
exit=0
```

## E6-timeline

```
$ bash -c for s in f27bfaf2f 3c8e6122d 8245b7471; do git log -1 --format='%h %ad' --date=format:'%F %H:%M' $s; done
f27bfaf2f 2026-10-29 11:14
3c8e6122d 2026-10-29 11:27
8245b7471 2026-10-29 11:33
exit=0
```

## E5-frozen-exception-added-after-acceptance

```
$ bash -c git cat-file -e f27bfaf2f:intergrax/contracts/frozen_exception.py
fatal: path 'intergrax/contracts/frozen_exception.py' exists on disk, but not in 'f27bfaf2f'
exit=128
```

## E5-pytest

```
$ uv run pytest tests/qualification/ebh_6/test_ebh_6_contracts_typing_qualification.py -q   (output to a file, exit code taken directly)
6:        passed, detail = evaluate_ebh6_contracts_layer_surface_purity(_REPO_ROOT)
7:>       assert passed, detail
9:E           - intergrax/contracts/frozen_exception.py:36: intergrax.contracts.frozen_exception [architecture_masking_type_ignore] type ignore suppresses contract typing on public contract surface
10:E           - intergrax/contracts/frozen_exception.py:37: intergrax.contracts.frozen_exception [architecture_masking_type_ignore] type ignore suppresses contract typing on public contract surface
18:>       assert result.passed, format_application_services_typing_failure(result)
19:E       AssertionError: stale debt entries (no matching violation @ HEAD):
20:E           - EBH6-DEBT-APP-TYP-01 @ intergrax/applications/_shared/guardrail_runtime_bridge.py:76
21:E           - EBH6-DEBT-APP-TYP-02 @ intergrax/applications/_shared/harness_host_composition.py:91
22:E           - EBH6-DEBT-APP-TYP-03 @ intergrax/applications/_shared/scenario_runtime_profiles.py:68
23:E           - EBH6-DEBT-APP-TYP-04 @ intergrax/applications/_shared/scenario_runtime_profiles.py:114
24:E           - EBH6-DEBT-APP-TYP-08 @ intergrax/http_auth/harness_auth.py:137
25:E           - EBH6-DEBT-APP-TYP-09 @ intergrax/applications/_shared/migration_wiring.py:123
35:E        +  where False = ApplicationServicesTypingGateResult(unregistered_violations=(ApplicationServicesTypingViolation(source_path='intergrax...'Profile migration entry accepts dynamic profile until migration contract narrow
49:FAILED tests/qualification/ebh_6/test_ebh_6_contracts_typing_qualification.py::test_ebh6_contracts_layer_frz_typ_surface_purity_passes
50:FAILED tests/qualification/ebh_6/test_ebh_6_contracts_typing_qualification.py::test_ebh6_application_services_production_seam_typing_passes
51:FAILED tests/qualification/ebh_6/test_ebh_6_contracts_typing_qualification.py::test_ebh6_application_services_typing_debt_registry_covers_head
52:3 failed, 8 passed in 4.46s
exit=1
```

Note: in this file a command with a pipe inside `bash -c` reports the exit of the whole pipeline (the last stage); the exit values that decide a criterion are: F1 ancestor 0, E2 ancestors 0 and 0, E5 pytest 1, E5 frozen_exception existence at f27bfaf2f 128 (path absent there).

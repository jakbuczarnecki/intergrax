# ARCH-FREEZE closure campaign (target: ARCH-FREEZE CLOSED, N1-N13)

Read pin: origin/development @ 75128ba94 (#1361). Specs: `docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md`, `ARCH_FREEZE_QUALIFICATION_SPEC.md` (N1-N13 in §10; waves §5.4-5.9), `ARCH_FREEZE_DELIVERY_SPEC.md` §5.1-5.3, `ARCH_FREEZE_SHA_LADDER.md`, known-red register `known_red_register.v1.json`, checklist `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`.

State (2026-12-09): only AB2 rung pinned; G2/R/FCS/M3 unset; checklist 109 OPEN; KR FIX open: 03,04,07,08,09,10,13,14,15,20,23,26,27,28; ENV rows unproven: 01,02,05,06,12,21,22,25. W0-W2 done (residuals), W3 nearly done, W4-W8 not started (gated on Operator rungs).

Reserved (Operator): ladder rungs (G2,R,FCS,M3,closure), FRZ status/promotion, KR class changes, W-16 baseline, W-10 scope, rulesets, RB-2/OD-AF-12, decision register entries, merges of never_agent_mergeable paths (ladder, FRZ matrix, KR register, manifests/, iiac_*, enterprise_debt_register/, testing_support/, governance/).

## Steps

- [!] C1 AF-P4 (#1354): fixes B1-B3 + N4-N9 done @ 434fe63b0; independent review PASS recorded in PR body; CI 8 success / 15 skipped; igx_gov merge run denied by the auto-mode classifier - waiting: Operator (run igx_gov merge or allow it)
- [x] C2 KR FIX sweep A (runtime/product): KR-03, 04, 07, 09, 10 - red-first then green; register update prepared for Operator merge - done @ 75128ba94, no code change: KR-03, KR-04 already green (register file_scope wrong -> tests/unit/agents/); KR-07 needs live Mongo: full-profile CI run 48367996312 dispatched @ 75128ba94 (check job durable-diagnostics-external-proof); KR-09 needs EBH7 SHA re-pin (Operator); KR-10 now 3 failing nodes, needs RR-X re-anchor (Operator O5)
- [!] C3 KR FIX sweep B: PR #1365 @ 60e7ea740 (KR-20 fixed; KR-14,26,27,28 already green; KR-23 ENV proposal; KR-15 re-pin after G2) - review PASS recorded, CI green; waiting: merge gate (igx_gov merge denied by classifier)
- [x] C4 W3 gate re-measure at HEAD: PRD-08, OWN-02, OWN-05, PLG-01/02/06/07, DEBT-02/03/04, KR-07 Mongo CAS; implement missing gate tests - done @ 75128ba94: 89 pass/4 skip, all gates LANDED; residual: DEBT-02 (OD-AF-23), DEBT-03 (051-H audit), PLG-07 gateway bypass -> C5-fix; KR-07 Mongo CAS red (C2); evidence .tmp/proof/af-c4/result.md
- [!] C5 Independent review batch: W-02..W-08, W-14, W-18, W-20, W-21, VALIDATOR-HARDEN, PT-G01, merged PRs #1342/#1343/#1351-#1353/#1355-#1361 - batch A: #1343,#1355,#1356,#1358,#1361 PASS; #1342 FAIL (hosts cannot activate), #1353 FAIL (decorator moved, PLG-07 gateway bypass) - fix PR #1366 @ 5a41d147d: re-review PASS recorded, CI green, F3 residual -> Operator O13; igx_gov merge blocked (same classifier denial as #1354); batch B: #1357,#1359,#1360 PASS; #1351 FAIL (exit code discarded, no behavioural tests), #1352 FAIL (egress guard bypass, worker pin store unused/wrong backend) - waiting: executor C5-fix-B (#1352), then re-review; Operator for igx_gov merge of #1354/#1366
- [x] C6 ENV proofs: PROVEN-ENV KR-01, 02, 21 (2 residual FIX), 25; UNPROVABLE-HERE KR-05, 06, 12, 22 (docker/freeze or not reproduced); evidence .tmp/proof/af-c6/result.md
- [x] C7 Residual §5.2 nodes: PT-V02..V05 runs, PT-E03 coverage, EDER triage drafts (PT-R03) - done @ 75128ba94 (.tmp/proof/af-c7/): V02 38 pass; V03 harness_01 127 + ebh_5 243 pass (needs extra integrations-duckdb); V04 3 red (RR-X re-anchor, Operator O5); V05 416 pass/188 skip L3; E03 79% cov; EDER triage draft 496 items (23 for Operator). Independent verifier for V02/V03/V05 -> C5 follow-up
- [!] C8 G2 readiness run at one candidate SHA (after C1-C4): CI dispatch, `--pre-g2` 12/12, closed-world --strict-certify, PT-G01, CI-HEAD + expected-red probe; G2 candidate record - waiting: executors C1-C4
- [!] C9 Spec hygiene drafts after O2: re-anchor M-002 refs, PT-S05/053-H/PT-E02/PT-V06 to post-#1345 policy - waiting: Operator (O2)
- [!] C10 Operator decision packet O2-O7, O11, O13 (signed reference-package release manifest + trust policy so LKW/Legal/Research reference hosts pass W-09 trust admission without stub) (recommendations) - escalated - waiting: Operator (decision packet)
- [!] C11 W4: PT-Q02 independent audit after Operator records G2; RB-2, R, FCS evidence - waiting: Operator (G2 rung)
- [!] C12 W5 pre-pin packages (PT-Q04, MANIFESTS final, ECAP-REV, VBN dossier, PFP-ACTIVATE, ENT pre-freeze baseline) after FCS - waiting: Operator (FCS rung)
- [!] C13 W6 requalification runs PT-Q05..Q12, Campaign B, identity probe, M3 candidate - waiting: Operator (FCS) + C12
- [!] C14 W7 certification evidence (PT-Q13, ECAP-2C, PT-VBN, REQUAL-HIST-PASS, PROMOTE-* dossiers) - waiting: Operator (M3 rung)
- [!] C15 W8 admission evidence (PFP-VERIFY, POST-BASELINE, W8-INDEP-CONFIRM, FRZ-FRZ dossier, N13 consistency run) - waiting: Operator (W7 certification)
- [!] C16 KR-21 residual FIX (2 tests: startup admission thread ownership, MCP subprocess timeout) - waiting: executor
- [!] C17 KR register evidence delta PR (Operator merge; class changes proposed only) - waiting: executor

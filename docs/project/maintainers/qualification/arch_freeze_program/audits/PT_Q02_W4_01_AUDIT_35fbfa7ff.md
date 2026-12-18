# AFS-W4-01 - independent pre-freeze audit (PT-Q02) - FINAL REPORT

Specification: docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md
Date: 2026-12-16. Audited SHA (G2): 35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3 (verdict binds to this SHA only).
Auditor: igx-reviewer sub-agent ab6965cbd4c4153ae (read-only: Read, Grep, Glob). Saved verbatim by the orchestrator (the auditor has no Write tool).

## Scope and method

Scope: wave and IIAC delta `a73d15ab3..35fbfa7ff`; G2 determinism (E-14); wave acceptance W0-W3/W3G/G2; gates at S; resolution of the prior PT-Q02 FAIL reasons (7b31cddc0); deferred findings DF-001..DF-017; AUD-ENF-2 (PT-E04/PT-E05).

Method: read-only (Read, Grep, Glob); no execution. Every claim of `.tmp/session/w4-01/EVIDENCE_ADDENDUM.md` traced to its primary file (CI run JSONs and job logs under `.tmp/session/w4-01/ci/`, `AFS_G2_01_CANDIDATE_GATES_RECORD.md`, `guard_allow_origin_dev.txt`, `post_g2_commits.txt`, `post_g2_files.txt`, `commit_9313f510e.txt`, re-exported `wave_items.tsv`, `.tmp/proof/w4-01/aud-enf-2b/SUMMARY.md`) and to source code at the cited lines. IIAC delta: 12 of 146 paths sampled and traced to authority.

Not verified: nothing executed (pass counts, guard output and mutation results are producer outputs, checked for consistency and against source); local gate logs `.tmp/proof/afs-g2-01c/` not read; "last product commit 6bee06ced" rests on PACK.md; CI logs read for summaries and `gate-closeout` only (R1-R4 nodes not confirmed by name); 134/146 IIAC paths not sampled.

## Section verdicts

| # | Section | Verdict | Basis | Limit |
|---|---|---|---|---|
| 1 | G2 determinism (E-14) | PASS | Guard on ff53bf927: "0 held path(s) changed since 35fbfa7ff, 0 without a valid exception", exit 0; post-G2 commits #2114-#2117 touch 16 files, all `docs/` or `tests/`, none held (`held_paths.py:7-28`). | Guard output producer-captured; last product commit from PACK.md. |
| 2 | Wave acceptance W0-W3/W3G/G2 | PASS | Every W2/W3/W3G criterion met at a G2 ancestor (e.g. W2-08 45e2b73cb, W3-22 312d85d75, W3-23 0b80b7744); G2-01 done 8279ae715, G2-02 done 8896b0f20; W3G-03 WITHDRAWN (spec:181); AFS-W2-03 waiting with acceptance "ready before AFS-W6-11" (spec:223), not a dependency of G2-01/W4-01 (spec:737, 761-771); AFS-G2-01-P1 blocked = superseded attempt. | Met SHAs producer-exported; ancestry checked against the TSV. |
| 3 | Gates at S | PASS | Candidate gates record rows 1-9 at S: phase check 39/39, strict_pass=true, PT-G01 154 passed, expected-red probe 49642670369 with empty red set (KR-08, KR-09 FIXED), head run 49639899002. Run JSONs 49639879341 (push), 49639899002 (PR), 49640289102 (ci full): headSha = G2, success. Shards 0 failed (applications 2798, integrations 3363, governance-quality 1938, rest 186). EBH-7 re-pinned to S, PASS. | Local logs not read; see N2. |
| 4 | IIAC delta | FAIL | 12/12 sampled paths have authority (activation record IN_FORCE at d0147aa6d; T-IGX-100-A; RB-2 DEV-MAIN delegated; OD-DEVOS-AUTONOMY-01; ACT-N11 scope correction; PCD-04 handoff; RB-2 manifest DRAFT; `iiac_activation_gate.py`; known-draft allowlist; `verify_iiac_delegation_refs.py`; `iiac_common.py`). F1 remains in material file `iiac_common.py` at G2 without an owner. | 12/146 sampled. |
| 5 | Prior PT-Q02 FAIL reasons | PASS | `W4_W4E_READINESS.md:11-26` names a fixing change for R1-R6; R7/R8 (fresh clone, KR-08) FIXED (register 206-244, run 49611142758); ci full and governance-fast at G2 green. | T-IGX-043-B/D/E/G, 044-F, 046-D never individually re-audited (F8); R1-R4 nodes not confirmed by name. |
| 6 | Deferred findings | PASS | DF-001..DF-017 (no DF-012): each has owner and disposition, none states a failed criterion; DF-016 and DF-017 "No criterion fails" (`ARCH_FREEZE_DEFERRED_FINDINGS.md:31-32`). | Severity is producer's. |
| 7 | AUD-ENF-2 (PT-E04/PT-E05) | FAIL | `aud-enf-2b/SUMMARY.md`: baseline 175 passed, 1 skipped; 16/17 KILLED, mutation 06 SURVIVED. `PLAN_T-IGX-044-E.md:89` requires a named test to fail when "the approval-commit ancestry" check is mutated (N1). | Mutation results producer-run; mutated line and absence of a test for its finding code confirmed independently. |

## Findings

**F1 - BLOCKING - CONFIRMED (interim F1). IIAC diff helpers fail open.**
Evidence: `scripts/governance/iiac_common.py:118-133` (`product_paths_changed_between`) and `:166-183` (`paths_changed_between`) run plain `git diff --name-only` (no `--no-renames`, no `-z`, no `core.quotePath=false`); strict variant exists at `:136` (`changed_paths_strict`). Callers: `verify_iiac_role_separation.py:162,166` (N-03 auditor write-surface check). Flagged in `AFS_W2_06_INDEPENDENT_VALIDATOR_AUDIT_REPORT.md` Finding 1 (line 51: "should get an owner before AFS-W4-01"); unchanged at G2 and ff53bf927 (`F1_fix_analysis.md`).
Failure scenario: a rename product -> `docs/` is reported only under its new name; a non-ASCII product path comes back quoted and misses the prefix match; a product write escapes the role-separation check, which passes when it should fail (C-GATE fail-closed breached).
Blocks W4-01: yes. Fix touches a held path: yes (`iiac_common.py` in HELD_FILES, `held_paths.py:21`).

**N1 - BLOCKING - NEW. AUD-ENF-2 mutation 06 survived: approval-commit ancestry check has no test.**
Evidence: `scripts/governance/verify_iiac_delegation_refs.py:288-295`: `elif not is_ancestor_or_equal(repo, sha, commit):` -> `elif False:` left all tests green (`aud-enf-2b/SUMMARY.md`); no reference to `DELEGATION_OUTSIDE_APPROVAL_HISTORY` under `tests/`. Requirement: `PLAN_T-IGX-044-E.md:89`, `AFS_W2_06_IIAC_VALIDATOR_HARDENING_RECORD.md:80-82` (exactly PASS, named test fails per mutation). Warn severity by design (`verify_iiac_delegation_refs.py:36`) does not waive the test.
Failure scenario: the check can be deleted or broken with no test failing.
Blocks W4-01: yes. Held: no if test-only under `tests/`; yes if the script changes.

**F5 - MAJOR - CONFIRMED (interim F5). No ARCH-FREEZE audit register (C-AUD).**
Evidence: spec:120-139 requires the verdict in an audit register; only `historical_certification_campaign/HISTORICAL_INDEPENDENT_AUDIT_REGISTER.md` exists; W2-06 audit report states its verdict was not registered (line 66).
Blocks W4-01: yes, until the W2-06 verdict and this verdict are recorded. Held: no (docs).

**N2 - INFO - NEW. Non-gating red sub-step in ci full.**
Evidence: `ci/job_gate-closeout.log:493` (`tests/unit/runtime/architecture/test_runtime_shadow_evaluation.py` not found); `:502-503` `test_reference_hosts_sqlite_memory_wiring` FAILED with ORG_STORE_NOT_DURABLE inside `phase_w_ops_evidence`, `operational_l3_ready=False`; test marked `no_ci` (`test_reference_hosts_memory_bridge.py:32`); job concluded success.
Blocks: no; does not contradict "0 unassigned failures" for gating jobs. Candidate DF row (closeout tolerating a missing test file). Held if fixed (`scripts/release/`); deferral suffices.

**F8 - INFO - CONFIRMED (interim F8). Earlier items never individually re-audited.**
Evidence: `W4_W4E_READINESS.md:11-26` (T-IGX-043-B/D/E/G, 044-F, 046-D). Blocks: no (traceability). Held: no.

Resolved interim findings: F2 (G2 records, run JSONs, guard output readable); F3 (TSV met SHAs, all G2 ancestors); F4 (G2-02 done 8896b0f20); F6 (ci full 49640289102 and governance-fast 49639879341 green at G2; R7/KR-08 fix recorded); F7 (9313f510e touched only `scripts/enterprise_audit/iiac_baseline_promotion.py` and its test). None withdrawn.

## Overall verdict

**FAIL** - 2 BLOCKING (F1, N1), 1 MAJOR (F5). Per acceptance, W4-01 returns to W3; F1 requires a new G2 (held path).

## Minimal mandatory fixes

1. F1: in `scripts/governance/iiac_common.py`, build `paths_changed_between` and `product_paths_changed_between` on `changed_paths_strict` (inherit `--no-renames`, `-z`, `core.quotePath=false`, raise on git failure); two negative tests (rename product -> `docs/`; non-ASCII product path). Held: W3 rework.
2. N1: a named test expecting `DELEGATION_OUTSIDE_APPROVAL_HISTORY` when the delegation SHA is an ancestor of head but not of the approval commit. `tests/`, not held.
3. F5: ARCH-FREEZE audit register with entries for the W2-06 independent validator audit (cc84bb637, PASS) and this report (35fbfa7ff, FAIL). Docs only.

## Requalification at the new G2 SHA (commit containing fixes 1 and 2)

1. AFS-G2-01 full set: `--pre-g2` phase check, strict-certify, PT-G01, expected-red probe, head run, checkpoint (governance-fast push run plus ci full at S).
2. EBH-7: re-pin to the new G2, identity re-check.
3. Held-path guard: allow and deny directions from the new G2.
4. IIAC activation and ACT-N11: re-verify after the material-path change; either AFS-W4-02 rebinds `effective_from_sha`, or show why the activation stays valid.
5. AUD-ENF-2: all 17 mutations at the new G2; all KILLED, including 06.
6. PT-Q02: fresh independent re-audit at the new G2 by a session that did not implement the fixes; verdict recorded in the new audit register.

## Independence statement

I did not implement, review or certify any change in `a73d15ab3..35fbfa7ff` or after it. I used only Read, Grep and Glob, edited no files and ran no commands. Evidence produced by other sessions was checked against primary files as described.

Signed: independent auditor session (igx-reviewer sub-agent ab6965cbd4c4153ae) for 35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3

DONE: FAIL, 2 blocking findings

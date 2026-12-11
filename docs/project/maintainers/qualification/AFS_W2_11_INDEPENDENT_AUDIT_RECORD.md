# AFS-W2-11 independent audit record (C-AUD)

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (item AFS-W2-11; contract C-AUD, section 1.9).

**Verdict: PASS**, with three minor findings (none blocking). Date: 2026-12-11.

**Where this verdict is recorded.** C-AUD says "the audit register". The specification does not name a file for that register (section 1.4 lists none). The audit results tree `docs/audit_results/` is a protected (elevated) path. This verdict is therefore recorded here, as a new record under `docs/project/maintainers/qualification/`.

## 1. Subject and bound SHAs

| Subject | Exact SHA |
| --- | --- |
| Audited record `AFS_W2_11_ENFORCEMENT_PROBE_RECORD.md`, pull request #1553 head | `a634ada4b839ff1ca563b468f89ae28134f87bd0` |
| ENF1 probe head (#1550, base `development` `69d1b2495b8d3d239577cd324ce1b17734a354a1`) | `e38cdecc0fe9308c742b523a845a21f2bcad7029` |
| ENF12 probe head (#1551, base `main` `a11ef73e99e4ba43c5b4fdc944fef68b4046c7b8`) | `dc6c3fa9f65a1b10522ee9aa88d55ea72e4dada7` |

**Independence (Q2).** The auditor is a separate agent that did not author, run, review or merge the probes or the audited record. It was started by the orchestrator of the same campaign and acts under the same GitHub account as every agent in this repository.

**Method.** Read-only: `gh pr view`, `gh pr list`, `gh run view --job --log`, `gh api` GET calls on rulesets and job logs, `git show`, `git diff`, SHA-256 of the producer's raw logs (read in place, not modified), and reading of `scripts/governance/agent_merge.py`. No test run, merge command, setting change, close or delete.

## 2. What was verified

**Probes.**

- Each probe head has exactly one parent, the stated base. #1550 adds two files (the `import applications` line under `intergrax/skills/` and the always-failing test). #1551 adds the test only.
- #1550 and #1551 are open and not merged at the time of audit. Neither head is an ancestor of its base branch. #1551 reports `BLOCKED`.

**ENF1 (programmatic enforcement, `development`).**

- On head `e38cdecc`: `boundary-gates` (job 149826917847) and `ci-smoke` (job 149826917911) concluded `failure`, run attempt 1. Both checked out the merge of the probe head into `69d1b2495`.
- The boundary log names `intergrax/skills/afs_w2_11_enforcement_probe.py (imports top-level 'applications')`, exit 1. The smoke log reports `1 failed, 1898 passed, 45 deselected`, the failure being the seeded test.
- The live rules of `development` hold deletion and non-fast-forward only; no required status check. GitHub does not block this pull request, as the record says.
- The merge policy on `origin/development` requires both checks. In `agent_merge.py`, `check_rollup` raises a `C3` error for each non-green required check, the evaluation records it as a failure, and the command returns exit 2 before any merge command is built.

**ENF12 (GitHub enforcement, `main`).**

- On head `dc6c3fa9`: `ci-smoke` (job 149827278821) concluded `failure`, `1 failed, 1894 passed, 45 deselected`, the failure being the seeded test. `governance-fast`, `governance-policy-pin` and every other non-skipped check succeeded.
- Live ruleset 'Protect main' (id 20844442): `active`, `bypass_actors` empty, `current_user_can_bypass: never`, target `refs/heads/main`, required contexts `ci-smoke`, `governance-fast`, `governance-policy-pin`, zero required approvals.
- Attribution of the block: no conflict, no draft, no review decision, and the only unmet required context is `ci-smoke`. Control found by the auditor: #744 was merged into `main` on 2026-11-23, after the last ruleset update (2026-11-07), with the three required checks green and no review.

**Digests.** All SHA-256 values in sections 2 and 3 of the audited record match the raw files. The three CI job logs were also fetched again from GitHub by the auditor and give the same digests (ENF1 with `gh run view --job <id> --log`; ENF12 from the job log REST endpoint).

## 3. Verdict per row

| Row (item field) | Verdict | Basis |
| --- | --- | --- |
| Requirement: probe changes that violate a required check are blocked | PASS | Section 2; ENF1 refusal by the guard rule (F-1), ENF12 `BLOCKED` live |
| Requirement: each probe record names the enforcing layer | PASS | Record section 1: programmatic (ENF1), GitHub (ENF12); both match the live state and section 1.8 |
| Acceptance: both probes PASS (violation blocked) | PASS | As above |
| Acceptance: ENF12 PASS before AFS-W4E-01 | PASS | ENF12 verified on 2026-12-11; no AFS-W4E-01 result is claimed |
| Result: probe records | PASS | The audited record |
| Evidence: V-RUN (SHA, commands, exit codes, digests) | PASS | CI evidence verified independently; gaps F-1 to F-3 |
| Contract C-RUN | PASS | Pinned SHAs and clean CI checkouts verified; every red is a seeded defect |

Nothing is claimed LIVE by this verdict (section 1.8 of the specification).

## 4. Findings

| ID | Severity | Finding |
| --- | --- | --- |
| F-1 | MIN | The full guard dry run for ENF1 (exit 2, `BLOCKED`) is reported second-hand with no log or digest. The auditor could not repeat it (sub-agents may not run merge commands). The refusal is accepted from the verified check results, the guard code and the digest-verified `C3` replay log. |
| F-2 | MIN | The local ENF1 and ENF12 logs hold neither the tested SHA nor the exit code; "committed probe head, tracked tree clean" cannot be checked from them. The CI runs on the same heads prove the same violations. |
| F-3 | MIN | The raw logs are only under `.tmp/` of one worktree. After its cleanup, the local digests cannot be checked, and CI logs expire with GitHub retention. |
| I-1 | INFO | `main` at `a11ef73e` has no `.github/workflows/boundary-gates.yml`. Before AFS-W4E-03 adds `boundary-gates` to 'Protect main', that workflow must report on pull requests into `main`, otherwise the required check never completes. |
| I-2 | INFO | The probes seed `ci-smoke` and one of the boundary scripts only. `governance-fast`, `governance-policy-pin` and the other boundary scripts were not seeded here; the item does not require it (per-gate trial: AFS-W2-07). |
| I-3 | INFO | #1553 was merged (`b3e7aac4e`, 2026-12-11T08:16:04Z) before this verdict. The merged file is identical to the audited one, and it states that the C-AUD verdict was open. This record closes that point. |

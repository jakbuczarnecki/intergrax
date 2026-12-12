# EC-0010 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: EC-0010; local_c28a9d69-d350-41d8-b3f5-d767329eb9de; Claude Sonnet 5.5 in Claude Code (executor)
- Specification commit: `475f11cba5d420df997dc55ed48ecd16de74e188`
- Candidate / tree: `73591e5d237479e1673c0edd401f3d0b4b8fa0e0` / `1d4b329c06aa35aa5785c5430af19a1affd6b58b`
- Status: COMPLETE
- Outcome: The EC-0007 R04 behavior (strict GCA launcher releases the writer lease and preserves errors on startup or lifespan failure) is verified on the development commit that merged T-IGX-117-A, which carries the unchanged R04 repair and the EVOL-X repairs; no product change. A fresh W4.3 verifier session, distinct from the executor and from the EC-0008 and EC-0009 verifiers, replayed every R/CP and returned PASS. Acceptance is not claimed here; it depends on the file_exchange_accept verdict recorded after merge.

## 2. Verification
Executor witnesses R01-R05 and CP01-CP04 passed on the exact candidate and tree. Every pytest witness carries the `pytest.main` return code captured through a thin wrapper (on this host a plain pytest process can stay alive after its summary because of a leaked non-daemon thread, so a shell timeout gives 124, which is not claimed as a pytest code). CP01 reproduces the defect on the pre-fix production blob (2 assertion failures, return code 1) and the same nodes pass on the candidate. The verifier reported no failing witness; its deviations were: its Desktop session id was not discoverable (the orchestrator attested the id), and CP04 ran from the candidate worktree (an allowed alternative).

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "475f11cba5d420df997dc55ed48ecd16de74e188",
  "candidate": "73591e5d237479e1673c0edd401f3d0b4b8fa0e0",
  "tree": "1d4b329c06aa35aa5785c5430af19a1affd6b58b",
  "executor_session": "local_c28a9d69-d350-41d8-b3f5-d767329eb9de",
  "product_commits": [],
  "witnesses": {
    "R01": {
      "status": "PASS",
      "command": "pytest.main wrapper (runpt.py): R6::test_launcher_owned_startup_failure_releases_writer_lease -q",
      "exit_code": 0,
      "observed": "1 passed; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/R01.txt"
    },
    "R02": {
      "status": "PASS",
      "command": "runpt.py: R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q",
      "exit_code": 0,
      "observed": "2 passed; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/R02.txt"
    },
    "R03": {
      "status": "PASS",
      "command": "runpt.py: R6 normal_startup_serve_and_shutdown + factory_shutdown + strict_continuation nodes -q",
      "exit_code": 0,
      "observed": "3 passed; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/R03.txt"
    },
    "R04": {
      "status": "PASS",
      "command": "runpt.py: D4 four nodes + P2 test_p2c_02 -q",
      "exit_code": 0,
      "observed": "5 passed; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/R04.txt"
    },
    "R05": {
      "status": "PASS",
      "command": "git merge-base --is-ancestor (2fecb00, d2b932f4 -> candidate; candidate -> origin/development); git diff --name-only 80118c8..2fecb00; git diff --quiet 2fecb00 candidate -- production file and R6 test",
      "exit_code": 0,
      "observed": "all three ancestry checks exit 0; diff = exactly strict_production_serving.py, EC-0007 SPEC, T-IGX-098-C.md, R6 test; production file and R6 test identical between 2fecb00 and candidate (exit 0)",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/R05.txt"
    },
    "CP01": {
      "status": "PASS",
      "command": "disposable detached worktree at candidate with 80118c8 strict_production_serving.py restored; runpt.py R01 node + lifespan R02 node -q",
      "exit_code": 1,
      "observed": "2 failed, assertion failures, not collection errors; PYTEST_MAIN_RC=1; same nodes pass on the untouched candidate (R01, R02)",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/CP01.txt"
    },
    "CP02": {
      "status": "PASS",
      "command": "check_file_exchange.py candidate --sha --tree in the candidate checkout (0); ruff check (0); ruff format --check (0); pyright on production file (0)",
      "exit_code": 0,
      "observed": "[OK] File Exchange consistency check; ruff and pyright clean",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/CP02fe.txt, CP02ruffc.txt, CP02ruff.txt, CP02pyr.txt"
    },
    "CP03": {
      "status": "PASS",
      "command": "git log --format=%H --name-only 80118c8..2fecb00; independent verifier result embedded below",
      "exit_code": 0,
      "observed": "2 commits (2fecb00: production file, T-IGX-098-C.md, R6 test; aef5802: EC-0007 SPEC only); all authorized; verifier PASS from a distinct session",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/CP03.txt, D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
    },
    "CP04": {
      "status": "PASS",
      "command": "runpt.py tests/unit/governance/test_file_exchange_t13_prepublish.py four nodes -q",
      "exit_code": 0,
      "observed": "4 passed; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e10/CP04.txt"
    }
  },
  "gates": {
    "ticket-governance": {
      "status": "PASS",
      "evidence": "verify_plan_approval OK and verify_ticket_approvals --since origin/development pass for T-IGX-106-A (plan approved by delegate, commit 0883871ef), T-IGX-117-A (delegate commit b0255a1e6); ticket-first pre-push gates passed"
    },
    "independent-pass": {
      "status": "PASS",
      "evidence": "Fresh verifier session local_9f451e01-4143-4dc6-bd9d-626ba6fb3228 (identity attested by the orchestrator session local_23f3eef8-e67b-47de-89e1-bd03b1c6d0e7; the verifier itself could not read its Desktop id) returned PASS, request 7c1e4b52-9a3d-4f60-b8e1-2d5a90c6f713; D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
    },
    "regression-gate-governance-fast": {
      "status": "PENDING"
    },
    "regression-gate-ci-smoke": {
      "status": "PENDING"
    },
    "regression-gate-evol-x-b4-preflight": {
      "status": "PENDING"
    },
    "file-exchange-report-publication-governance": {
      "status": "PENDING"
    }
  },
  "verifier": {
    "session_id": "local_9f451e01-4143-4dc6-bd9d-626ba6fb3228",
    "request_id": "7c1e4b52-9a3d-4f60-b8e1-2d5a90c6f713",
    "result": {
      "spec_commit": "475f11cba5d420df997dc55ed48ecd16de74e188",
      "candidate": "73591e5d237479e1673c0edd401f3d0b4b8fa0e0",
      "tree": "1d4b329c06aa35aa5785c5430af19a1affd6b58b",
      "verdict": "PASS",
      "witnesses": {
        "R01": {
          "status": "PASS",
          "command": "runpt.py R6::test_launcher_owned_startup_failure_releases_writer_lease -q",
          "exit_code": 0,
          "observed": "1 passed; PYTEST_MAIN_RC=0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "R02": {
          "status": "PASS",
          "command": "runpt.py R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q",
          "exit_code": 0,
          "observed": "2 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "R03": {
          "status": "PASS",
          "command": "runpt.py R6 three R03 nodes -q",
          "exit_code": 0,
          "observed": "3 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "R04": {
          "status": "PASS",
          "command": "runpt.py D4 four nodes + P2 test_p2c_02 -q",
          "exit_code": 0,
          "observed": "5 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "R05": {
          "status": "PASS",
          "command": "git merge-base --is-ancestor x3; git diff --name-only 80118c8..2fecb00; git diff --quiet 2fecb00 candidate -- production file and R6 test",
          "exit_code": 0,
          "observed": "ancestry exit 0 x3; diff = exactly the four authorized paths; files identical (exit 0)",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "CP01": {
          "status": "PASS",
          "command": "disposable worktree at candidate + git checkout 80118c8 -- strict_production_serving.py; runpt.py R01 node + lifespan R02 node",
          "exit_code": 1,
          "observed": "2 failed; assertion failures at test lines 281 and 322; PYTEST_MAIN_RC=1; same nodes pass on untouched candidate (exit 0)",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "CP02": {
          "status": "PASS",
          "command": "check_file_exchange.py candidate; ruff check; ruff format --check; pyright",
          "exit_code": 0,
          "observed": "[OK] File Exchange consistency check; ruff x2 and pyright exit 0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "CP03": {
          "status": "PASS",
          "command": "git log --format=%H --name-only 80118c8..2fecb00",
          "exit_code": 0,
          "observed": "2 commits; only the four authorized paths; production file unchanged 2fecb00 -> candidate",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        },
        "CP04": {
          "status": "PASS",
          "command": "runpt.py test_file_exchange_t13_prepublish.py four nodes -q",
          "exit_code": 0,
          "observed": "4 passed; PYTEST_MAIN_RC=0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0010.md"
        }
      }
    }
  }
}
```

- Formal G6/IIAC/FRZ review: N/A (SPEC requires none).
- Definition of Done: R01-R05 PASS; CP01-CP04 PASS; independent verifier PASS from a distinct session; no product or test file changed by this task (net diff of this exchange: SPEC and REPORT only; the candidate itself contains the T-IGX-117-A workflow change merged beforehand).

## 3. Publication (post-publication facts)
- Product commits / candidate / target / verified remote SHA: none; candidate `73591e5d237479e1673c0edd401f3d0b4b8fa0e0` is the merge commit of PR 845 on development.
- CI on the candidate SHA: push run Regression gate 47355675028 is SUCCESS (governance-fast, ci-smoke, governance-policy-pin, evol-x-b4-preflight success; the remaining jobs skipped by design). Run: https://github.com/jakbuczarnecki/intergrax/actions/runs/47355675028
- History the earlier REPORTs and this exchange depend on (published REPORTs are immutable and not edited): (1) EC-0008 candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` has a red push run 47050053464 and file_exchange_accept returns RECOVERY for it; a workflow_dispatch run was rejected because governance-fast and evol-x-b4-preflight do not run for dispatch; nothing was dispatched. (2) EC-0009 (REPORT merged at 3334f1706) had an independent PASS but file_exchange_accept returned OPEN (CI_MISSING, POST_GATE_PENDING, PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT) because non-coordination commits lay between its candidate and REPORT; its section 4 line "Blocker: NONE" was misleading. (3) PR 840 (T-IGX-116-A, re-pin of the Claude surface pin test after PR 835) was merged before its plan approval was recorded; the approval was recorded after the fact in PR 844, which is held and not merged at the time of this REPORT. (4) A first EC-0010 candidate (`9b2f3dd599046c32d11d1565ad30a941b7ce975b`, push run 47345831680 green) was abandoned before any REPORT: PR 841 and PR 843 are md-only merges that got no Regression gate push run because unit-tests.yml excluded `**/*.md`, so no later publication commit could be reconciled; the SPEC draft for it (`8db8f35f620572f67e988e4175a00c9f24b9923e`, PR 842) was never merged and is superseded. (5) The fix is T-IGX-117-A (PR 845, merge commit `73591e5d237479e1673c0edd401f3d0b4b8fa0e0`): `governance/tickets/**` was added to the push paths of the Regression gate, a coverage increase that removes no gate.
- Report target: development / coordination/enterprise-campaign/0010-ec-0007-r04-acceptance-after-ticket-merge/REPORT.md
- `post` gates still PENDING at report time: regression-gate-governance-fast, regression-gate-ci-smoke, regression-gate-evol-x-b4-preflight, file-exchange-report-publication-governance.

## 4. ROADMAP PROGRESS & Remaining Work
- Task: EC-0010; executor COMPLETE; acceptance PENDING until the Coordinator records it.
- Package/capability: PROD-Q R04 scoped delivery; acceptance register is Coordinator-owned and not edited here.
- Roadmap: not changed.
- Blocker/owner/resume condition: acceptance is open until `file_exchange_accept` is run on the merged REPORT; its verdict is recorded by the Coordinator and is not asserted here. Known open item: the approval for T-IGX-116-A (PR 844) is not merged. The EC-0007 candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` itself remains RECOVERY and is superseded by this candidate for acceptance.
- Elapsed time, operator interventions, cost: UNKNOWN.

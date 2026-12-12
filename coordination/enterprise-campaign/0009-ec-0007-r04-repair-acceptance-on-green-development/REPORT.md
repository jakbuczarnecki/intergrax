# EC-0009 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: EC-0009; local_c28a9d69-d350-41d8-b3f5-d767329eb9de; Claude Sonnet 5.5 in Claude Code (executor)
- Specification commit: `82aa94df20da5243e48322536806b1ac4e46ea62`
- Candidate / tree: `6ccbef3afd911194a70c7c769299a6759b9dd867` / `60a76fb7812a7cd7b9cbfa5697d02971ed4fe05e`
- Status: COMPLETE
- Outcome: The EC-0007 R04 behavior (strict GCA launcher releases the writer lease and preserves errors on startup or lifespan failure) is verified on a green development candidate that carries the unchanged R04 repair and the T-IGX-101-A EVOL-X repairs; no product change. A fresh W4.3 verifier session, distinct from the executor and from the EC-0008 verifier, replayed every R/CP and returned PASS.

## 2. Verification
Executor witnesses R01-R05 and CP01-CP04 passed on the exact candidate and tree. Every pytest witness carries the `pytest.main` return code captured through a thin wrapper (on this host a plain pytest process can stay alive after its summary because of a leaked non-daemon thread, so a shell timeout gives 124, which is not claimed as a pytest code). CP01 reproduces the defect on the pre-fix production blob (2 assertion failures, return code 1) and the same nodes pass on the candidate. The verifier reported no deviations.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "82aa94df20da5243e48322536806b1ac4e46ea62",
  "candidate": "6ccbef3afd911194a70c7c769299a6759b9dd867",
  "tree": "60a76fb7812a7cd7b9cbfa5697d02971ed4fe05e",
  "executor_session": "local_c28a9d69-d350-41d8-b3f5-d767329eb9de",
  "product_commits": [],
  "witnesses": {
    "R01": {
      "status": "PASS",
      "command": "pytest.main wrapper (runpt.py): R6::test_launcher_owned_startup_failure_releases_writer_lease -q",
      "exit_code": 0,
      "observed": "1 passed in 45.07s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/R01.txt"
    },
    "R02": {
      "status": "PASS",
      "command": "runpt.py: R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q",
      "exit_code": 0,
      "observed": "2 passed in 11.77s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/R02.txt"
    },
    "R03": {
      "status": "PASS",
      "command": "runpt.py: R6 normal_startup_serve_and_shutdown + factory_shutdown + strict_continuation nodes -q",
      "exit_code": 0,
      "observed": "3 passed in 5.46s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/R03.txt"
    },
    "R04": {
      "status": "PASS",
      "command": "runpt.py: D4 four nodes + P2 test_p2c_02 -q",
      "exit_code": 0,
      "observed": "5 passed in 10.37s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/R04.txt"
    },
    "R05": {
      "status": "PASS",
      "command": "git merge-base --is-ancestor (2fecb00, d2b932f4 -> candidate; candidate -> origin/development); git diff --name-only 80118c8..2fecb00; git diff --quiet 2fecb00 candidate -- production file and R6 test",
      "exit_code": 0,
      "observed": "all three ancestry checks exit 0; diff = exactly strict_production_serving.py, EC-0007 SPEC, T-IGX-098-C.md, R6 test; production file and R6 test identical between 2fecb00 and candidate (exit 0)",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/R05.txt"
    },
    "CP01": {
      "status": "PASS",
      "command": "disposable detached worktree at candidate with 80118c8 strict_production_serving.py restored; runpt.py R01 node + lifespan R02 node -q",
      "exit_code": 1,
      "observed": "2 failed in 34.08s, assertion failure (session.is_closed is True), not collection errors; PYTEST_MAIN_RC=1; same nodes pass on the untouched candidate (R01, R02)",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/CP01.txt"
    },
    "CP02": {
      "status": "PASS",
      "command": "check_file_exchange.py candidate --sha --tree in the candidate checkout (0); ruff check (0); ruff format --check (0); pyright on production file (0)",
      "exit_code": 0,
      "observed": "[OK] File Exchange consistency check; ruff and pyright clean",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/CP02fe.txt, CP02ruffc.txt, CP02ruff.txt, CP02pyr.txt"
    },
    "CP03": {
      "status": "PASS",
      "command": "git log --format=%H --name-only 80118c8..2fecb00; independent verifier result embedded below",
      "exit_code": 0,
      "observed": "2 commits (2fecb00: production file, T-IGX-098-C.md, R6 test; aef5802: EC-0007 SPEC only); all authorized; verifier PASS from a distinct session",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/CP03.txt, D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
    },
    "CP04": {
      "status": "PASS",
      "command": "runpt.py tests/unit/governance/test_file_exchange_t13_prepublish.py four nodes -q",
      "exit_code": 0,
      "observed": "4 passed in 11.45s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/e9/CP04.txt"
    }
  },
  "gates": {
    "ticket-governance": {
      "status": "PASS",
      "evidence": "verify_plan_approval OK and verify_ticket_approvals --since origin/development pass for T-IGX-104-A (delegate commit 2584e63fc); ticket-first pre-push gates passed"
    },
    "independent-pass": {
      "status": "PASS",
      "evidence": "Fresh verifier session local_8821e527-3850-4f23-a4a4-397ac20cc449 returned PASS, request 0167df03-09ab-4abf-b36e-510ed73c09bd; D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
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
    "session_id": "local_8821e527-3850-4f23-a4a4-397ac20cc449",
    "request_id": "0167df03-09ab-4abf-b36e-510ed73c09bd",
    "result": {
      "spec_commit": "82aa94df20da5243e48322536806b1ac4e46ea62",
      "candidate": "6ccbef3afd911194a70c7c769299a6759b9dd867",
      "tree": "60a76fb7812a7cd7b9cbfa5697d02971ed4fe05e",
      "verdict": "PASS",
      "witnesses": {
        "R01": {
          "status": "PASS",
          "command": "runpt.py R6::test_launcher_owned_startup_failure_releases_writer_lease -q",
          "exit_code": 0,
          "observed": "1 passed; PYTEST_MAIN_RC=0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "R02": {
          "status": "PASS",
          "command": "runpt.py R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q",
          "exit_code": 0,
          "observed": "2 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "R03": {
          "status": "PASS",
          "command": "runpt.py R6 three R03 nodes -q",
          "exit_code": 0,
          "observed": "3 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "R04": {
          "status": "PASS",
          "command": "runpt.py D4 four nodes + P2 test_p2c_02 -q",
          "exit_code": 0,
          "observed": "5 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "R05": {
          "status": "PASS",
          "command": "git merge-base --is-ancestor x3; git diff --name-only 80118c8..2fecb00; git diff --quiet 2fecb00 candidate -- production file and R6 test",
          "exit_code": 0,
          "observed": "ancestry exit 0 x3; diff = exactly the four authorized paths; files identical (exit 0)",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "CP01": {
          "status": "PASS",
          "command": "disposable worktree at candidate + git checkout 80118c8 -- strict_production_serving.py; runpt.py R01 node + lifespan R02 node",
          "exit_code": 1,
          "observed": "2 failed; assertion failures at test lines 281 and 322; PYTEST_MAIN_RC=1; same nodes pass on untouched candidate (exit 0)",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "CP02": {
          "status": "PASS",
          "command": "check_file_exchange.py candidate; ruff check; ruff format --check; pyright",
          "exit_code": 0,
          "observed": "[OK] File Exchange consistency check; ruff x2 and pyright exit 0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "CP03": {
          "status": "PASS",
          "command": "git log --format=%H --name-only 80118c8..2fecb00",
          "exit_code": 0,
          "observed": "2 commits; only the four authorized paths; production file unchanged 2fecb00 -> candidate",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        },
        "CP04": {
          "status": "PASS",
          "command": "runpt.py test_file_exchange_t13_prepublish.py four nodes -q",
          "exit_code": 0,
          "observed": "4 passed; PYTEST_MAIN_RC=0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result-ec0009.md"
        }
      }
    }
  }
}
```

- Formal G6/IIAC/FRZ review: N/A (SPEC requires none).
- Definition of Done: R01-R05 PASS; CP01-CP04 PASS; independent verifier PASS from a distinct session; no product, test, CI or governance-engine file changed (net diff of the batch: ticket, plan, SPEC, REPORT).

## 3. Publication (post-publication facts)
- Product commits / candidate / target / verified remote SHA: none; candidate `6ccbef3afd911194a70c7c769299a6759b9dd867` is an ancestor of origin/development.
- CI on the candidate SHA: push run Regression gate 47288394580 is SUCCESS (ci-smoke, governance-policy-pin, evol-x-b4-preflight, governance-fast success; the remaining jobs skipped by design). Run: https://github.com/jakbuczarnecki/intergrax/actions/runs/47288394580
- Corrections to the EC-0008 REPORT (published, immutable): (1) CI on the EC-0007 candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` was not pending: push run 47050053464 is red on governance-fast and evol-x-b4-preflight, repaired later on development by T-IGX-101-A, which that tree does not contain; (2) the EC-0008 blocker was not NONE, file_exchange_accept returns RECOVERY for that SHA; (3) a workflow_dispatch run on that tree was rejected because those two jobs do not run for dispatch and a success would have masked them; nothing was dispatched; (4) the EC-0008 CP02 first candidate-identity run exited 1 because it ran in a checkout whose HEAD was not the candidate; the REPORT recorded the rerun (exit 0).
- Report target: development / coordination/enterprise-campaign/0009-ec-0007-r04-repair-acceptance-on-green-development/REPORT.md
- `post` gates still PENDING at report time: regression-gate-governance-fast, regression-gate-ci-smoke, regression-gate-evol-x-b4-preflight, file-exchange-report-publication-governance.

## 4. ROADMAP PROGRESS & Remaining Work
- Task: EC-0009; executor COMPLETE; acceptance PENDING until the Coordinator records it.
- Package/capability: PROD-Q R04 scoped delivery; acceptance register is Coordinator-owned and not edited here.
- Roadmap: not changed.
- Blocker/owner/resume condition: NONE for this candidate, subject to the file_exchange_accept verdict at merge; the EC-0007 candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` itself remains RECOVERY and is superseded by this candidate for acceptance.
- Elapsed time, operator interventions, cost: UNKNOWN.

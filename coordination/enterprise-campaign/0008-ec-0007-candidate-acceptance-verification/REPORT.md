# EC-0008 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: EC-0008; local_c28a9d69-d350-41d8-b3f5-d767329eb9de; Claude Sonnet 5.5 in Claude Code (executor)
- Specification commit: `132298b603ac214d88968123d287f509037e721c`
- Candidate / tree: `2fecb00a6850e67aca18b6dffa3cb973505e5892` / `bdefe4cf314445553bd2054b7051caa7ef3d9261`
- Status: COMPLETE
- Outcome: Existing EC-0007 R04 behavior (strict GCA launcher releases the writer lease and preserves errors on startup or lifespan failure) verified on the unchanged candidate; no product change. A fresh W4.3 verifier session replayed every R/CP and returned PASS.

## 2. Verification
Executor witnesses R01-R05 and CP01-CP04 passed on the exact candidate and tree, with pytest.main return codes captured through a thin wrapper (on this host a plain pytest process stays alive after its summary because of a leaked non-daemon thread, so shell exit codes are 124 and are not claimed as pytest codes). CP01 reproduces the defect on the baseline production file (2 assertion failures) and passes on the candidate.

Verifier deviations, recorded: D1 R02 exit not captured first time, superseded by Addendum 2 (0); D2 verifier id was a harness id, resolved in the Addendum (host session local_e675b4a1-e16b-4ace-9069-8f669ac9b672); D3 CP01 red process hung and was killed, superseded by Addendum 2 (1); D4 first CP01 attempt lacked a synced venv and was rerun; Addendum 3 supplies the CP03 and R05 exits (0). None changes a verdict.

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "132298b603ac214d88968123d287f509037e721c",
  "candidate": "2fecb00a6850e67aca18b6dffa3cb973505e5892",
  "tree": "bdefe4cf314445553bd2054b7051caa7ef3d9261",
  "executor_session": "local_c28a9d69-d350-41d8-b3f5-d767329eb9de",
  "product_commits": [],
  "witnesses": {
    "R01": {
      "status": "PASS",
      "command": "uv-venv python runpt_exec.py R6::test_launcher_owned_startup_failure_releases_writer_lease -q (pytest.main wrapper)",
      "exit_code": 0,
      "observed": "1 passed in 32.19s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-R01.txt"
    },
    "R02": {
      "status": "PASS",
      "command": "runpt_exec.py R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q",
      "exit_code": 0,
      "observed": "2 passed in 9.04s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-R02.txt"
    },
    "R03": {
      "status": "PASS",
      "command": "runpt_exec.py R6 normal_startup_serve_and_shutdown + factory_shutdown + strict_continuation nodes -q",
      "exit_code": 0,
      "observed": "3 passed in 6.20s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-R03.txt"
    },
    "R04": {
      "status": "PASS",
      "command": "runpt_exec.py D4 four nodes + P2 test_p2c_02 -q",
      "exit_code": 0,
      "observed": "5 passed in 9.76s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-R04.txt"
    },
    "R05": {
      "status": "PASS",
      "command": "git merge-base --is-ancestor 2fecb00 origin/development; git diff --name-only 80118c8..2fecb00",
      "exit_code": 0,
      "observed": "ancestor yes; diff lists exactly strict_production_serving.py, EC-0007 SPEC, T-IGX-098-C.md, R6 test file",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-R05.txt"
    },
    "CP01": {
      "status": "PASS",
      "command": "detached worktree at 2fecb00 with 80118c8 strict_production_serving.py restored; runpt_exec.py R6 R01 node + lifespan R02 node -q",
      "exit_code": 1,
      "observed": "2 failed in 26.18s, assertion failures (not collection errors), PYTEST_MAIN_RC=1; same nodes pass on the untouched candidate (R01, R02)",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-CP01.txt"
    },
    "CP02": {
      "status": "PASS",
      "command": "check_file_exchange.py candidate --sha 2fecb00 --tree bdefe4cf (exit 0); ruff check + format --check (0); pyright on production file (0)",
      "exit_code": 0,
      "observed": "[OK] File Exchange consistency check; All checks passed; 2 files already formatted; 0 errors, 0 warnings",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-CP02-fe.txt, exec-CP02-ruff.txt, exec-CP02-pyright.txt"
    },
    "CP03": {
      "status": "PASS",
      "command": "git log --format='%H %s' --name-only 80118c8..2fecb00; independent verifier result embedded below",
      "exit_code": 0,
      "observed": "2 commits (2fecb00: production file, T-IGX-098-C.md, R6 test; aef5802: EC-0007 SPEC only); all authorized; verifier PASS from a distinct session",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-CP03.txt, verifier-result.md"
    },
    "CP04": {
      "status": "PASS",
      "command": "runpt_exec.py tests/unit/governance/test_file_exchange_t13_prepublish.py four nodes -q",
      "exit_code": 0,
      "observed": "4 passed in 8.23s; PYTEST_MAIN_RC=0",
      "evidence": "D:/Projekty/_wt/_scratch/sddrec/exec-CP04.txt"
    }
  },
  "gates": {
    "ticket-governance": {
      "status": "PASS",
      "evidence": "verify_ticket_approvals --since origin/development: 1 checked, 0 failed (T-IGX-102-A, approved by delegate commit 04598baa6); ticket-first pre-push gate passed"
    },
    "independent-pass": {
      "status": "PASS",
      "evidence": "Fresh verifier session local_e675b4a1-e16b-4ace-9069-8f669ac9b672 returned PASS, request 258e666c-39f2-4b13-afc0-47d39b0853b4; D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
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
    "session_id": "local_e675b4a1-e16b-4ace-9069-8f669ac9b672",
    "request_id": "258e666c-39f2-4b13-afc0-47d39b0853b4",
    "result": {
      "spec_commit": "132298b603ac214d88968123d287f509037e721c",
      "candidate": "2fecb00a6850e67aca18b6dffa3cb973505e5892",
      "tree": "bdefe4cf314445553bd2054b7051caa7ef3d9261",
      "verdict": "PASS",
      "witnesses": {
        "R01": {
          "status": "PASS",
          "command": "uv run --no-sync pytest R6::test_launcher_owned_startup_failure_releases_writer_lease -q",
          "exit_code": 0,
          "observed": "1 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
        },
        "R02": {
          "status": "PASS",
          "command": "pytest.main wrapper: R6 lifespan_attachment_failure + cleanup_failure_preserves_both_errors -q (Addendum 2)",
          "exit_code": 0,
          "observed": "2 passed, 1 warning in 5.72s; pytest.main return code 0",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md Addendum 2"
        },
        "R03": {
          "status": "PASS",
          "command": "pytest R6 three R03 nodes -q",
          "exit_code": 0,
          "observed": "3 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
        },
        "R04": {
          "status": "PASS",
          "command": "pytest D4 four nodes + P2 test_p2c_02 -q",
          "exit_code": 0,
          "observed": "5 passed",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
        },
        "R05": {
          "status": "PASS",
          "command": "git merge-base --is-ancestor 2fecb00 origin/development; git diff --name-only 80118c8..2fecb00",
          "exit_code": 0,
          "observed": "ancestor yes; diff = exactly 4 files: strict_production_serving.py, EC-0007 SPEC.md, T-IGX-098-C.md, R6 test file",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md Addendum 3"
        },
        "CP01": {
          "status": "PASS",
          "command": "disposable detached worktree at 2fecb00 + git checkout 80118c8 -- strict_production_serving.py; pytest.main wrapper R01 node + lifespan R02 node (Addendum 2)",
          "exit_code": 1,
          "observed": "2 failed, 1 warning in 4.80s; AssertionError at test file lines 281 and 322; pytest.main return code 1; same nodes pass on untouched candidate",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md Addendum 2"
        },
        "CP02": {
          "status": "PASS",
          "command": "check_file_exchange.py candidate; ruff check; ruff format --check; pyright",
          "exit_code": 0,
          "observed": "[OK] File Exchange consistency check; All checks passed!; 2 files already formatted; pyright 0 errors, 0 warnings",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
        },
        "CP03": {
          "status": "PASS",
          "command": "git log --format=%H --name-only 80118c8..2fecb00 (Addendum 3)",
          "exit_code": 0,
          "observed": "2 commits: 2fecb00 (production file, T-IGX-098-C.md, R6 test) and aef5802 (EC-0007 SPEC.md only); all paths authorized",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md Addendum 3"
        },
        "CP04": {
          "status": "PASS",
          "command": "pytest tests/unit/governance/test_file_exchange_t13_prepublish.py four nodes -q at 132298b6",
          "exit_code": 0,
          "observed": "4 passed in 6.86s",
          "evidence": "D:/Projekty/_wt/_scratch/sddrec/verifier-result.md"
        }
      }
    }
  }
}
```

- Formal G6/IIAC/FRZ review: N/A (SPEC requires none).
- Definition of Done: R01-R05 PASS; CP01-CP04 PASS; independent verifier PASS from a distinct session; no product, test, CI or governance-engine file changed (net diff of the batch: ticket, plan, SPEC, REPORT).

## 3. Publication (post-publication facts)
- Product commits / candidate / target / verified remote SHA: none; candidate `2fecb00a6850e67aca18b6dffa3cb973505e5892` is an ancestor of origin/development.
- CI on the candidate SHA: PENDING (the EC-0007 candidate run had EVOL-X blockers outside this task; CI of this batch is checked on the pull request).
- Report target: development / coordination/enterprise-campaign/0008-ec-0007-candidate-acceptance-verification/REPORT.md
- `post` gates still PENDING at report time: regression-gate-governance-fast, regression-gate-ci-smoke, regression-gate-evol-x-b4-preflight, file-exchange-report-publication-governance.

## 4. ROADMAP PROGRESS & Remaining Work
- Task: EC-0008; executor COMPLETE; acceptance PENDING until the Coordinator records it.
- Package/capability: PROD-Q R04 scoped delivery; acceptance register is Coordinator-owned and not edited here.
- Roadmap: not changed.
- Blocker/owner/resume condition: NONE.
- Elapsed time, operator interventions, cost: UNKNOWN.

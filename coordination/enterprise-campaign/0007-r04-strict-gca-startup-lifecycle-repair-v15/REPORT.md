# EC-0007 — Execution Report

Template version: 1.5.

## 1. Identity & Result
- Task / session / runtime: EC-0007 / INTEGRAX | SDD | W4 | EC-0007 DELIVERY COMPLETION / Cursor Composer executor
- Specification commit: `aef5802c96bca5fa17a9cbd8618f6d9e5e158bc1`
- Candidate / tree: `2fecb00a6850e67aca18b6dffa3cb973505e5892` / `bdefe4cf314445553bd2054b7051caa7ef3d9261`
- Status: PARTIAL
- Outcome: R04 production fix is on `origin/development` (candidate `2fecb00`): strict GCA wrapper closes launcher-owned session on host construction or lifespan-attachment failure, preserves primary exception, and groups secondary cleanup failures. File Exchange acceptance is incomplete: no distinct W4.3 verifier PASS, post-CI gates red on unrelated EVOL-X blockers, and CP01 chronological RED is documented as post-implementation replay only.

## 2. Verification

| ID | Result | Summary |
| --- | --- | --- |
| R01 | PASS | Startup failure releases writer lease before manual `session.close`; sentinel identity preserved (executor + candidate-worktree replay 39-suite context). |
| R02 | PASS | Lifespan-attachment and secondary-cleanup `ExceptionGroup` witnesses in R6 module. |
| R03 | PASS | Full R6 module green on candidate (`witness-r03-r04-rerun.txt`, 39 collected). |
| R04 | PASS | Full D4 + P2C suites in same replay. |
| R05 | PASS | Product delta exactly three authorized paths vs baseline `80118c8cd…`; commit `2fecb00`. |
| CP01 | PASS (replay) | RED reproduced on baseline production in `ec0007-red-repro` @ `63014862` — **not** chronological pre-GREEN RED (`cp01-red-repro-manifest.json`). |
| CP02 | PASS | GREEN on `2fecb00` / `bdefe4cf…`. |
| CP03 | **BLOCKED** | No completed distinct-session `cursor-agent` verifier PASS; prior dispatches aborted (`verifier-handoff.md`; no `verifier-agent-raw.txt`). |
| CP04 | PARTIAL | D0-3 product publish evidenced by CI run [47050053464](https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464) on SHA `2fecb00`; T13 product-range check PASS in `.tmp/session/EC-0007/t13-positive-product-range.txt` (historical executor). Independent-pass pre-gate not satisfied. |

- Mandatory separate verification agent: **NOT RUN** (distinct W4.3 verifier session never returned PASS; do not treat executor replay as independent evidence).

### CI on candidate SHA `2fecb00` (run 47050053464)
| Gate | Result | Owner / resume |
| --- | --- | --- |
| regression-gate-ci-smoke | PASS | — |
| regression-gate-governance-fast | **FAIL** | `test_evol_x_real_repo_fresh_clone` — EVOL-X **A-11 stale audit** on `testing_support/change_safety/discovery/closed_world.py` and `tests/qualification/evol_x/data/exclusion_register_cw12_baseline.v1.json`. Owner: EVOL-X / IIAC qualification track; out of EC-0007 scope. |
| regression-gate-evol-x-b4-preflight | **FAIL** | Multiple EVOL-X B4/W402 negative guards (e.g. `test_ra_b4_03_real_register_rows_still_classify_correctly`, FRZ-EVOL row promotion / A-18 blocker lifecycle). Owner: EVOL-X closure program; out of EC-0007 scope. |

<!-- FILE_EXCHANGE_RECEIPT -->
```json
{
  "spec_commit": "aef5802c96bca5fa17a9cbd8618f6d9e5e158bc1",
  "candidate": "2fecb00a6850e67aca18b6dffa3cb973505e5892",
  "tree": "bdefe4cf314445553bd2054b7051caa7ef3d9261",
  "executor_session": "INTEGRAX | SDD | W4 | EC-0007 DELIVERY COMPLETION",
  "product_commits": ["2fecb00a6850e67aca18b6dffa3cb973505e5892"],
  "witnesses": {
    "R01": {"status": "PASS", "command": "pytest R6 startup-failure witness", "exit_code": 0, "observed": "session.is_closed before manual finally; STORE_QUERY_FAILED then reopen", "evidence": "tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py @ 2fecb00"},
    "R02": {"status": "PASS", "command": "pytest R6 lifespan + ExceptionGroup witnesses", "exit_code": 0, "observed": "lease release + dual-error group", "evidence": "same module @ 2fecb00"},
    "R03": {"status": "PASS", "command": "uv run --no-sync pytest tests/unit/applications/governed_contractor/test_prod_q_r1_r6_strict_gca_lifecycle.py -q", "exit_code": 0, "observed": "6 passed on candidate worktree", "evidence": ".tmp/session/EC-0007/witness-r03-r04-rerun.txt"},
    "R04": {"status": "PASS", "command": "uv run --no-sync pytest test_prod_q_r1_r7_d4... + p2c... -q", "exit_code": 0, "observed": "39 passed combined", "evidence": ".tmp/session/EC-0007/witness-r03-r04-rerun.txt"},
    "R05": {"status": "PASS", "command": "git diff --name-only 80118c8cd..2fecb00 scoped paths", "exit_code": 0, "observed": "strict_production_serving.py, R6 tests, T-IGX-098-C only", "evidence": "git @ 2fecb00"},
    "CP01": {"status": "PASS", "command": "RED replay ec0007-red-repro @ 63014862", "exit_code": 1, "observed": "2 failed session.is_closed on baseline production; chronological RED NOT_SATISFIED", "evidence": ".tmp/session/EC-0007/cp01-red-repro-manifest.json"},
    "CP02": {"status": "PASS", "command": "candidate identity + GREEN regressions", "exit_code": 0, "observed": "check_file_exchange candidate OK; 39 pytest passed", "evidence": ".tmp/session/EC-0007/gate-green-r6-d4-p2c.txt"},
    "CP03": {"status": "BLOCKED", "command": "cursor-agent W4.3 independent replay", "observed": "No verifier PASS receipt; executor-only replay", "evidence": ".tmp/session/EC-0007/verifier-handoff.md"},
    "CP04": {"status": "BLOCKED", "command": "CI run 47050053464 + historical T13 range", "observed": "Product on remote; smoke PASS; governance-fast and evol-x FAIL; independent-pass missing", "evidence": "https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464"}
  },
  "gates": {
    "red-defect-reproduction": {"status": "PASS", "evidence": "cp01-red-repro-manifest.json (replay)"},
    "green-r6": {"status": "PASS", "evidence": ".tmp/session/EC-0007/witness-r03-r04-rerun.txt"},
    "adjacent-d4": {"status": "PASS", "evidence": ".tmp/session/EC-0007/witness-r03-r04-rerun.txt"},
    "p2c-http-admission": {"status": "PASS", "evidence": ".tmp/session/EC-0007/witness-r03-r04-rerun.txt"},
    "scoped-ruff": {"status": "PASS", "evidence": ".tmp/session/EC-0007/gate-ticket-governance.txt"},
    "scoped-pyright": {"status": "PASS", "evidence": "strict_production_serving.py @ 2fecb00"},
    "diff-check": {"status": "PASS", "evidence": "pre-commit @ 2fecb00 publish"},
    "environment-conformance": {"status": "PASS", "evidence": ".tmp/session/EC-0007/gate-ticket-governance.txt"},
    "ticket-governance": {"status": "PASS", "evidence": ".tmp/session/EC-0007/gate-ticket-governance.txt"},
    "independent-pass": {"status": "BLOCKED", "evidence": "No verifier PASS"},
    "t13-publication-binding": {"status": "PASS", "evidence": ".tmp/session/EC-0007/t13-positive-product-range.txt"},
    "guarded-prepush": {"status": "PASS", "evidence": "push preflight @ 2fecb00 publication"},
    "regression-gate-governance-fast": {"status": "FAIL", "evidence": "https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464 job governance-fast"},
    "regression-gate-ci-smoke": {"status": "PASS", "evidence": "https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464 job ci-smoke"},
    "regression-gate-evol-x-b4-preflight": {"status": "FAIL", "evidence": "https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464 job evol-x-b4-preflight"},
    "file-exchange-report-publication-governance": {"status": "PENDING", "evidence": "this report commit"}
  }
}
```

- Definition of Done: Product R04 delivered and regression-green on `2fecb00`. **Not met:** W4.3 independent PASS, all post-gates PASS, Coordinator ACCEPTED.

## 3. Publication
- Product commits: `2fecb00a6850e67aca18b6dffa3cb973505e5892` on `origin/development` (ancestor of tip `6dbb3c7d0`; published before subsequent SDD model-neutral commits).
- CI on candidate: run [47050053464](https://github.com/jakbuczarnecki/intergrax/actions/runs/47050053464) — smoke **PASS**; governance-fast **FAIL**; evol-x-b4-preflight **FAIL** (EVOL-X owners).
- Report target: `development` / `coordination/enterprise-campaign/0007-r04-strict-gca-startup-lifecycle-repair-v15/REPORT.md`
- Post gate `file-exchange-report-publication-governance`: PENDING until this artifact is pushed and validated.

## 4. ROADMAP PROGRESS & Remaining Work
- Task: EC-0007 — executor **PARTIAL**; acceptance **PENDING** (Coordinator).
- Capability: PROD-Q R04 scoped delivery — product behavior delivered; formal File Exchange acceptance blocked on CP03 and post-CI.
- Blocker: (1) Distinct W4.3 verifier session — resume with `cursor-agent` + `.tmp/session/EC-0007/verifier-handoff.md`. (2) Post CI — EVOL-X program, not EC-0007.
- Iterations / operator interventions: CP01 chronological gap documented; model-neutral commits after product do not alter EC-0007 candidate.
- Elapsed / cost: UNKNOWN.
# AF-0003 — Execution Report

Template version: 1.4.1.

## 1. Identity & Result
- Task / session name / session ID / runtime / specification commit: AF-0003 / `INTEGRAX | ARCH-FREEZE | AF-0003 | NOT-COMPOSED-INDEPENDENT-QUALIFICATION` / executor Cursor Composer session (this chat) / SPEC_COMMIT `f371ae4b4a2549d4992be35048d1269fcea307d5` (protocol v1.4 pinned @ `44c118f28a475f8eea42db35f51ef9cf86475a16`).
- Product qualification baseline full SHA / tree: `44c118f28a475f8eea42db35f51ef9cf86475a16` / `f53933b47b0696103b20abe1c7df695b7bdf5824`. Witness workspace HEAD `ab45c6d15ff15a1c197ee6668ca58ffd66b722a1` / tree `0d3abe3d2f6fe0348d28fdfb18550f0e967f2127` (pinned gate/test paths identical to baseline; `git diff 44c118f..HEAD` on those paths empty). Implementation ancestry on `origin/development`: `86602507054756b49dfe824d0355de69e78894ba`, `4b14219e201efd7ffff238fa12309b41d76148f0`.
- Status: **COMPLETE** (conditional on verified report publication on `development`).
- Functional outcome: Independently qualified existing fail-closed NOT_COMPOSED gate behavior — expected domain refusal exit 0; injected RuntimeError, AssertionError, and pass-through without refusal exit 1 with correct diagnostics. No product, test, or governance edits.

## 2. Verification
- **CP01** PASS — baseline/tree and implementation commits verified; workspace tracked porcelain clean before report commit; NC-RAISE covered in cmd1.
- **CP02** PASS — executor commands 1–4 with recorded exits; evidence under `.tmp/session/af-0003/cmd1-pytest.txt` … `cmd4-assertion.txt`.
- **CP03** PASS — mandatory fresh verifier (`cursor-agent`, session `29b501e5-0f21-46d9-91e8-594047e50904`, request `bb80edf4-7872-4032-a117-618a7c27c8cb`) independently re-ran commands 1–5; overall PASS (receipt below).
- **CP04** PASS — `uv run python -m scripts.governance.igx_gov ticket` exit 0 (`push-fast` PASS); report-only commit pending publication step; shared remote mandatory CI not asserted globally green (see residuals).
- **R01** PASS — cmd1: 6 passed exit 0; cmd2 exit 0, stdout contains `RevisionTrustAdmissionNotComposedError`.
- **R02** PASS — `test_nt_plg_08_1_unexpected_runtime_error_fails` in cmd1; cmd3 exit 1, diagnostic contains `RuntimeError`.
- **R03** PASS — `test_nt_plg_08_1_unexpected_assertion_error_fails` in cmd1; cmd4 exit 1, diagnostic contains `AssertionError`.
- **R04** PASS — `test_nt_plg_08_1_successful_pass_through_fails` in cmd1 (6-test module).
- **R05** PASS — no tracked product/test edits in this task; cmd5 clean; FRZ-PLG-08 remains **OPEN** in `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`; AF-0002 residuals preserved (Cmd3 five failures, missing AF-0002 verifier, mandatory CI evidence not resolved here).

### Required tests/gates (executor)

| Cmd | Command | Exit | Result |
| --- | --- | ---: | --- |
| 1 | `uv run pytest -q tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py tests/unit/architecture/test_rw_gates_not_composed_raises.py` | 0 | 6 passed |
| 2 | `uv run python scripts/gates/check_not_composed_reachability.py --probe` | 0 | `RevisionTrustAdmissionNotComposedError` in stdout |
| 3 | injected RuntimeError probe | 1 | `RuntimeError` in diagnostic |
| 4 | injected AssertionError probe | 1 | `AssertionError` in diagnostic |
| 5 | `git diff --check`; `git status --porcelain --untracked-files=no` | 0 | clean tracked tree |

### Mandatory separate verification agent
- Role/model: independent read-only verifier / `composer-2.5` via `%LOCALAPPDATA%\cursor-agent\cursor-agent.cmd`.
- Distinct session/request: `29b501e5-0f21-46d9-91e8-594047e50904` / `bb80edf4-7872-4032-a117-618a7c27c8cb`.
- Reviewed SPEC commit / candidate: `f371ae4b4a2549d4992be35048d1269fcea307d5` / `ab45c6d15ff15a1c197ee6668ca58ffd66b722a1` (tree `0d3abe3d2f6fe0348d28fdfb18550f0e967f2127`).
- Overall verdict: **PASS** (scoped AF-0003 criteria).

| R/CP ID | Verifier result | Witness | Finding |
| --- | --- | --- | --- |
| R01 | PASS | cmd1: 6 passed; cmd2 exit 0, `RevisionTrustAdmissionNotComposedError` | NONE |
| R02 | PASS | cmd3 exit 1, RuntimeError diagnostic | NONE |
| R03 | PASS | cmd4 exit 1, AssertionError diagnostic | NONE |
| R04 | PASS | cmd1 includes pass-through failure test | NONE |
| R05 | PASS | clean porcelain; pinned diff empty; FRZ-PLG-08 OPEN | NONE |
| CP01 | PASS | ancestry on development | NONE |
| CP02 | PASS | cmds 1–5 re-executed | NONE |
| CP03 | PASS | distinct session receipt | NONE |
| CP04 | PASS | verifier did not publish | NONE |

- Verifier receipt provenance: full JSON result in `.tmp/session/af-0003/verifier-agent.json` (local); cursor-agent stdout retained by executor.
- Additional formal independent review/certification: **N/A** (PT-Q02, G2, FRZ promotion outside scope; FRZ-PLG-08 OPEN).

### Definition of Done
- R01–R05, CP01–CP04: PASS with candidate-bound evidence.
- Scoped tests/gates and local `igx_gov ticket` / `push-fast`: PASS.
- Separate verifier PASS: satisfied.
- No new product commit; qualification of published baseline behavior only.
- Report publication: see §3 (verified after push).

## 3. Publication
- Product commit/tree: N/A (no new product change); qualified baseline `44c118f28a475f8eea42db35f51ef9cf86475a16` / `f53933b47b0696103b20abe1c7df695b7bdf5824` on `development` ancestry.
- Report target: `development` / `coordination/arch-freeze/0003-not-composed-independent-qualification/REPORT.md` (report-only commit with `Ref: governance/tickets/T-IGX-078-E.md`).

## 4. Remaining Work & Metrics
- Blocker: NONE for AF-0003 scoped qualification. AF-0002 remains PARTIAL (separate verifier, Cmd3 failures, CI evidence). FRZ-PLG-08, full NT-PLG-08-1 ticket closure, and organizational certification remain OPEN.
- Elapsed time: ~35 min wall (executor + verifier cursor-agent ~131s).
- Operator interventions: path-only SPEC handoff only.
- Evidence: `.tmp/session/af-0003/` (executor cmd logs, verifier JSON, `igx-gov-precommit.txt`).
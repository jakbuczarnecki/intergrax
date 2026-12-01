# AF-0003 — Execution Report

Template version: 1.4.

## 1. Identity & Result
- Task / required session name / actual session ID / actual model and runtime / full specification commit: AF-0003 / INTEGRAX | ARCH-FREEZE | AF-0003 | NOT-COMPOSED-INDEPENDENT-QUALIFICATION / Cursor Composer top-level executor / composer-2.5 / `f371ae4b4a2549d4992be35048d1269fcea307d5`
- Starting full SHA / status: Product candidate `44c118f28a475f8eea42db35f51ef9cf86475a16` (tree `f53933b47b0696103b20abe1c7df695b7bdf5824`); **PARTIAL** (scoped behavioral witnesses PASS at candidate; mandatory separate verifier FAIL; report publication pending this commit)
- Actual functional outcome: On the pinned candidate, NOT_COMPOSED fail-closed behavior matches NT-PLG-08-1 oracles (domain refusal exit 0; RuntimeError, AssertionError, and pass-through paths exit 1 with expected diagnostics). No product change. Formal FRZ-PLG-08 row remains OPEN.

## 2. Verification
- Requirement and checkpoint summary (executor witnesses on candidate worktree `.tmp/session/af-0003/candidate-checkout` @ `44c118f`):
  - R01: **PASS** — cmd1 six passed; cmd2 exit 0; stdout contains `RevisionTrustAdmissionNotComposedError`
  - R02: **PASS** — cmd1 includes failing tests; cmd3 exit 1; stderr `RuntimeError`
  - R03: **PASS** — cmd1 includes failing tests; cmd4 exit 1; stderr `AssertionError`
  - R04: **PASS** — cmd1 includes `test_nt_plg_08_1_successful_pass_through_fails`
  - R05: **PASS** (qualification scope) — no product edits; FRZ-PLG-08 **OPEN** per checklist; cmd5 clean on candidate worktree
  - CP01: **PASS** — ancestry verified for `86602507…`, `4b14219e…`; candidate SHA/tree matched in isolated checkout
  - CP02: **PASS** — commands 1–4 recorded; locators `.tmp/session/af-0003/executor-evidence.md`
  - CP03: **FAIL** — mandatory fresh-session verifier did not return scoped **PASS**
  - CP04: **NOT_RUN** until report remote verified post-publication

- Required tests/gates (executor, candidate-bound):
  1. `uv run pytest -q tests/unit/architecture/test_rw_plg08_dynamic_registration_scope.py tests/unit/architecture/test_rw_gates_not_composed_raises.py` — exit 0, **6 passed**
  2. `uv run python scripts/gates/check_not_composed_reachability.py --probe` — exit 0
  3. RuntimeError inject — exit 1
  4. AssertionError inject — exit 1
  5. `git diff --check` / `git status --porcelain --untracked-files=no` on candidate worktree — exit 0, empty

- Mandatory separate verification agent: **FAIL / NOT_REACHED (PASS criteria)** — role `independent-quality-auditor`, model `composer-2.5`, sessions `e1d6cfa3-613c-4b24-bdc5-2d481951a687` (request `4546dc45-5a8b-436f-8dcf-9ac7e012442e`) and `6660206f-93a4-43a7-9da1-246363ed5fd4` (request `71d45de3-60b3-4abf-a7e4-78febd8bd88c`); reviewed SPEC commit `f371ae4…`; candidate `44c118f` / `f53933b…`; overall **FAIL** (Shell tool rejected in verifier process; commands 1–5 NOT_RUN per protocol)

| R/CP ID | Verifier result | Actual independent command/observation | Finding |
| --- | --- | --- | --- |
| R01 | NOT_RUN | Shell blocked | No independent cmd1–2 |
| R02 | NOT_RUN | Shell blocked | No independent cmd3 |
| R03 | NOT_RUN | Shell blocked | No independent cmd4 |
| R04 | NOT_RUN | Shell blocked | No independent cmd1 |
| R05 | PARTIAL/FAIL | Checklist read FRZ-PLG-08 OPEN | Cmd5 not run by verifier |
| CP01 | FAIL/BLOCKED | HEAD mismatch in verifier cwd on retry | Candidate worktree not used by verifier |
| CP02 | NOT_RUN | — | — |
| CP03 | PASS | Distinct cursor-agent sessions | — |
| CP04 | PASS (witness) | Report unpublished at verify time | — |

- Verifier receipt provenance: `.tmp/session/af-0003/verifier-receipt.md`, `.tmp/session/af-0003/verifier-receipt-retry.md`, `.tmp/session/af-0003/cursor-agent-verifier-attempt1.json` (local-only until push of report-only commit)

- Additional formal independent review/certification: **N/A** (per SPEC; PT-Q02/FRZ promotion out of scope)

- Definition of Done:
  - R01–R05 executor evidence: **PASS**
  - Mandatory verifier scoped **PASS**: **FAIL**
  - Applicable publication gates: pending report commit + `igx_gov ticket` on outgoing range
  - COMPLETE: **NO** — verifier FAIL prevents COMPLETE

## 3. Publication
- Full product commit/tree: **N/A** (no new product commit); verified implementation ancestry on `origin/development`; candidate `44c118f` / `f53933b…`
- Report target: `development` / `coordination/arch-freeze/0003-not-composed-independent-qualification/REPORT.md` (report-only; Ref `governance/tickets/T-IGX-078-E.md`)

## 4. Remaining Work & Metrics
- Blocker: mandatory independent verifier must execute commands 1–5 on detached candidate checkout with Shell approved in `cursor-agent` (resume predicate: PASS receipt embedded, then re-publish REPORT section 2 if needed). AF-0002 residuals (Cmd3 five failures, CI bundle, verifier) preserved.
- FRZ-PLG-08: **OPEN**; no ticket closure claimed.
- Main checkout unrelated tracked edits (`memory_provider_admission.py`, `test_af_c_mem_package_c_session_durability_admission.py`) preserved; not in this task write set.
- Elapsed: executor ~25 min; operator interventions: none; tokens: UNKNOWN
- Evidence: `.tmp/session/af-0003/executor-evidence.md`, isolated worktree witnesses above
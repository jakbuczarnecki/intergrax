---
description: Cursor-only execution and publication — single eligible executor; DIRECT_DEVELOPMENT default
loading: cursor-always
---

# Cursor execution and publication

<!-- igx:active:start -->
## Sole executor

- For every authorized assignment in Cursor, the **eligible top-level agent** is the sole executor, using the Operator-selected model: implement, test, commit, and publish only within the contract. No mandatory parent, delegated product workers, factory or routine model approval. File Exchange path handoffs activate `coordination/README.md`: execute the pinned SPEC, commission its mandatory fresh read-only verifier and publish REPORT; other modes are unchanged.
- Delegated Task workers remain optional and still follow `may_commit` in `governance/agent-control-plane/role_registry.yaml`. IIAC, G6, and Operator-only acceptance stay external; the executor does not self-certify.

## Execution vs publication

- **Execution** (scope, tests, commit (ticket packages only: exactly one `Ref: governance/tickets/T-IGX-<NN>-<L>.md`; ordinary changes per core Delivery), local quality gates) is the same regardless of publication mode.
- **Publication** is selected only by the contract field `PUBLICATION_MODE` (or historical equivalent on an already-authorized integration wave). The label `CHATGPT_DIRECT_IMPLEMENTATION` names a **historical integration contract shape**; it does **not** by itself grant publication authority and is **not** an implicit substitute for `AUTHORIZED_INTEGRATION` when no remote authorization exists.
- Do not delegate publication that the executor is authorized to perform. A binding Operator-only publication decision (recorded in the task or mandate) takes precedence: prepare the exact verified candidate, then hand off only the reserved step. Never bypass hooks, force-push, or use skip variables.

## DIRECT_DEVELOPMENT (default)

- Default when the contract does not name an explicitly authorized integration route.
- Use the actual authorized checkout; for ordinary direct execution use `development`, but honor a binding plan's isolated worktree and Operator publication requirement. Implement the write set, run mandatory tests and `uv run python -m scripts.governance.igx_gov ticket`, commit (with the canonical `Ref` on ticket packages), then, only when executor publication is authorized, run **`git push origin development`** as a **standalone** shell command after a single `git fetch origin development`.
- When the shell working directory is not the development checkout, use `git -C <absolute-checkout> push origin development` (quote Windows paths that contain spaces). File Exchange report-only: use `git -C <owned-report-worktree> push origin HEAD:development` for one new matching REPORT.md directly on fetched origin/development; no product/foreign changes, all gates apply. Do not chain pushes.
- Verify the remote SHA after push. No candidate branch, draft PR, publisher preflight, integrator, or extra methodological acceptance is required unless separate governance already binds this batch to integration publication.

## AUTHORIZED_INTEGRATION

- Only for an **existing**, **explicitly authorized** integration path with a schema-1 or schema-2 record in remote `.cursor/publication/<wave>.json` on `development`.
- Use the named isolated worktree and branch; keep the synchronized development checkout read-only as the trusted publisher host. **Before edits**, run `python "<trusted-development-checkout>/scripts/cursor/igx_publish_candidate.py" --wave <wave> --preflight` from the execution worktree; proceed only on `PREFLIGHT_OK`.
- After commit and local gates, run the same publisher **without** `--preflight`. Schema-1 may create or reuse a scoped draft PR. Schema-2 continues an existing draft PR only (`integrate/` branch, mandatory `pr_number`); it never creates a PR, merges, marks ready, or implies certification. The executor never creates or edits integration authorization in the candidate checkout.
- End integration batches only after `PUBLISHED_DRAFT` reports the exact remote SHA and PR URL (or a single exact failure diagnostic). Historical `CHATGPT_DIRECT_IMPLEMENTATION` waves already under this authority keep their prior meaning; do not reinterpret them as `DIRECT_DEVELOPMENT`.

## Baseline, factory, and closeout

- Pinned baseline: use the contract SHA when named; otherwise `development`. `merge-base --is-ancestor <SHA> HEAD` must pass before edits; record HEAD.
- Software factory (`/igx-native-run-plan`, `igx_factory.py`) is voluntary tooling on explicit Operator request, never a prerequisite for normal authorized execution.
- When authorized work is complete: use the File Exchange REPORT receipt for an assigned SPEC; otherwise print `PLAN COMPLETE` and a compact report (see `igx-cursor-progress-reporting`). For `DIRECT_DEVELOPMENT`, publication completion requires verified remote SHA after guarded push by the authorized publisher; for `AUTHORIZED_INTEGRATION`, confirmed candidate publication. Preserve completed commits on failure; report the exact failing command, exit code, and error once.
- Windows: `uv` must resolve on PATH or user `.local/bin`; governance child processes must inherit that directory on `PATH`.
<!-- igx:active:end -->
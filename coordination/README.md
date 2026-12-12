# INTEGRAX SDD File Exchange

Version: 1.5. One English SPEC.md and one English REPORT.md per task are exchanged on development, never pasted between chats. The machine-checked rules live in `scripts/governance/file_exchange_contract.py`. The validator is authoritative for the checks it implements; prose rules remain binding.

## Roles
- Coordinator (Architect): designs and prioritizes tasks, publishes SPECs, reviews reports, records acceptance. See `ARCHITECT_COORDINATOR_INSTRUCTIONS.md`.
- Executor: implements, tests and publishes its own product work and REPORT.md.
- Operator: authorizes material decisions and starts sessions. Independent reviewer, certifier and integrator stay distinct roles where required.
- No role is tied to a model, provider or IDE; actual runtime permissions still apply. A SPEC grants no permission.

## Location
```text
coordination/{README,SPEC_TEMPLATE,REPORT_TEMPLATE,ARCHITECT_COORDINATOR_INSTRUCTIONS}.md
coordination/<domain>/<0001-slug>/SPEC.md, REPORT.md
```
A domain is an existing `coordination/<dir>/` directory. The task-ID prefix is derived from the domain slug: the initials of its words; a one-word slug doubles its first letter. Allocate the next unused sequence; create directories only for real tasks. Published SPECs and reports are immutable: a changed task gets a new ID naming its predecessor; other tasks' commits do not invalidate an unchanged SPEC. At most one active implementation SPEC per domain; for a campaign, roadmap, layer or module a SPEC derives from its delivery specification (`agent-env/rules/intergrax-core.md`, Delivery specifications). English only; no secrets or personal data.

Exclude `coordination/` from default indexing and unscoped search. An Executor reads only its assigned task paths and the sources they cite; a Coordinator may read its own domain directories.

## Contract version selection
The contract applying to an artifact is chosen by the trusted activation commit (`CONTRACT_1_5_ACTIVATION` in the validator): an artifact is judged under 1.5 iff the commit that introduced it descends from that commit; every other artifact is legacy 1.4.2. The `Template version:` header never selects the contract. A header claiming 1.5 on a legacy artifact, or a different version on a 1.5 artifact, is rejected.

## The 1.5 flow
1. SPEC: the Coordinator publishes one SPEC from `SPEC_TEMPLATE.md` and verifies the remote file and commit.
2. Executor: the Operator hands over the bare SPEC.md path. The Executor reads it at its publication commit on origin/development (`git log -1 --format=%H origin/development -- <path>`, then `git show <SPEC_COMMIT>:<path>`), verifies ancestry and that the file is unchanged, then works in an owned workspace. No branch switch, reset or auto-merge. If the path is unreadable or was altered, report the exact blocker. Begin immediately; no routine confirmation questions.
3. Candidate: the Executor freezes a product candidate (full SHA and tree), runs each mandatory witness on it and fixes in-scope failures. After two ineffective corrections of one cause, record owner and resume condition.
4. REPORT: a fresh-session verifier, distinct from the Executor, replays every R/CP on the same candidate; the Executor publishes REPORT.md from `REPORT_TEMPLATE.md` with the structured receipt including the verifier receipt. Executor COMPLETE is not task ACCEPTED.
5. CI: CI runs on the exact candidate SHA.
6. Acceptance: the Coordinator checks the report against the SPEC and CI, then records acceptance with `scripts/governance/file_exchange_accept.py` and in the SPEC's `Acceptance record` register row. Only then is the task ACCEPTED; `post` gates left PENDING are settled at this step.

A path-only message (optionally prefixed with `@` and an immutable SPEC_COMMIT) naming a SPEC.md is an execution assignment, an explicit unit task whose scope is that SPEC (the Executor does not look up a delivery specification; the Coordinator derives campaign SPECs from one); a bare matching REPORT.md path in a Coordinator session is a review trigger. Incidental path mentions are not triggers.

## SPEC and REPORT rules (validator-enforced)
- SPEC: the Execution Directive then headings `## 1. Identity & References`, `## 2. Objective`, `## 3. Implementation`, `## 4. Acceptance`, `## 5. Constraints & Delivery`, each exactly once, in order; header `Template version: 1.5.`
- Single-valued fields (`- Name: value`, exactly once): `Product baseline: <full SHA> / <full tree>`, `Publication mode`, `Acceptance record`, `Product write paths`, `New files` (subset of write paths; NONE allowed), `Mandatory evidence IDs`, `Mandatory gates`. A `REPORT_ONLY` SPEC requires `Product write paths` NONE. Short SHAs are rejected in the identity section. `Skills and roles` and `Authorized executor role` are optional fields; select the executor from current runtime role policy and keep real domain restrictions.
- Each R/CP row has one `Source:` and one `Expected exit: N` (not 125) or an `Oracle:`. Gates are written `name:pre|post`.
- REPORT: header `Template version: 1.5.`, headings `## 1. Identity & Result`, `## 2. Verification`, `## 3. Publication`, `## 4. ROADMAP PROGRESS & Remaining Work`; one `- Status:` of COMPLETE, PARTIAL (some outcome delivered, acceptance incomplete), BLOCKED (unmet prerequisite) or FAILED (required execution or verification failed); one JSON receipt after `<!-- FILE_EXCHANGE_RECEIPT -->` with full `spec_commit`, `candidate`, `tree`, `executor_session`, `witnesses` and `gates`.
- Witnesses: PASS and FAIL carry an integer exit code; PASS needs concrete command, observed result and evidence, and its exit equals the declared `Expected exit`. Exit 125 is a rejected checkout and invalid as a PASS witness. NOT_RUN, PENDING and BLOCKED may omit the exit code. COMPLETE needs every witness PASS and every `pre` gate PASS; `post` gates may be PASS or PENDING; a gate PASS needs evidence.
- Verifier (mandatory for COMPLETE): the receipt carries a `verifier` object with a `session_id` distinct from `executor_session`, a `request_id`, the same `spec_commit`, `candidate` and `tree`, verdict PASS and PASS replay witnesses for every R/CP under the same exit rules. Record superseded verdicts without erasing failures. Formal G6/IIAC/FRZ review is separate and only required when the SPEC says so.
- A passing validator is consistency evidence only. It does not prove a command ran or replace review.

## Publication modes
Every SPEC states exactly one `Publication mode`:
- `REPORT_ONLY`: no product change; the candidate is the baseline and write paths are NONE.
- `DIRECT_DEVELOPMENT`: authorized product commits published directly to development through the guarded route.
- `AUTHORIZED_INTEGRATION`: product changes published through an authorized integration route (for example a PR).

The mode is a declaration, not authority: the Operator's order, approved plan and role registry decide what may be published. The mode never overrides a binding rule.

## Evidence and environment
- Check the exact authorized checkout, a usable task-local environment and a publication route before editing or expensive tests. One task, one writer; never use another writer's checkout.
- Use the locked environment. If absent in an owned worktree, provision once with `uv sync --frozen --offline --extra dev-ci`; keep `UV_PROJECT_ENVIRONMENT` unset or the worktree's own `.venv` and `PYTHONPATH` unset, and run the environment-conformance check. No global install, shared-venv mutation, lock edit or network resolution. Record a real dependency blocker.
- Bind each R/CP result to the tested full SHA and tree, real command, actual output and exit code. An existing test or a self-reported claim is not a witness. A newer tip or different tree is not the candidate. Reproduce a defect before fixing it where applicable.
- Candidate lineage: for implementation the candidate descends from the baseline and contains the task's non-empty product commits, changing only `Product write paths`; keep those commits separate from concurrent development work. A changed candidate invalidates earlier witnesses and verifier receipt.
- Candidate identity helper: `scripts/governance/check_file_exchange.py` (`candidate` and `run` commands check SHA, tree and tracked cleanliness before and after; exit 125 is an identity or launch failure).

## Authority and publication
The protocol governs transport, not product authorization. Functional scope and digest, role, publication route and gates are separate checks. A closed PR does not authorize a replacement PR or direct push.

The Architect publishes only its assigned coordination documents; the Executor publishes only its own REPORT.md plus separately authorized product work; an assigned Coordinator may push exactly one new SPEC in its domain. Keep product commits and reports separate. Report-only transport uses an owned clean worktree based on freshly fetched origin/development and commits exactly one new matching REPORT.md; if it is behind, copy that file into a new worktree rather than rebasing or stashing foreign work. Use the guarded publication route with canonical hooks and fast-forward only; verify the remote afterwards. Never reset, force push, bypass hooks or alter trust. If no eligible route exists, keep the local report and return `REPORT NOT PUBLISHED` with the blocker. Do not publish failed or unapproved product commits with a report. The report's own SHA is verified after publication, not embedded.

A SPEC or REPORT PR that changes exactly one `coordination/**/SPEC.md` or `REPORT.md` may be squash-merged by an agent through `igx_gov merge` (T-IGX-145-A, D-4) once the File Exchange check is green on its exact head and the role matches: a SPEC PR body names `Architect session: <merging session>`; a REPORT is merged by its `executor_session`, never by its verifier. The merge is transport only and implies no acceptance verdict. A squash commit is first-parent, so it resolves as P below.

## Acceptance reconciler rules (`file_exchange_accept.py`)

- **P** is the REPORT publication commit on the target, resolved with `--first-parent`. A merge-merged PR therefore
  resolves to the merge commit that carries the "File Exchange" push run, not to a PR-branch commit.
- **E** (the CI evidence set) is the candidate plus every commit on `candidate..P` that touches no protected product
  path. The protected set is `Product write paths` plus the optional single-valued SPEC field
  `- Verified product paths: <comma list>` (repo-relative; a trailing `/` is a directory prefix; no `.`, `..`,
  absolute, `*` or empty entry). Without that field, the candidate's own product diff against the `Product baseline`
  is added. If the protected set is empty, only `coordination/`-only commits qualify (no widening). Renames are
  compared with `--no-renames`. A foreign change to a protected path keeps
  `PRODUCT_CHANGED_BETWEEN_CANDIDATE_AND_REPORT`; a malformed field is invalid input (exit 1).
- The CI-defining paths `tests/`, `.github/`, `pyproject.toml`, `uv.lock`, any `conftest.py` and the script trees the
  Regression gate runs (`scripts/` subtrees `ci`, `docs`, `gates`, `governance`, `maintenance`, `qualification`, `release`)
  are always protected (when the protected set is non-empty). Entries containing `./` or `//` or ending in `/.` are
  rejected; an entry without a trailing slash also covers everything below it. A missing `Product baseline`
  commit is invalid input.
- A failed, pending or cancelled latest Regression gate run on the candidate or on a coordination-only commit since it
  (same product tree) is never hidden by a newer green run on a foreign evidence commit.
- Unchanged: the candidate must be an ancestor of P; only `push` runs count unless `--allow-dispatch`; the
  "File Exchange" push run must exist on P; Regression gate runs count on E.
- Regression gate push runs use one concurrency group per commit, so a newer push to `development` no longer cancels
  or replaces the run on an evidence commit.

## Legacy 1.4.2 artifacts
Artifacts introduced before the activation commit keep their published protocol and are validated as legacy. The full 1.4.2 documents are at commit 7e422dd3974b7879dced381a7f72f488d40a2bf1 (`git show 7e422dd39:coordination/README.md`). Their rules remain as originally published: Template version 1.4.2 in the legacy templates; a mandatory separate read-only verifier in a fresh session (v1.3 and later) whose original receipt is embedded in REPORT.md; a COMPLETE receipt checked by `scripts/governance/check_file_exchange.py`; gates written without a phase. Never silently convert a legacy artifact to 1.5; a changed task gets a new ID.

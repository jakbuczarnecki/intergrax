# InterGRAX Delivery DevOS documentation hub

Delivery Quality / DevOS (DCP) layers:

| Doc | Purpose |
|-----|---------|
| [DEVELOPER-QUALITY-PROCESS.md](./DEVELOPER-QUALITY-PROCESS.md) | Local quality ticket, hooks, profiles |
| [AGENT-ARCHITECTURE.md](./AGENT-ARCHITECTURE.md) | Roles, skills, control plane |
| [PARALLEL-EXECUTION.md](./PARALLEL-EXECUTION.md) | Worktrees + subagents (no PostgreSQL) |
| [CI-TIER-MAP.md](./CI-TIER-MAP.md) | DevOS tiers ↔ InterGRAX CI |
| [INDEPENDENT-REVIEW-HANDOFF.md](./INDEPENDENT-REVIEW-HANDOFF.md) | G6 handoff |
| [EVIDENCE-AND-CERTIFICATION.md](./EVIDENCE-AND-CERTIFICATION.md) | SHA ladder, manifest flags |
| [OPERATIONS-AND-RECOVERY.md](./OPERATIONS-AND-RECOVERY.md) | Locks, bypass, recovery |
| [TOKEN_ECONOMY.md](./TOKEN_ECONOMY.md) | Claude Code token economy: analyser, monitor, advisory hooks, launcher profiles (runtime-specific) |
| [CURSOR_SOFTWARE_FACTORY.md](./CURSOR_SOFTWARE_FACTORY.md) | Cursor autonomous software factory runbook |
| [DCP closure backlog](../../../../governance/DCP-CLOSURE-BACKLOG.md) | W1–W8 closure program, agent protocol |

SSOT paths:

- Policy: `governance/GOVERNANCE-MANIFEST.yaml`, `governance/policy-registry.yaml`, `governance/DCP-CLOSURE-BACKLOG.md`
- Tickets: `governance/tickets/`
- Agent control plane: `governance/agent-control-plane/`
- CLI: `uv run python -m scripts.governance.igx_gov`
- Skills: **11** `igx-devos-*` entries in `skill_routing_registry.yaml` (parity with `agent-env/skills/`; reference DevOS skill count is higher — GitHub Issues and other packs intentionally omitted)
- `igx_gov sync-adapters` — Cursor-only; runs `generate_control_plane_matrix.py` (see manifest GOV-02 note)

## Simplified DevOS delivery (default)

Product-first, batch-first delivery is the default for authorized roadmap work: one coherent functional package per ticket, plan and PR, with mandatory gates and guarded publication unchanged. The ticket is the minimal record of scope, authorization and traceability, not a deliverable; a roadmap supplies the goal and layer A decides the execution (`governance/POLICY-HIERARCHY.md`). It is separate from optional IGX-SDD below and does not add FSC/EXC/EVC/RCC/Delta/DMC unless `DELIVERY_METHOD: IGX-SDD v0.2` is present. Cursor execution and publication modes are defined in `agent-env/rules/igx-cursor-direct-execution.md`.

Mandate model (T-IGX-177-A, default for routine product packages): a package inside an Operator mandate (`governance/mandates/`, see its README) merges through `igx_gov merge` with a minimal ticket (`Mandate:`, `Implementer session:`, lifecycle, write set, review) and no approval block, delegate session or pre-published plan; new tickets without a mandate are Operator-merged.

## Guarded agent merge (T-IGX-145-A, T-IGX-152-A)

Agents merge into `development` only through `uv run python -m scripts.governance.igx_gov merge --pr <n> --expect-sha <pushed sha> --session <own local_ id>` (`pr-ready` marks a draft ready under the same checks). It merges with `--match-head-commit` only when the ticket is approved (a delegation record must be an ancestor of `origin/development` and name the ticket), the head equals the pushed SHA, required checks are green on it (`governance-fast` is informational for `development`, T-IGX-157-A: it still runs on every PR but never blocks the merge and stays required for `main` by its own ruleset; if it is required again in the policy, a red one passes only through a live `expected_red` entry that equals the head JUnit failures), an independent review PASS from another session is recorded in the ticket, the merging session is neither implementer nor reviewer, the PR is mergeable, not a draft and may be behind the fetched `origin/development` tip (conflicts block), and every changed path is in `agent_mergeable` and in no `never_agent_mergeable` entry of `governance/merge_policy/protected_paths.yaml` (default deny; paths compared case-insensitively over the PR files plus `git diff origin/development...<head>`; other PRs stay Operator-merged, exit 3), and no other ticket's approval or review fields change. Tickets named in `AF_EXECUTION_AUTHORIZATION_RECORD.md` get a merge commit, others a squash; the merge commit is verified afterwards (parents, and tree equal to the clean merge of base and head). The policy is read from the fetched `origin/development`; the guard and the bash hook refuse when the merge-control files differ from it. `gh pr merge`, pushes to `development` and `gh api` writes stay denied outside the guard. All of these are local, process-attested controls; the server enforces only the ruleset.

Delegation record form (T-IGX-152-A): a delegate approval (`Delegation: <path>@<sha40>`) is valid only when the record lives under `docs/project/maintainers/qualification/` and names the ticket by its exact full ID, either on an `Authorized:` line that holds nothing but exact IDs (comma or space separated) or as the first cell of a table row under a heading that is exactly `## Annex A` (or `## Authorized tickets`) with no negation or condition word in the row.
Ranges (`T-IGX-123-A..C`), wildcards (`T-IGX-123-*`), prose mentions, fenced code and HTML comments never authorize; any other record or path exits 3.
Existing range or wildcard approvals therefore need an Operator merge or a new record that lists the exact ID.

## Roadmap neutrality standard

Roadmaps carry product scope, requirements, dependencies, acceptance criteria and quality targets only. Procedure lives in the canonical sources (`agent-env/`, `governance/agent-control-plane/`, `governance/merge_policy/`); authority lives in authorization records and ticket approvals. A roadmap that states a procedure or grants authority is corrected, not followed (see `governance/POLICY-HIERARCHY.md`, Policy source classes).

Lessons: #925 was merged at 11:55 although its first independent audit (T-IGX-147-A, 3d59d58ef, recorded via #935 at 11:24) had returned FAIL; the re-audit PASS at 13972905f (798c32b1d, #940, 12:02) came only after the merge. The audit of #924 (T-IGX-146-A, #937) returned FAIL; #927 was merged with an unsigned amendment (A2) and a stale approval digest. Hence: no merge without a review PASS at the head and a current approval digest at the head; governance surfaces stay Operator-merged.

## IGX-SDD v0.2 — native delivery pilot
The optional Spec-Driven Delivery methodology is implemented as an extension of the existing [ticket-driven work skill](../../../../agent-env/skills/igx-devos-ticket-driven-work/SKILL.md). That skill is the sole normative methodology source.
It is active only when the Operator's own authorization for the task (an Operator message or an Operator-approved authorization record) sets `DELIVERY_METHOD: IGX-SDD v0.2`; the marker in roadmap, ticket or plan text alone does not activate it. The architect provides the feature specification and execution contract; the executor returns requirement-level evidence and delivery measurements; the architect or authorized reviewer reconciles acceptance and remaining scope.
Cursor, Claude Code and Codex use their existing ticket-driven work adapters. Reload the current project instructions in a new session after synchronizing the repository; harness-specific plugin/setup prerequisites and execution authority remain unchanged.
Tasks without Operator-authorized IGX-SDD activation continue using the existing DevOS workflow. The candidate engine supports digest-bound executable contracts with domain-native IDs; see the canonical skill for the schema, source navigation and start procedure. A legacy plan without approved bindings is not automatically enrolled. IGX-SDD creates no authorization, mandatory gate exemption or certification. Host integration, durable telemetry and performance benefit remain subject to qualification. Live SDD rollout requires GO. OD-SDD-CONTROLLED-FALLBACK-01, OD-DEVOS-DELIVERY-SIMPLIFICATION-01, and OD-DEVOS-DELIVERY-RESUME-01 in T-IGX-099-A govern the scoped direct delivery profile. Resume-01 lifts only the R02/R03-only pause on the four named roadmaps; historical pilot and simplification records remain on file. Simplification removes additional SDD contract/reporting obligations, not existing controls. See the canonical skill for the procedure.
Certification flags in the manifest remain **false** until external G6 audit.


## Cursor publication modes

| Mode | Mechanism | Terminal states |
|------|-----------|-------------------|
| `DIRECT_DEVELOPMENT` | `git push origin development` from branch `development`; Cursor pre-push uses `scripts/hooks/cursor_development_push.py` and mandatory governance gates | push succeeds after gates, or hook diagnostic |
| `AUTHORIZED_INTEGRATION` | `scripts/cursor/igx_publish_candidate.py` with remote `.cursor/publication/<wave>.json` on `development` | `PREFLIGHT_OK` / `PREFLIGHT_FAILED`; `PUBLISHED_DRAFT` / `PUBLICATION_FAILED` |

Schema **1** (`CHATGPT_DIRECT_IMPLEMENTATION`) creates or reuses a scoped draft PR. Schema **2** (`AUTHORIZED_INTEGRATION`) continues an existing draft PR (`integrate/` branch, mandatory `pr_number`); it never creates a PR, merges, or implies certification. Run publisher `--preflight` before implementation. Windows: `uv` must resolve on PATH or user `.local/bin`, and child gate processes inherit that directory on `PATH`.

# Cursor - token-efficient setup (F2–F7)

**Goal:** minimize always-on and accidental bulk doc loads without losing audit quality.

> **Shared environment:** rule and skill sources live in [`agent-env/`](../../../../agent-env/README.md); `.cursor/rules/*.mdc` and `.cursor/skills/` are generated adapters (`sync_agent_env.py`). `.cursorignore` / `.cursorindexingignore` stay at the repo root (Cursor-only).

---

## F2 - AGENTS.md stub

Sizes are bytes, measured the way `check_cursor_token_setup.py` measures them (UTF-8 bytes of the `.mdc` body after the frontmatter; file size otherwise). The checker enforces bytes and lines, not tokens; as a rough guide divide by 4.

| File | Auto-loaded | Bytes |
|------|-------------|-------|
| `AGENTS.md` (root stub, 31 lines; CI max 45) | Yes (Cursor) | 2,248 |
| `.cursor/rules/intergrax-core.mdc` (extract of `agent-env/rules/intergrax-core.md`) | Yes (`loading: always` → `alwaysApply: true`, text inlined) | 5,199 |
| `.cursor/rules/intergrax-english-only-commits.mdc` (full body) | Yes (`loading: always` → `alwaysApply: true`) | 579 |
| `agent-env/rules/intergrax-hep-step.md` | Retired (tombstone, no adapter) | 907 |
| `agent-env/rules/intergrax-iteration.md` | On demand / `@` | 1,964 |
| `docs/project/technical/guides/AGENT_INSTRUCTIONS.md` | No - `@` on demand | 19,297 |

**Always-on rules are exactly `intergrax-core` and `intergrax-english-only-commits`.** `intergrax-token-budget.md` is a retired tombstone (`loading: retired`, no adapter); its I1/O1 content lives in `intergrax-core.md` § Token use. Cursor does not expand `@` inside a rule body, so `sync_agent_env.py` inlines the `igx:active` blocks of core (and the whole short English-only rule) into the `.mdc` files; the two bodies together are 5,778 bytes against the 6,144-byte cap. All other rules and full guides load on explicit `@` or operator request - see root `AGENTS.md` § Rule loading.

**Do not delete** root `AGENTS.md` via Cursor Settings trash icon.

---

## CI hotfix mode

| Rule | When |
|------|------|
| [`agent-env/rules/intergrax-ci-hotfix.md`](../../../../agent-env/rules/intergrax-ci-hotfix.md) | Failing CI/test/checker - **new chat**; no `AGENT_INSTRUCTIONS.md`, no arch/plan |

Allowed verification: failing GitHub command, exact test file, or `scripts/ci/run_ci_smoke_pytest.py`.

---

## F3 - Session protocol

```text
ONE DOMAIN = ONE NEW CHAT
CI HOTFIX = NEW CHAT
```

No Background Agents for layer audits unless operator opts in. Typed `igx-*` subagents are the delegation path (`general-purpose` is denied).

Bootstraps encode `SESSION:` + `READ_BUDGET:` + `OUTPUT_BUDGET:` on lines 1–3.

HEP implement steps: [`docs/project/maintainers/bootstrap/hep_step.txt`](../../maintainers/bootstrap/hep_step.txt) - edit `STEP=` / `SCOPE=` per C13–C16. Bootstrap lines 1–3 require `@intergrax-hep-step.md` + mandatory preflight before read/edit. **Also `@`:** [`agent-env/rules/intergrax-hep-step.md`](../../../../agent-env/rules/intergrax-hep-step.md).  *(EXEC-CONTRACT-SIMPLIFY: `intergrax-hep-step` is retired; the bootstrap file is historical.)*

---

## I1 - Input token budget (always-on)

| Always-on | Bytes |
|-----------|-------|
| I1/O1 + mandatory preflight: `intergrax-core` § Token use (whole section, I1 and O1 together) | 405 |

**Mandatory preflight** (before any implementation step): state read scope, edit scope, tests. Reading beyond the listed scope: take the minimum needed (max 3 files), note why and continue. Editing outside the edit scope is a scope change: `ESCALATION: <type>` (one batched message). Do not load `AGENT_INSTRUCTIONS.md`, `intergrax-iteration.md`, full hubs, `docs/audit_results/AUDIT_PROTOCOL.md`, or domain guides unless explicitly requested.

**Default:** `offset`/`limit` or `grep` before full file; max 2 plan files on docs-only steps; no parallel full hub reads; no `general-purpose` subagent (denied; Claude Code `permissions.deny`, Cursor `subagentStart` hook); delegate only to the typed `igx-*` subagents when a step warrants it.

**Expand context** (full hub, >3 files): take the minimum needed and note why; a scope change to edits is an `ESCALATION:`. Typed `igx-*` subagents are the delegation path (`/igx-autonomy`).

Domain read scope (when load is allowed): arch/plan hub read-scope blocks + one satellite - see `intergrax-iteration.md` (on demand only).

---

## O1 - Terse operator replies (output token budget)

| Always-on | Bytes |
|-----------|-------|
| O1 lines in `intergrax-core` § Token use (inside the 405 bytes above) | see I1 |
| Full 12-point template | `AGENT_INSTRUCTIONS.md` § Operator communication - **not** auto-loaded |

**Default:** terse (≤12 lines) - outcome, paths, tests, blockers. **No** diff recap or doc restatement.

**Expand only when:** operator says `pełny raport` / `full report` / `iteration summary`, or milestone / closeout / journal.

**Minimal:** `krótko` / `terse` → ≤6 lines.

---

## HEP step execution (on demand)

| Rule | When |
|------|------|
| [`agent-env/rules/intergrax-hep-step.md`](../../../../agent-env/rules/intergrax-hep-step.md) | Retired (EXEC-CONTRACT-SIMPLIFY); kept as a tombstone |

Operator instruction + listed files = source of truth. No repo search, no full docs, no full test suite unless listed. Token usage in final report: only if Cursor provides it - no guesses.

---

## F4 - Architecture hub + `docs/project/architecture/satellites` satellites

Split domains: all 22 architecture hubs (F4-C wave 2 complete).

Satellites are in `.cursorignore` - load with explicit `Read` or `@` when read-scope or audit cites extended §.

```bash
uv run python scripts/docs/split_domain_architecture.py [DOMAIN ...]
uv run python scripts/maintenance/check_arch_hub_size.py
uv run python scripts/docs/verify_arch_split_content.py
uv run python scripts/docs/generate_architecture_read_scopes.py
```

---

## G1 - Plan hub splits

Split domains: all token-heavy plan hubs (G1-D wave 2 complete).

Satellites (`docs/project/maintainers/plans/satellites`) are in `.cursorignore` - same explicit-load rule as F4.

```bash
uv run python scripts/docs/split_domain_plan.py [DOMAIN ...]
uv run python scripts/maintenance/check_plan_hub_size.py
uv run python scripts/docs/generate_plan_read_scopes.py
```

Plan hubs include **Cursor read scope (token budget)** blocks (~150 tok) - read §6 / open queues only; same explicit-load rule as F4 arch read-scopes.

---

## H2 - Bulky docs in `.cursorignore`

Explicit `@` / `Read` only (reduces accidental index/search noise):

**Platform audit (canonical):**

- `docs/audit_results/AUDIT_PROTOCOL.md` - load only when operator requests a platform audit
- `docs/audit_results/AUDIT_REMEDIATION_PROTOCOL.md` - load only when remediating accepted findings
- `docs/audit_results/` campaign directories - load only when operator cites a campaign path

**Coordination SDD exchange:**

- `coordination/` — task `SPEC.md` / `REPORT.md` trees; no repo search; explicit `@` / `Read` on the cited task path only (`coordination/README.md` for protocol)

**Satellite directories (F4 / G1 / multi-layer features):**

- `docs/project/architecture/satellites`
- `docs/project/maintainers/plans/satellites`
- `docs/project/capabilities/architecture/satellites`
- `docs/project/capabilities/plan/satellites`

**Bulky guides:**

- `docs/project/technical/guides/AGENT_CREATION_GUIDE.md`
- `docs/project/technical/guides/APPLICATION_CREATION_GUIDE.md`
- `docs/project/technical/guides/IDEAL_HARNESS_AI_ARCHITECTURE.md`
- `docs/audit_results/AUDIT_PROTOCOL.md`
- `docs/audit_results/AUDIT_REMEDIATION_PROTOCOL.md`
- `docs/project/technical/guides/SYSTEM_INVARIANTS.md` - grep `SYS-INV-*` IDs when cited; `@` full file only when cited
- `docs/project/technical/guides/MATURITY_TAXONOMY.md`
- `docs/project/technical/guides/INTERGRAX_DEVELOPMENT_STRATEGY.md`
- `docs/project/architecture/intergrax_runtime_architecture.md` - domain pair index; use bootstrap domain list or `@` when needed
- `docs/project/maintainers/plans/AUDIT_IDEAL_2026.md`

---

## H3 - Platform audit protocol

Follow [`docs/audit_results/AUDIT_PROTOCOL.md`](../../../audit_results/AUDIT_PROTOCOL.md) for adversarial layer audits. Persist results under `docs/audit_results/YYYY-MM-DD/` per campaign model in [`docs/audit_results/README.md`](../../../audit_results/README.md).

---

## E2 - Architecture read scopes (all domains)

```bash
uv run python scripts/docs/generate_architecture_read_scopes.py
```

---

## G1-E2 - Plan read scopes (all domains)

```bash
uv run python scripts/docs/generate_plan_read_scopes.py
```

Plan hub read-scope blocks mirror architecture E2 - §6 / open P0/P1 queues only; at most one `plan/satellites` satellite per session.

---

## F5-B - Symbol index

[`docs/project/technical/guides/SYMBOL_INDEX.md`](SYMBOL_INDEX.md) - grep before repo-wide semantic search.

```bash
uv run python scripts/docs/generate_symbol_index.py
```

---

## Token setup CI

```bash
uv run python scripts/ci/check_cursor_token_setup.py
```

`check_cursor_token_setup.py` validates the always-on set (core + English-only), that each always-on `.mdc` inlines its text (no `@agent-env` pointer, required phrases, <= 6 KB), the retired token-budget tombstone, AGENTS stub split, bootstrap read budgets, plan read-scope blocks, and rejects broad Cursor access wording in control prompts. It runs in unit CI through `tests/unit/governance/test_agent_env_sync.py`; it is not wired into `doctor` or a workflow.

---

## Cursor hooks and parity limits

- **`.cursor/hooks.json`** registers four events. `subagentStart` (matcher `^(generalPurpose|general-purpose|GeneralPurpose)$`, `failClosed: true`) runs `scripts/hooks/igx_subagent_guard.py`, which denies the generic aliases and allows `explore` and the typed `igx-*` roles. `beforeShellExecution` (matcher on `git`/`gh`/`curl`, `failClosed: true`) runs `scripts/hooks/igx_cursor_integration_guard.py`: guarded push, no force push, no destructive git, no `git worktree add` outside the allowed layout, no direct `gh` remote mutations. `stop` and `beforeSubmitPrompt` run `scripts/hooks/igx_sdd_cursor_stop.cmd` (`--prompt` for the prompt event), a narrow IGX-SDD adapter that does nothing when no SDD session is active (`loop_limit: 5` on `stop`).
- Claude Code only (registered in `.claude/settings.json`, not in Cursor): the plan stop guard `scripts/hooks/igx_stop_guard.py` continues only when a plan is active, `status` is not `error` / `aborted`, a non-empty last assistant message is visible and it does not start with `ESCALATION:`.
- Claude Code only: `scripts/hooks/igx_bash_guard.py` also checks `Get-Content` / `gc` / `type` inside `powershell` / `pwsh` `-Command` strings (files over 80 KiB).
- `IGX_HOOKS=off` disables every igx guard, including in Cursor (`subagentStart` then answers `allow`). After a sync restart the session; hook calls appear in the Hooks output.
- Whether the Cursor `stop` and `subagentStart` hooks fire in a given Cursor version is `NOT_VERIFIED` until a probe records it - see [`AGENT_AUTONOMY.md`](AGENT_AUTONOMY.md) and [`AGENT_TOKEN_ECONOMY.md`](AGENT_TOKEN_ECONOMY.md).

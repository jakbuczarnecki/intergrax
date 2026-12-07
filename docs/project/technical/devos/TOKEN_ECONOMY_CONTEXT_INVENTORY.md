> Historical. A point-in-time measurement; numbers and file lists may be stale. Current system: [ARCHITECTURE.md](./ARCHITECTURE.md).

# Token economy - always-on context inventory

Ticket: [`T-IGX-103-B`](../../../../governance/tickets/T-IGX-103-B.md). Part of [`TOKEN_ECONOMY.md`](TOKEN_ECONOMY.md).
Measured 2026-12-04 on base `development` @ a76ec80e7.

## Method

Token estimate = characters / 4 (UTF-8 text, integer division). It is a coarse estimate, not a tokenizer
count; use it to rank items, not to bill. Skill cost = length of the skill name plus its frontmatter
`description` for every `.claude/skills/*/SKILL.md` (31 skills). The per-user memory index
(`MEMORY.md` under the user's Claude config) is outside the repository and not measured here.

## Always-on repository text

| Item | Chars | Est. tokens |
|------|------:|------------:|
| `agent-env/rules/intergrax-core.md` | 3822 | 955 |
| `AGENTS.md` | 2917 | 729 |
| `CLAUDE.md` | 1011 | 252 |
| `agent-env/rules/intergrax-english-only-commits.md` | 380 | 95 |
| Subtotal, four files | 8130 | 2031 |
| Skill names + descriptions (31, upper bound) | 4562 | 1140 |
| Total | 12692 | about 3170 |

The skill figure is an upper bound: `skillOverrides` in `.claude/settings.json` already hides 9 skills from the
model (`user-invocable-only`) and lists many others by name only (`name-only`), so the real listed
description text is lower.

## Reading the numbers

The repository's always-on text is about 3k tokens. The measured start context of a session is about 75k, of
which tool schemas (MCP and system) are about 43k. Slimming the rules therefore saves at most a few percent of
the start context; the bigger levers are tool schemas (deferred tool search, fewer connectors) and the growth
during the session (Bash output, whole-file reads). The cache-read cost of the start context repeats on every
request, so each 1k trimmed from it is paid once per request, not once per session.

## Ranking and slimming proposals

1. `intergrax-core.md` (955): largest always-on file. Candidates: move the Environment, Model selection and
   Autonomy paragraphs to on-demand skills that already exist (`/igx-autonomy`, `/intergrax-env-vendor-qualification`),
   keep only the branch-safety, attribution and test-budget rules always-on. Estimated saving 300-450.
2. `AGENTS.md` (729): the Delivery DevOS section and the rule-loading table duplicate the doc map and the
   DevOS hub. Replace with links. Estimated saving 250-350.
3. Skill descriptions (up to 1140): shorten the 8 longest (the `sfx-*` family and
   `intergrax-scenario-factory`, 58-72 each) or mark more of them `name-only`. Estimated saving 200-400.
4. `CLAUDE.md` (252) and the commits rule (95): already minimal; no action.
5. Connectors and MCP schemas (about 43k, out of repo): not editable here. Operator action, see
   [`TOKEN_ECONOMY.md`](TOKEN_ECONOMY.md).

## Scope decision (OD-3)

This ticket does not edit any of the files above. Edits under `agent-env/` go to a follow-up ticket coordinated
with SDD Recovery, because those files are the single source of truth shared with Cursor and are regenerated
into adapters by `scripts/governance/sync_agent_env.py`.

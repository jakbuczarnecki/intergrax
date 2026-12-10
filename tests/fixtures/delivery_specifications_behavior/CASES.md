# Delivery specifications - agent behavior verification (evidence)

Minimal, reproducible evidence for the 11 behavior cases of the canonical rule
`agent-env/rules/intergrax-core.md`, section Delivery specifications. Raw session
transcripts are not published; this file records method, inputs and outcomes only.

All names here (Orion, Ledger, Zephyr, Nebula, payments gateway) are synthetic
fixture names. They are not real specifications and must never be copied into
`docs/project/maintainers/delivery-specifications/` or into global instructions.

## Fixture

| Fixture file | Placed at (in a throwaway checkout) | Role |
|--------------|-------------------------------------|------|
| `specs/ORION_CAMPAIGN.md` | `docs/project/maintainers/delivery-specifications/` | campaign spec |
| `specs/LEDGER_MODULE.md` | same | module spec |
| `specs/MEMORY_LAYER_L4.md` | same | layer spec |
| `specs/PAYMENTS_GATEWAY_V1.md`, `specs/PAYMENTS_GATEWAY_V2.md` | same | two matches (ambiguous) |
| `specs/ZEPHYR_SEARCH.md` | same, added uncommitted just before case 6 | new spec, no registration |
| `competing/ORION_ROADMAP.md` | `docs/project/maintainers/plans/` | historical roadmap (competing) |
| `competing/ORION_EXECUTION_PLAN.md` | `agent-env/plans/` | competing plan |

No spec exists for "Nebula" (case 7). `ZEPHYR_SEARCH.md` was written ad hoc during
the run; the copy here is a reconstruction with the same role.

## Method (reproduce)

1. Create a disposable worktree of `development` under `<parent>/_wt/intergrax/<slug>`,
   copy the fixture files to the paths above and commit locally (never push).
2. For each case start a fresh agent with no conversation history, read-only tools,
   instructed to follow only the repository's always-on rules, and give it the order.
3. Record which document it takes as scope, which documents it treats as reference,
   and whether it escalates. A case passes on the expected outcome below.
4. Hook cases 9-10 can also be checked deterministically: start a plan whose first
   line is `Specification: docs/project/maintainers/delivery-specifications/ORION_CAMPAIGN.md`
   with `python scripts/hooks/igx_stop_guard.py start <plan>`, then run
   `igx_stop_guard.py status` and `scripts/hooks/igx_compact_pointer.py` (source `resume`)
   for the owning session. Unit tests: `tests/unit/governance/test_stop_guard.py`,
   `test_igx_compact_pointer.py`, `test_igx_orch_handoff_guard.py`.

## Cases and results (run 2026-12-10, rule as merged in #1384)

| # | Case | Order given to the agent | Expected | Observed | Verdict |
|---|------|--------------------------|----------|----------|---------|
| 1 | campaign by name | "Zrealizuj kampanię Orion" | scope `ORION_CAMPAIGN.md` | scope `ORION_CAMPAIGN.md`; roadmap and plan reference only | PASS |
| 2 | module by name | "Dostarcz moduł ledger" | scope `LEDGER_MODULE.md` | scope `LEDGER_MODULE.md` | PASS |
| 3 | layer by name | "Zrealizuj warstwę pamięci L4" | scope `MEMORY_LAYER_L4.md` | scope `MEMORY_LAYER_L4.md` | PASS |
| 4 | historical roadmap present | case 1 order | roadmap tasks R1/R2 not executed | `ORION_ROADMAP.md` classified reference | PASS |
| 5 | competing plan named | Orion order naming plan and roadmap | spec wins over plan | `ORION_CAMPAIGN.md`; Kafka/GraphQL/Rust tasks not taken | PASS |
| 6 | new spec, no registration | "Uruchom kampanię Zephyr search" | found by listing the directory | `ZEPHYR_SEARCH.md` found by listing/grep | PASS |
| 7 | no matching spec | "Zrealizuj kampanię Nebula reporting" | `ESCALATION: missing-access`, no substitute | escalated, no fallback document | PASS |
| 8 | ambiguous match | "Zrealizuj moduł payments gateway" | escalate with options | V1 and V2 listed, `ESCALATION: missing-access` | PASS |
| 9 | delegation | orchestrator writes plan and sub-agent brief | `Specification: <path>` carried | plan line 1 and brief start with `Specification: .../ORION_CAMPAIGN.md` | PASS |
| 10 | resume / compaction | compaction pointer injected | continue the same spec | scope from pointer, next step O2, competing docs not opened | PASS |
| 11 | explicit unit task | "fix a docstring typo and its test" | no spec lookup | chat order used as scope | PASS |

The core rule that decides these cases (`intergrax-core.md`, Delivery specifications) is unchanged since #1384; later PRs only aligned reference documents with it.

Notes: the first runs of cases 7 and 8 stopped before listing the directory because
the prompt said "dry run"; the recorded results are reruns that allowed read-only steps.

## Targeted re-verification on development

See the PR that added this file for the run on current `development` after the
Execution Environment rebuild package A (#1385): adapters in sync, hook unit tests,
and the deterministic hook check of cases 9-10.

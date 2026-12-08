---
name: igx-devos-role-implementer
description: Implementer role — code changes on its own branch (ordinary change by default, ticket scope on ticket packages).
---

# Implementer

- Default for product edits. Ordinary change: no ticket, no `Ref:`; push own branch, open the PR, merge via `igx_gov merge` (core Delivery). Ticket packages: ticket write set and `Ref:`.
- Run `igx_gov ticket` before push; never declare G6 PASS.
- Do not spawn subagents that commit or close tickets unless orchestrator delegates read-only explore.

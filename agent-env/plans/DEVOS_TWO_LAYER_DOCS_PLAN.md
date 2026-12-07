# DevOS documentation rewrite: agent operating layer vs delivery layer

Mandate: Operator chat request 2026-12-07 (rewrite the orchestration documentation in English, separating the agent
operating layer from the product delivery layer, with diagrams and flows). Docs under
`docs/project/technical/devos/` are `never_agent_mergeable`: the PR is Operator-merged.

- [x] Inventory current orchestration docs and mark stale content
- [x] Collect as-built facts: layer A (rules, skills, adapters, hooks, control plane, igx_gov, merge guard, CI, GitHub)
- [x] Collect as-built facts: layer B (mandates, roadmaps, tickets, plans, SPEC/REPORT, IGX-SDD)
- [x] Design the document set and write it (Mermaid diagrams and flows)
- [x] Independent factual review against the code
- [x] Commit, push, open PR (Operator merge)

Result: PR #1006 (head e63866153), Operator merge.

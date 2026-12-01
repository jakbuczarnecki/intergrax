# INTEGRAX SDD File Exchange

Version: 1.2 — two-task pilot. Existing tasks retain their published protocol revision.

## Purpose and roles
Exchange one English SPEC.md and one English REPORT.md per task on development, without copying their contents between chats. The Architect/Coordinator designs and prioritizes work, publishes specifications and reviews actual evidence. The Executor implements, tests, obtains required independent reviews and publishes its own results. The Operator authorizes material decisions and starts sessions when needed. Independent reviewer, certifier and integrator remain distinct roles where required. No role is tied to a model, provider or IDE; actual runtime permissions still apply.

## Location
```text
coordination/
  README.md
  SPEC_TEMPLATE.md
  REPORT_TEMPLATE.md
  ARCHITECT_COORDINATOR_INSTRUCTIONS.md
  arch-freeze/<0001-slug>/SPEC.md, REPORT.md
  enterprise-campaign/<0001-slug>/SPEC.md, REPORT.md
  intelligence/<0001-slug>/SPEC.md, REPORT.md
  adaptive-harness-evolution/<0001-slug>/SPEC.md, REPORT.md
```
Use prefixes AF, EC, II and AHE. Allocate the next unused sequence in the relevant directory. Create directories only for actual tasks. Preserve published specifications and reports; a changed task gets a new ID referencing its predecessor. Use English for every authored file and commit message. No secrets or personal data.


## Agent search policy

All agent harnesses exclude `coordination/` from default repository search and indexing. Agents read only paths the Operator cites (task `SPEC.md`, templates, or the assigned `REPORT.md`).

## Workflow
1. Architect reads current canonical roadmap, ticket, approved plan and actual code. Select one finishable outcome; publish one SPEC.md using the exact template headings and verify the remote commit on development.
2. Operator starts an eligible Executor with the exact SPEC.md path (and immutable commit if supplied). Fetch the specification from origin/development, pin its commit and read the matching protocol revision. No branch switch and no manual transfer of document contents.
3. Executor reads every listed mandatory source before edits, verifies authority, baseline and workspace, then delivers all required outcomes and checkpoints using the specified existing skills and eligible roles. Obtain the exact observable witness for each requirement, fix in-scope failures and recheck affected evidence. Commission required independent verification. Stop after two ineffective corrections to the same cause or a genuine authority, dependency or resource boundary; continue independent authorized work.
4. Executor publishes eligible product changes through the existing authorized route, then creates the matching REPORT.md using the exact template headings. Return only task ID, status and verified report URL/commit, or precise publication failure.
5. Architect reads the report on GitHub, checks actual diff, tests, CI and required independent receipt, reports concise functional outcome and canonical roadmap progress, and publishes the next task when requested.

## Completion rule
The Architect defines the outcome, architecture, scope, mandatory checkpoints and acceptance oracles; the Executor selects routine implementation details within those bounds. COMPLETE requires evidence for every applicable Definition of Done condition, including required independent review, gates and authorized product publication. Pending, missing, failed or skipped mandatory evidence prevents COMPLETE. Verify report publication in the terminal receipt, not by embedding a self-referential commit SHA. PARTIAL means some outcome delivered but acceptance incomplete; BLOCKED means an unmet prerequisite prevents remaining work; FAILED means required execution or verification failed. Formal roadmap certification remains separate. No subjective certainty, new validator or unlimited retry loop is required.

## Authority and publication
This is transport for a single execution instruction, not a second plan, approval or new SDD engine. The Operator requested the file-based pilot in place of pasted instructions. Use simplified DevOS and the existing approved plan/ticket. Do not activate IGX-SDD v0.2. Read current AGENTS.md, governance/tickets/README.md, governance/agent-control-plane/role_registry.yaml, agent-env/skills/igx-devos-ticket-driven-work/SKILL.md and applicable environment rules. If a binding rule still prohibits the action, report the exact conflict; this document cannot override it.

Keep one active product package initially. One writer per checkout; do not overwrite local work or expand scope. Architect publishes only its assigned coordination documents, Executor only its own report in addition to separately authorized product work. Keep reports separate from product commits on development. Use the existing guarded publication route, including required gates. Never push a report together with unapproved or failed product commits. For a blocked product task, publish the report only if an existing authorized clean, synchronized development checkout is available and the actual outgoing range contains solely the report. Never reset, force push, bypass hooks, alter trust or use an alternate credential/API to evade a restriction. If no eligible route exists, preserve the local report, return REPORT NOT PUBLISHED and the exact blocker. The report's own SHA is verified after publication, not embedded in itself.

Product authorization, mandatory gates, independent acceptance and canonical roadmap closure are unchanged. Report publication is not delivery or certification. The pilot measures file handoff, execution clarity and safe report retrieval; it does not repair global CI. No new publisher, engine, scheduler or broad governance changes. Current inline-only skill wording and role restrictions remain an explicit pilot compatibility risk. Resolve only demonstrated conflicts through proper authority, not a blanket bootstrap program.

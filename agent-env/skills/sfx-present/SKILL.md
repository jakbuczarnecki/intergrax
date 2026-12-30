---
name: sfx-present
description: SFX Present step - reviews the full draft set with the sfx-critic persona and writes presentation.md under .tmp/sfx/<slug>/, a plain summary of the proposal, its gaps and the next human decision; claims no approval, run result or value (proposal-only, L1).
disable-model-invocation: true
toolkit: scenario-factory
---

# SFX present (Present)

Load the rule `agent-env/rules/intergrax-scenario-factory.md` first. Its invariants and draft conventions apply.

## Purpose

Give the user and the business owner one readable summary of the proposed scenario, with an independent review attached, so they can decide what happens next. The presentation is a proposal summary. It is not a run report or a value report: those need sandbox runs, which v0 cannot do.

## When to use

- After `sfx-test-plan`; `sfx-session` at stage `PRESENT`.
- The user asks "show me where this scenario stands".

## Inputs

- Every draft in `.tmp/sfx/<slug>/`: the seven contract drafts (`business_problem_statement`, `discovery_record`, `business_scenario_specification`, `capability_resolution_report`, `scenario_blueprint`, `integration_setup_plan`, `scenario_test_plan`, each `.v1.json`), the companion notes, `open_questions.md`, `blueprint_diff.md` if present, and `sfx_session_state.v1.json`.
- The schemas in `docs/project/maintainers/qualification/scenario_factory_x/design/schemas/` (for the critic).

## Persona brief

`agent-env/agents/sfx-critic.md`. Run it as a **separate subagent** that did not write the drafts. If the tool has no subagents, do not review the drafts yourself; write "independent review not done" in the presentation.

## Procedure

1. List the drafts found and the drafts missing. A missing draft is shown as missing, never summarized from memory.
2. Spawn `sfx-critic` on the full draft set. It rates findings `BLOCKER`, `MAJOR`, `MINOR`, `INFO` and adds them to `critic_findings.md`. Read them from that file. If this review is not in it, follow "The review result is a file" in `sfx-session`.
3. Write `presentation.md` in the language of the dialogue (ids, file names and contract terms stay as they are), with these sections, each short, in plain business language, without ids and codes (put them, with the technical detail, in `presentation_details.md`):
   - **Status:** in the language of the dialogue: a proposal; not approved, not built, not tested, not certified. The level `L1` and the lifecycle `DRAFT` go into `presentation_details.md`.
   - **Problem and objective:** from the problem statement and the specification.
   - **What the scenario does:** actors, main flow, human approval points, deterministic rules versus LLM steps. List each rule with its source (confirmed by the user, or not confirmed yet), the step that carries it out and the test case that checks it. A rule with no step or no test case is named as "not built" or "not checked". The full rule table goes into `presentation_details.md`; here give the main rules in a few sentences. Say how many rules the user stated and how many were proposals the user accepted; never say that all rules come from the user when some were proposals. List under "Not confirmed yet" every clause the user has not confirmed, also a single detail of a confirmed rule (for example rounding), and never call the rule fully confirmed while one is open. An exception to a rule stands in the same row or sentence as the rule it limits.
   - **Reuse:** the proposed G-1 reuse ratio with the counts of all five `resolution` values (`NEW_REQUIRED` on its own line, so hosted scenario logic is not read as reuse), resolved capabilities with their owner paths, unresolved requirements with their `IQ` ids. These numbers, percentages and ids go into `presentation_details.md` only; here say in two or three sentences what exists, what has to be written and what is missing, and who to ask about each missing part, or that no contact is known.
   - **Integrations:** each integration with its sandbox adapter kind, its `secret_ref` names, and its open PROD-Q obligations.
   - **Test plan:** case counts by kind, adversarial coverage, uncovered criteria. No results exist.
   - **Review:** critic finding counts by severity and every `BLOCKER` and `MAJOR` in one plain sentence each. A finding that needs no decision of the user is fixed by the owning step skill before the presentation is shown, and `sfx-critic` checks the corrected places once more; say so when that was not done.
   - **Open questions:** `blocking_for: draft` first, then `build` (every `UNRESOLVED` requirement and its `IQ` id), with who can answer them. Put each unagreed proposal next to the open question it depends on; one that stops the whole process while the question is open comes first, with its effect. A proposal with an open `build` blocker is not ready for Approve; say so in one line.
   - **Next decision:** a human approval of an exact blueprint version, outside SFX v0 (planned: API / MCP approval request). Build, sandbox run, catalog and timeline need the full service (STOP).
4. Compare `presentation.md` with every item the user added, corrected or changed in the dialogue. Each one must be there, with its exceptions; add what is missing before showing the file.
5. With any `BLOCKER`, say so first and offer `sfx-blueprint` (Improve) or the owning step skill. Never present a blocked proposal as ready.
6. Update `sfx_session_state.v1.json` (stage `PRESENT`, snapshot `DRAFT`) when `sfx-session` is not running.

## Outputs

- `.tmp/sfx/<slug>/presentation.md` (companion summary, not a contract)
- `.tmp/sfx/<slug>/presentation_details.md` (ids, rule texts, reuse numbers, integrations; not a contract)
- `.tmp/sfx/<slug>/critic_findings.md` (written by the critic, one section per review)

## Validation

Every number in the presentation comes from a draft (reuse ratio from `resolution_notes.md`, counts from the test plan). Every capability named carries its owner path in `presentation_details.md`. The text contains no approval, pass, certification or admission wording. Nothing is hashed; digests remain placeholders until the full service computes them.

## Handoff

- `BLOCKER` findings: the owning step skill, or `sfx-blueprint` for Improve.
- Otherwise: the human decision outside v0. `sfx-session` can resume later from the session state.

## Must never

- Write outside `.tmp/sfx/<slug>/`, or edit any product or tracked path.
- Run any runtime, scenario, MCP tool or external call.
- Write `scenario_run_report`, `scenario_value_report`, `scenario_approval_ref`, `scenario_qualification_record`, `scenario_admission_dossier` or `scenario_catalog_entry` drafts.
- Claim approval, certification, sandbox qualification, a test result, a measured value or production admission.
- Review the drafts in the same session that wrote them and call it independent.
- Quote a secret value, or name a capability without its owner path.

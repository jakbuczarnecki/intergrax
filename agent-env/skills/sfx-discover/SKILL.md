---
name: sfx-discover
description: SFX Describe and Discover step - adaptive interview, one question at a time with a stated reason, that drafts business_problem_statement.v1.json, discovery_record.v1.json and open_questions.md under .tmp/sfx/<slug>/ (proposal-only, L1).
disable-model-invocation: true
toolkit: scenario-factory
---

# SFX discover (Describe + Discover)

Load the rule `agent-env/rules/intergrax-scenario-factory.md` first. Its invariants and draft conventions apply.

## Purpose

Capture the business problem in the user's words and close the gaps a scenario specification needs, by an adaptive interview. Unanswered gaps become open questions; they are never filled by assumption.

## When to use

- First step of a new scenario, or `sfx-session` at stage `DESCRIBE` / `DISCOVER`.
- A later step reports a gap that only the user can answer.

## Inputs

- The user's problem description, and any workspace document the user points to (read-only).
- Existing drafts in `.tmp/sfx/<slug>/`: `business_problem_statement.v1.json`, `discovery_record.v1.json`, `open_questions.md`. Revise them; never start over.
- Schemas in `docs/project/maintainers/qualification/scenario_factory_x/design/schemas/`: `sfx.business_problem_statement.v1.schema.json`, `sfx.discovery_record.v1.schema.json`, and `sfx.business_scenario_specification.v1.schema.json` (to know which gaps matter).

## Persona brief

`agent-env/agents/sfx-discovery-analyst.md`. Load it and follow it **in this session**, because the interview needs the user.

## Procedure

1. Confirm the slug (`^[a-z][a-z0-9_]*$`, max 64). Read existing drafts.
2. **Describe.** Draft `business_problem_statement.v1.json`:
   - `problem_text_untrusted`: the user's text verbatim (NFC only);
   - `language` (BCP 47, for example `en` or `pl`), `domain`, `business_objective`, `data_classification` (`PUBLIC` | `INTERNAL` | `CONFIDENTIAL` | `RESTRICTED`), `stakeholders`, `constraints`, `success_criteria`;
   - `source_door`: `IDE` (the IDE toolkit door).
3. Build a gap list over the 8 groups of the specification schema: actors, inputs, outputs, business rules, decision points, integrations, non-functional targets, acceptance criteria. Mark each `answered`, `partial` or `missing`. When any business rule needs an LLM, note that a model-provider integration is also needed (`sfx-specify` adds it).
4. Rank the gaps: blocking first, then risk-bearing (approvals, personal data, money movement, external writes), then the rest.
5. Ask **one question at a time**. With each question, say in one line which gap it closes and why it matters. Offer typical answers when useful and always allow "I don't know".
6. Record each exchange as a `turns` entry: `turn_index` (0, 1, 2 ...; ordered array), `question_id`, `question_text` (the question word for word as the user saw it, never a paraphrase, a summary or a wider wording, then a final sentence with the reason as the user saw it, beginning with the label `Why:` in the language of the dialogue, for example `Dlaczego pytam:` in Polish; the schema has no separate field for the reason; store the question when you send it and never change it after the answer; when a text had to be shortened, list its id under "Shortened questions" in `open_questions.md`), `answer_text_untrusted` (verbatim), `answered_by` (the human principal placeholder), `answer_kind` (`ANSWERED` | `SKIPPED` | `INFERRED_CONFIRMED` | `INFERRED_UNCONFIRMED`). `SKIPPED` means the user declined or did not know: `answer_text_untrusted` is the user's words verbatim (for example "I don't know") or `null` if there was no reply, and `answered_by` is the human principal if the user replied, else `null`.
7. Record facts in `inferred_facts` (`fact_id`, `statement`, `source` `ANSWERED` | `INFERRED` | `DOCUMENT`, `confidence_bp` as an integer 0..10000). Sort by `fact_id`. Confidence values: `ANSWERED` and confirmed facts 10000; `DOCUMENT` 9000; `INFERRED` (not yet confirmed) a value from 1 to 9999 that you state in the statement's basis, default 5000. Ask the user to confirm every `INFERRED` fact; once confirmed, record a turn with `answer_kind` `INFERRED_CONFIRMED` and set the fact to `source` `ANSWERED` and `confidence_bp` 10000. This also applies when the confirmation comes in a later step: write a new version of the discovery record then. When a later answer replaces a fact, begin the old statement with `REPLACED by F-<nn>:` and set it to `INFERRED` with `confidence_bp` 1, so that two contradicting facts never both count as answered; a replaced fact is not asked about again. When only a part of a fact is replaced, replace the whole fact and write the part that still holds as a new one. The new fact carries every condition the user agreed to. Search all facts for the changed value before saving.
8. For integrations, record the system name and kind of access only. If the user offers a credential, refuse it and say that a `secret_ref` is set up in the Configure step.
9. Stop when every `draft`-blocking gap is answered or recorded, or when the user asks to stop.
10. Write `discovery_record.v1.json`: `problem_statement_ref` (reference to the problem statement draft), `turns`, `inferred_facts`, `open_questions` (one string per question, starting with its id, for example `Q-01: ...`), `completeness_bp` (`floor(10000 * answered_groups / 8)` over the 8 gap groups of step 3; only `answered` counts, `partial` counts 0), `turn_recording_ref` `null` (v0 does not record LLM turns for replay).
11. Write `open_questions.md`: per question, id `Q-<nn>`, the gap, why it matters, who can answer it, and `blocking_for: draft|build|none` (rule, Blocking). Add a "Schema deviations" section.
12. Play back a summary of the understanding in five lines or fewer and record corrections as new turns. Then go through `open_questions.md`: close every question the user has answered or confirmed (name the turn), and keep open only what the user has not decided.

## Outputs

In `.tmp/sfx/<slug>/`:

- `business_problem_statement.v1.json` (`sfx.business_problem_statement.v1`)
- `discovery_record.v1.json` (`sfx.discovery_record.v1`)
- `open_questions.md` (companion note, not a contract)

## Validation

Read both schemas and check each draft: `required` fields, no extra field, `schema_version` const, enums, `$defs/id` and timestamp patterns, integer bounds of `completeness_bp` and `confidence_bp`, no float anywhere. List deviations in `open_questions.md`.

## Handoff

- No open question with `blocking_for: draft`: `sfx-specify`.
- Blocking questions remain: back to the user (through `sfx-session` if it is running).
- Optional review: `sfx-critic` as a separate subagent.

## Must never

- Write outside `.tmp/sfx/<slug>/`, or edit any product or tracked path.
- Run any runtime, scenario, MCP tool or external call.
- Ask for, copy or store a secret value. A pasted secret stays out of every file, and the user is told to rotate it.
- Ask a question without its reason, or repeat an answered question.
- Fill a gap by assumption, rewrite the user's untrusted text, or propose platform capabilities (that is `sfx-resolve`).
- Claim approval or move any state past `DRAFT`.

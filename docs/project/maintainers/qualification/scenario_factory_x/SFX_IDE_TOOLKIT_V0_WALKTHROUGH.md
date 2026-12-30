# SFX IDE toolkit v0 - REF-1 dry-run walkthrough record

> **Date:** 2026-11-12 · **Ticket:** T-IGX-037-E · **Unit context:** SFX-P4-A01 (four `SIMULATED` walkthroughs recorded, last sections; PF-3 is settled by the fourth)
> **Executor:** orchestrator implementer subagent (simulated dry run by text-following). **This is NOT an operator walkthrough and NOT a certification.** No claim of approval, qualification or admission is made.
> **Status:** `DRY_RUN_COMPLETE_WITH_FINDINGS` · fix round 1 applied 2026-11-12 (section "Fix round 1"); PF-3 settled by walkthrough 4 of 2026-12-30, on the published texts, accepted with findings, `SIMULATED` (last section)

## 1. Purpose and method

Check that the SFX IDE toolkit v0 texts (rule `agent-env/rules/intergrax-scenario-factory.md`, skills `sfx-session`, `sfx-discover`, `sfx-specify`, `sfx-resolve`, `sfx-blueprint`, `sfx-integration-setup`, `sfx-test-plan`, `sfx-present`, and the six persona briefs in `agent-env/agents/sfx-*.md`) can be followed literally to produce schema-conformant drafts for the REF-1 problem statement (R0 §12), and list every mismatch between skill text, schemas and inventory.

Method: the executor read the texts, produced each step's drafts under `.tmp/sfx/ref1_invoice_automation/` (gitignored), answered the skill questions itself from R0 §12 (section 5 below), and validated each draft against its schema by reading. Deviations from "by reading only":

- Two short Node scripts (outside the repository, in the session scratchpad) generated the canonical-ready JSON (sorted keys) and ran a mechanical check of `required`, `additionalProperties`, enums, patterns and integer bounds as an aid. They are not a deliverable and replace nothing in the toolkit; real tool validation arrives with SFX-P5-07. A v0 user would not have them (WT-25).
- The `sfx-critic` review was run as a separate subagent (it did not write the drafts), as `sfx-present` requires.
- No `uv`, `python` or `pytest` ran; no git write command ran; nothing outside `.tmp/sfx/ref1_invoice_automation/` and this record was written in the repository (`git status` is clean because `.tmp/` is gitignored).

## 2. Draft files

Slug `ref1_invoice_automation`. Schema directory: `docs/project/maintainers/qualification/scenario_factory_x/design/schemas/`. All `canonical_digest` values are 64 zeros (placeholder).

| draft (under `.tmp/sfx/ref1_invoice_automation/`) | schema `$id` | sha256 of the file | validation by reading | deviations |
|---|---|---|---|---|---|
| `business_problem_statement.v1.json` | `sfx.business_problem_statement.v1` | `52ef67655b5694ddb120ab04751baa70e752acca3af7b2d73d9e066a6176039c` | conforms | `source_door` = `CLI` (no `IDE` value, per skill; WT-17) |
| `discovery_record.v1.json` | `sfx.discovery_record.v1` | `2beafb0dce3d999b70dd135388216dfca365399b6f6ff198839fdde0e53aa96c` | conforms | none; 10 turns, 6 facts, `completeness_bp` 7500 by my convention (WT-08) |
| `business_scenario_specification.v1.json` | `sfx.business_scenario_specification.v1` | `93c02770cac69a020bc5c3a79b8c5672ea298e5051ff90503222d12afcce10f2` | conforms (24 required fields present) | `latency_p95_target_ms` null (Q-05); volume converted from a month to a day (WT-11) |
| `capability_resolution_report.v1.json` | `sfx.capability_resolution_report.v1` | `74c6f976daf474bad2e314c1c73f8f6eac32957653744027d93aa8923a42dc23` | conforms; `unresolved_count` 5 = count of UNRESOLVED; sorted by `requirement_id` | `inventory_version` composed from `schema_version:base_sha`, digest zero (WT-02); `evidence_ref` null on a row with a `capability_id` (WT-03) |
| `scenario_blueprint.v1.json` | `sfx.scenario_blueprint.v1` | `96d402cc4e9164fe131e884a6c268f3f07e600c2985c75b8f2b24c70f08878b8` | conforms; 24 bindings match the report row for row; `environment_profile` `LAB`; `workspace_path` matches the pattern | plan refs null by rule |
| `integration_setup_plan.v1.json` | `sfx.integration_setup_plan.v1` | `2aea0c54ffb8913f8921f59fd423513a9ddeee272003f916c257eb9ce4c50f70` | conforms; `DENY_ALL` with empty allowlists; settings keys clean; `secret_ref` pattern matches | `adapter_ref` points at a registry row (WT-15) |
| `scenario_test_plan.v1.json` | `sfx.scenario_test_plan.v1` | `137332539c69e8c44f62f64cba6aae3ec1efbe4ba64f6a1695cc58a905fce2ca` | conforms; 18 cases; all criterion ids exist in the specification | none |
| `sfx_session_state.v1.json` | `sfx.sfx_session_state.v1` | `ea7148b1d02fb2f3766910a383de5e56a27366459912cfc28acdf9cb54689510` | conforms; `door` `IDE`, stage `PRESENT`, snapshot `DRAFT`, refs sorted by `schema_id` | version 7 simulates one save per step (WT-19) |

Companion notes (not contracts): `open_questions.md` (`d9e5429945408e9058cd1a09dd73d58d5084196390873c11967c6d3af92ad428`), `resolution_notes.md` (`11d714d7bda0b22f9b1ee7bea28a9b83790e0f75fcf51b30f5ff546092457518`), `blueprint_notes.md` (`56261b8c1dfde1a4dc8f7227466214d5a3e1aed9ad00342e061be2899aa66ff2`), `integration_notes.md` (`6fe1b5c882e75ad289914c7a4dccf7cd92c7c19e53da46bb215357eaab233dc8`), `test_plan_notes.md` (`2ae487966bbe8d245801e739970004ae3b96e3c438bd7fe24c7b95a702a3af26`), `presentation.md` (`dd2e786aaaead148c2dd4f261aa93a4fc62170c68e894e131280c7b35a3e7703`), `critic_findings.md` (`b164b6788b00fb8b3a246be803b4572c268fe8f2c438983c892f00456969f138`).

Headline numbers: 29 requirements, 10 `REUSE_AS_IS`, 14 `REUSE_WITH_CONFIGURATION`, 5 `UNRESOLVED`, reuse ratio 8275 bp; 18 test cases (3 POSITIVE, 8 NEGATIVE, 5 SECURITY, 1 PERFORMANCE, 1 EVAL). Independent critic: BLOCKER 0, MAJOR 7, MINOR 8, INFO 4 (REF-1 content, section 4).

Result of the literal run: every draft validates against its schema. The toolkit texts are followable end to end; the findings below are about places where following them literally needed an invented convention or produced a misleading result.

## 3. Findings WT-nn (toolkit texts, schemas, inventory)

Severity: MAJOR = a literal reader produces a wrong or misleading draft, or cannot proceed without inventing a rule; MINOR = ambiguity with an obvious workaround; INFO = observation. At the time of the dry run the skills and schemas were not edited; fix round 1 (section "Fix round 1") edited them, and the last column gives the outcome per finding. Counts: **MAJOR 6, MINOR 15, INFO 5 (26 total).**

| id | sev | affected | finding | suggested fix | Status (fix round 1) |
|---|---|---|---|---|---|
| WT-01 | MAJOR | `sfx-resolve` mapping table; `sfx-capability-resolver` brief; inventory | The inventory uses `REQUALIFICATION_REQUIRED` as a `reuse_class` value (3 rows: CAP-15, 19, 30). The skill and brief treat it as a qualifier and the mapping table has no row for it. I held CAP-30 (the natural store for invoice decision records) at `UNRESOLVED` to avoid upgrading it. | Add a table row (for example `REQUALIFICATION_REQUIRED` -> `UNRESOLVED`, target class in the rationale) or define the rule. | FIXED. `sfx-resolve` step 3: new mapping row `REQUALIFICATION_REQUIRED` -> `UNRESOLVED`; the row id and owner path are kept, the rationale starts `qualification_state=REQUALIFICATION_REQUIRED; target_class=<class from the row limitations>`, repeated in `resolution_notes.md`. Resolver brief aligned. (Inventory r1 now has four such rows: CAP-08, 15, 30, 31.) |
| WT-02 | MAJOR | `sfx-resolve` step 6; `capability_resolution_report` `inventory_ref` | The skill says to use `inventory_version` and `inventory_digest` "as stated in the inventory file". The file has only `schema_version` and `base_sha`. I composed `sfx-capability-inventory.v1:<base_sha>` and used the zero digest. | State the mapping (which fields form `inventory_version`) and when a real digest appears. | FIXED. `sfx-resolve` step 7: `inventory_version` = the top-level `inventory_version` string of the inventory JSON, verbatim (`sfx-capability-inventory.v1+r1`); `inventory_digest` = `sha256:` + 64 zeros until tooling computes it. Schema change: the report `inventory_version` pattern now allows `+`. |
| WT-03 | MAJOR | rule invariant 8; `sfx-resolve` step 3; inventory | The inventory has no owner-path field. `code_path` is prose with several paths, line numbers, class names, docs paths (CAP-05) or "No code" (CAP-26..29). `evidence_ref` is an `id` (no spaces, no `;`), so the path had to be extracted by hand (first path, line number dropped). The skill also says `evidence_ref` is null when unresolved, while `capability_id` is set for an unresolved row with a match (OUT-01), so the row is half filled. | Add `owner_paths[]` to the inventory or state the extraction rule; say what `evidence_ref` is for a matched but unresolved row. | FIXED. `sfx-resolve` step 3: exact owner-path rule (first word beginning `intergrax/`, `agents/`, `applications/`, `scripts/` or `testing_support/`, with `:line`; none for `No code`/`Verified absent`/`None` rows); a matched `UNRESOLVED` row keeps its owner path in `evidence_ref`. Rule invariant 8 points to it; report schema descriptions added. |
| WT-04 | MAJOR | `sfx-resolve` steps 1 and 3; G-1 | Every id (inputs, outputs, criteria, rules) must map to a platform capability. Scenario-specific deterministic logic (VAT check, 3-way match) and data inputs have no honest class. Binding rules to SFX-CAP-03 as `REUSE_AS_IS` made 13 of 24 resolved rows hosting rows and gave 8275 bp; `UNRESOLVED` would understate. The critic raised the same inflation (M-03). | Add a class or flag "hosted scenario logic" that does not count in G-1, or restrict requirements to capability-bearing ids; define the G-1 numerator and rounding. | FIXED. `sfx-resolve` step 2: scenario-specific logic or data is never reuse; it resolves as `NEW_REQUIRED` (hosting row as `capability_id`) or `UNRESOLVED`. Step 8: G-1 = floor(10000 x (AS_IS + WITH_CONFIGURATION) / requirements), `NEW_REQUIRED` printed on its own line. Resolver brief, architect brief and critic check aligned. REF-1 effect in Fix round 1. |
| WT-05 | MINOR | `sfx-discover` steps 5-6; `discovery_record` `turns` | The reason for each question must be stated, but `turns` has no field for it. I appended the reason to `question_text`. | Say where the reason is recorded. | FIXED. `sfx-discover` step 6: the reason is a final `Why: ...` sentence in `question_text`; analyst brief aligned. |
| WT-06 | MINOR | `sfx-discover` step 6 | `SKIPPED` is undefined: verbatim "I don't know" or null answer, and who is `answered_by`. | Define it. | FIXED. `sfx-discover` step 6: `SKIPPED` = user declined or did not know; `answer_text_untrusted` verbatim or null, `answered_by` the human principal if the user replied, else null. |
| WT-07 | MINOR | `sfx-discover` step 7 | `confidence_bp` for `ANSWERED` and `DOCUMENT` facts is undefined (I used 10000). | State the values. | FIXED. `sfx-discover` step 7: `confidence_bp` 10000 for `ANSWERED` and confirmed facts, 9000 for `DOCUMENT`, 1..9999 (default 5000) for unconfirmed `INFERRED`; confirmation changes the fact to `ANSWERED`, 10000. |
| WT-08 | MINOR | `sfx-discover` steps 3 and 10; `sfx-specify` validation | `completeness_bp` counts "required fields", defined as 8 specification groups in step 3 and as 24 schema fields in the specify validation text. Treatment of `partial` is undefined (I counted 0): 6/8 = 7500. | Define the denominator and `partial` weight. | FIXED. `sfx-discover` steps 3 and 10: denominator = the 8 gap groups, `partial` counts 0, floor(10000 x answered / 8). `sfx-specify` validation says the 24 is the schema field count and unrelated. |
| WT-09 | MINOR | rule draft conventions | No clock source for `created_at` when no runtime may run. I chose session-date times by hand. | Prescribe a source (for example the session date plus a counter) or allow `date -u`. | FIXED. Rule, "Clock": current UTC from the tool context or the read-only `date -u`, never invented, no going backwards across drafts. |
| WT-10 | MINOR | `sfx-specify` step 10 | "One entry per top-level field" is ambiguous (I covered the 11 content fields, not envelope fields). There is no way to record that the user confirmed an `INFERRED` field. | Name the fields; say how a confirmation is stored. | FIXED. `sfx-specify` step 10: provenance for the 11 named content fields; `INFERRED` = unconfirmed; a confirmed field becomes `ANSWERED` and is listed under "Confirmations" in `open_questions.md`; a user-changed field is `MANUAL_EDIT`. |
| WT-11 | MINOR | `sfx-specify` step 8; `sfx-resolve` step 1 | The schema stores volume per day; the user said per month, so the conversion is an inference with no field for the basis (20 working days). A null target (latency) still produces a requirement `nfr:latency` that can only be `UNRESOLVED`. | Allow a note field or a rule for derived values; say whether null targets are requirements. | FIXED. `sfx-specify` step 8: derived values allowed (20 working days default), marked `INFERRED`, arithmetic under "Derived values"; a null target creates no `nfr:` requirement (`sfx-resolve` step 1). |
| WT-12 | MINOR | schemas; CF-7 | CF-7 says each array is declared ordered or set with a sort key, but the descriptions name one only for `inferred_facts`, `resolutions`, `capability_bindings` and `tool_allowlist`. Not declared: `actors`, `inputs`, `outputs`, `business_rules`, `decision_points`, `integrations_required`, `acceptance_criteria`, `stakeholders`, `constraints`, `agents`, `integrations`, `test_cases`, `eval_suites`, `active_artifact_refs`. The skills improvise (`integrations` in spec order, `active_artifact_refs` by `schema_id`). I sorted `test_cases` by id. | Declare each array. | NOT FIXED (v0 workaround only). The rule now states how a v0 reader treats undeclared arrays ("Arrays": a named sort key means set, every other array is ordered and keeps its written order). The per-schema CF-7 declarations are a schema design change for the design owner and were not made. |
| WT-13 | MINOR | `sfx-resolve` step 4 and 7 | The mapping from inventory class to UCA gap class is undefined except for `missing_capability` and `incomplete`; the critic found my own convention applied unevenly (m-02). Rounding of the G-1 ratio is undefined (I rounded down). | Give a mapping table and the rounding. | FIXED. `sfx-resolve` step 4: table from inventory class and situation to UCA gap class (v0 convention); step 8: G-1 rounded down. |
| WT-14 | MINOR | `sfx-capability-resolver` brief vs `sfx-resolve` | The brief says open inventory questions are "listed inside the report"; the schema is closed and the skill puts them in `resolution_notes.md`. | Align the brief. | FIXED. Resolver brief step 6 and outputs: open gaps go to `resolution_notes.md` and `open_questions.md` (as `IQ` rows), never into the report; the rationale names the `IQ` id. |
| WT-15 | MINOR | `sfx-integration-setup` step 3; inventory | (a) "Take the scheme from the secret-store row": CAP-09 names none, so the fallback `secretref:` was used. (b) `adapter_ref` is "the adapter capability from the resolution report", but the inventory has no fixture or stub adapter row; R0 REF-1 assumes one. I pointed at the registry row SFX-CAP-10. | Add adapter rows or allow `adapter_ref` null plus a note. | FIXED. `sfx-integration-setup` step 3: `adapter_ref` rule (registry row plus an `IQ` when the inventory has no adapter row; `UNRESOLVED:<IQ id>` when the report row has no `capability_id`); `secret_ref` scheme fallback now records an `IQ`. No inventory field or row was added. |
| WT-16 | INFO | `integration_setup_plan` schema | The forbidden-word pattern is unanchored on keys only: it blocks benign keys such as `max_tokens` and does not look at values. The skill's credential scan by reading is the only value check. | Document, or add value checks in tooling. | UNCHANGED (INFO). The integration skill now states that a key such as `max_tokens` is rejected and budgets go to the notes. |
| WT-17 | MINOR | `business_problem_statement` schema; `actors` | `source_door` has no `IDE` (the skill's `CLI` workaround is disclosed but inaccurate). `actors.kind` has no external organisation (the supplier was left out). | Add `IDE`; consider an external-party kind. | FIXED. Schema change (additive): `IDE` added to `source_door`; `sfx-discover` uses `IDE`. External organisation: `sfx-specify` step 4 says `SYSTEM` actor with the party in `role` (no new actor kind). |
| WT-18 | MINOR | `sfx-session` step 6 | `resume_cursor` precedence is unclear when only non-blocking questions are pending and the next step is outside v0. I used the first pending id `Q-05`. | State the precedence. | FIXED. `sfx-session` step 6: `resume_cursor` precedence: first open id with `blocking_for: draft`; else next step with a v0 skill; else first open id with `blocking_for: build`; else null. |
| WT-19 | MINOR | `sfx-session` step 6 | "Save after every step and every answered question" means ~16 rewrites; in-place rewrite keeps no history, so `version` carries no meaning. I simulated one save per step (version 7). | Save per step; say what `version` and `created_at` mean for the cursor. | FIXED. `sfx-session` step 6: save once per completed step and once on stop; `version` counts saves, `created_at` is the latest save. |
| WT-20 | INFO | `sfx-specify`, `sfx-blueprint` | Later steps append questions to `open_questions.md` only (Q-14), so `discovery_record.open_questions` goes stale by design; blueprint plan refs are null by design. Both are documented but readers may miss them. | Mention in the present skill. | UNCHANGED (INFO). |
| WT-21 | MINOR | `sfx-test-plan` steps 2-3 | "At least one POSITIVE and one NEGATIVE per criterion" cannot be met by SECURITY-kind cases (AC-04, AC-05 have SECURITY but no NEGATIVE-kind case). `EVAL` is defined as LLM-judged, but REF-1 accuracy on a truth set is deterministic. | Say whether SECURITY counts as negative; redefine `EVAL`. | FIXED. `sfx-test-plan` step 2: a `SECURITY` case counts as negative coverage; step 3: `EVAL` = scoring over a labelled dataset (deterministic, or LLM-judged with rubric). |
| WT-22 | MAJOR | `sfx-session` step 4; `sfx-blueprint` step 1; `sfx-test-plan` | "Blocking" is yes or no on a Q id. Gaps that stop a later build (IQ-01 no PDF capability) have no Q id, so they are in neither `pending_question_ids` nor `resume_cursor`, and the flow continued to Present with 5 UNRESOLVED requirements. No rule says what the blueprint and test plan do for an UNRESOLVED requirement; I allowlisted a WRITE tool for an unresolved store and wrote five cases against it (critic M-01, M-02). | Add "blocking for" (draft, build) and give inventory gaps an id; say that tools and cases for UNRESOLVED needs are conditional or omitted. | FIXED, no new schema field. Rule "Blocking": `Q-`/`IQ-` ids with `blocking_for` draft, build or none; every `UNRESOLVED` requirement gets an `IQ` row (`sfx-resolve` step 5); all open ids go to `pending_question_ids` (closest existing field; schema description added). Blueprint: no binding, step, tool (above all `WRITE`) or agent for an unresolved requirement. Test plan: cases marked `CONDITIONAL on IQ-nn` and `runner: unresolved`. Present and critic check it. |
| WT-23 | MAJOR | `sfx-integration-setup`; `sfx-resolve` | The LLM provider is a dependency, but only `integrations_required` entries become integrations, so the model endpoint is in no plan, egress rule or fixture, while L2 is egress DENY_ALL and the extraction metric needs a model (critic M-07). | Treat the model provider as an integration (local or stub model kind) or say where it is declared. | FIXED, no schema change. `sfx-specify` step 7 adds `INT-LLM` to `integrations_required` when any rule is non-deterministic or an agent exists; it resolves like any integration (UNRESOLVED if the inventory has no model gateway row, which holds at r1); `sfx-integration-setup` plans it as `STUB_HTTP` or `FIXTURE_ADAPTER` with egress DENY_ALL, a `model_access` `secret_ref`, model failure modes and PROD-Q provider approval; blueprint notes and critic check it. |
| WT-24 | INFO | `sfx-session` step 3, persona section | The critic ran once, at the end, as a separate subagent from inside a subagent session and worked; it found 7 MAJOR content issues the drafting steps did not (section 4). The session skill says to run it after every drafting step; no rule says how to handle a MAJOR finding (loop, stop, or record). | Add a disposition rule. | UNCHANGED (INFO). |
| WT-25 | INFO | rule "Validation by reading" | Checking a 29-row report and 18 cases by reading is error-prone; I used an ad hoc script to be safe. | Tool validation (SFX-P5-07) is the fix; until then note the cost. | UNCHANGED (INFO). |
| WT-26 | INFO | REF-1 content | The critic's MAJOR and MINOR findings are about the REF-1 drafts, not the toolkit (examples: DP-02 "accept as matched" against AC-03; "payment-processing queue" not in discovery; dead-letter expectation with no capability, since inventory CAP-33 says no DLQ exists). They were NOT remediated: the dry run stops at Present. | None for the toolkit; the specification and discovery skills could ask for a consistency pass (decisions against criteria). | UNCHANGED (INFO). |

## 4. Critic result on the REF-1 drafts (separate subagent, read-only)

BLOCKER 0, MAJOR 7, MINOR 8, INFO 4; full text in `.tmp/sfx/ref1_invoice_automation/critic_findings.md`. The critic found no schema, authority, secret, claim or citation violation. MAJOR: M-01 unresolved decision-record store with a WRITE tool; M-02 unresolved PDF and VAT-table needs assumed downstream; M-03 adapter rows and reuse ratio inflated; M-04 enforcement of AC-04 and AC-05 unbound; M-05 DP-02 vs AC-03; M-06 payment-processing queue untraced; M-07 LLM provider absent from the integration plan. This is not an approval, and "no BLOCKER" is not one either.

## 5. Simulated answers (all by the executor, from R0 §12 REF-1; none was given by a person)

| question | simulated answer | basis |
|---|---|---|
| Slug | `ref1_invoice_automation` | derived from the REF-1 name |
| Q-01 fields | Typed invoice schema: number, supplier, date, currency, lines, net, VAT, gross, PO reference | R0 "Typed invoice schema" plus my list |
| Q-02 sources and match | PO and goods receipt from the purchasing system, read-only; 3-way match; fixture adapter in the sandbox | R0 "3-way match", "Fixture mailbox/folder adapter" |
| Q-03 exceptions | Exception queue for an AP clerk; nothing auto-rejected or auto-approved; 100% routed | R0 acceptance; "nothing auto-" is my addition |
| Q-04 volume | About 60 per working day (1,200 a month, 20 days); confirmed | inferred |
| Q-05 latency | "I don't know" (SKIPPED) | chosen to exercise the null path |
| Q-06 duplicates | Duplicate goes to the exception queue | R0 dataset lists duplicates |
| Q-07 VAT | Rate must match the expected rate for supplier country and goods; no table yet | R0 "wrong VAT"; table gap invented |
| Q-08 access | Mailbox read; purchasing read-only; no writes | R0 "No live vendors" plus my choice |
| Q-09 classification | CONFIDENTIAL; synthetic data in the sandbox | my choice |
| Q-10 play-back | No corrections | chosen |
| Confirmations of INFERRED facts (volume, working days) | Confirmed | chosen |

No credential was offered in the simulation, so the refuse-a-secret path (`sfx-discover` step 8) was not exercised.

## 6. Checks requested in the task

- **Steps without a v0 skill (Approve, Build, Run, Catalog, Timeline):** confirmed. `sfx-session` step 3 marks APPROVE, BUILD and RUN "none in v0"; step 5 has a table of the five steps with the reason, the planned door (approval request API or MCP, SFX-P10-01/02; CLI `sfx handoff` and MCP handoff, SFX-P8-01..03; sandbox run API or MCP, SFX-P9-01; MCP catalog read, SFX-P11-03; MCP lifecycle record read, SFX-P5-05, SFX-P6-03) and an explicit STOP, with a ban on emulating them or writing their contracts. Rule invariant 9 and `sfx-present` say the same. Nit: the planned operations are named by door, not by final operation name (the skill says names are not final).
- **"Must never" lists and the rule:** the drafts contain no secret value (only `secret_ref` strings; a scan for credential-shaped strings found none); nothing was written outside `.tmp/sfx/ref1_invoice_automation/` apart from this record (`git status` clean); no draft claims approval, certification, qualification, a passed test or admission, and `lifecycle_state_snapshot` is `DRAFT`. The word "approval" appears only as scenario content (`requires_human_approval`, DP-02, "auto-approved" in a rule); the critic found no claim. `Run`, `Approve` and the other contracts (run report, approval ref, qualification record, dossier, catalog entry, value report) were not written. Exception to literal compliance: the Node helper scripts (section 1).

## 7. Not exercised

- Real invocation of the skills in Claude Code or Cursor (slash invocation, skill discovery, skill loading, `.claude/` and `.cursor/` adapters): not exercised; the texts were followed by hand.
- Cursor duplicate skill discovery (F-02, each skill listed twice): not exercised.
- MCP live mode and any MCP tool: not exercised.
- Improve (new blueprint version, `versions/`, `blueprint_diff.md`): not exercised.
- Resume from a saved session state in a new session: not exercised (only the file was written).
- Persona subagents other than `sfx-critic` were not spawned (followed in this session).
- A person answering the questions: all answers simulated.

**The operator walkthrough (acceptance of unit SFX-P4-A01) is still pending.** Nothing here substitutes for it, and this record does not change any unit, gate or lifecycle status.

## Fix round 1

- **Date:** 2026-11-12. **Executor:** orchestrator subagent (implementer). **Scope:** ticket T-IGX-037-E; the texts in `agent-env/rules/intergrax-scenario-factory.md`, `agent-env/skills/sfx-*/SKILL.md`, `agent-env/agents/sfx-*.md`, four design schemas, and the gitignored REF-1 drafts.
- **Verification:** the fixes were verified **by reading** and by **one node JSON check** (all 17 schemas parse, every integer has I-JSON bounds, and the regenerated REF-1 drafts pass a subset validator for `required`, closed properties, enums, patterns, integer bounds plus cross checks: report sorted, `unresolved_count`, bindings equal to the resolved rows, integration ids equal to the specification, every pending id present in `open_questions.md`). It was **not** a new dry run, and it was **not** the operator walkthrough, which is still pending. No claim of approval, qualification or admission is made.
- **Counts:** MAJOR 6 of 6 FIXED. MINOR 15: 14 FIXED, 1 NOT FIXED (WT-12). INFO 5 UNCHANGED (WT-16, WT-20, WT-24, WT-25, WT-26).

### Schema changes (all keep `$id`, `additionalProperties: false`, secrets by reference and I-JSON integer bounds)

| schema | change | kind |
|---|---|---|
| `sfx.business_problem_statement.v1` | `source_door` enum gains `IDE`; description added | additive |
| `sfx.capability_resolution_report.v1` | `inventory_ref.inventory_version` is now an inline string with pattern `^[A-Za-z0-9][A-Za-z0-9._:+/-]*$` (the opaque id pattern plus `+`), because the inventory's own string `sfx-capability-inventory.v1+r1` contains `+`; descriptions added to `inventory_version`, `inventory_digest`, `capability_id`, `evidence_ref` | one character allowed on one field (a loosening of that field's character class; flagged for the design owner) |
| `sfx.sfx_session_state.v1` | descriptions of `pending_question_ids` and `resume_cursor` | documentation |
| `sfx.integration_setup_plan.v1` | I-JSON bounds added to the integer branch of `settings` values (found missing by the JSON check) | tightening |

### Re-check of the REF-1 drafts (by reading, plus the node check)

The drafts under `.tmp/sfx/ref1_invoice_automation/` were regenerated in place at version 1, as if run with the fixed texts (a simulation, not a user revision; the first-pass files are overwritten). Changed: problem statement (`source_door` `IDE`), specification (actor ACT-05, `INT-LLM`, provenance of `integrations_required` `INFERRED`), resolution report, blueprint, integration plan, test plan, session state, and the notes `open_questions.md`, `resolution_notes.md`, `blueprint_notes.md`, `integration_notes.md`, `test_plan_notes.md`, `presentation.md`. Unchanged: discovery record, `critic_findings.md` (first-pass review; not re-run).

Inventory note: the inventory file moved to r1 after the dry run (it now carries `inventory_version`, and CAP-08 and CAP-31 are `REQUALIFICATION_REQUIRED`), so part of the numbers below comes from the newer inventory and not only from the text fixes.

| quantity | first pass | after fix round 1 |
|---|---|---|
| requirements | 29 | 29 (`nfr:latency` dropped: null target; `INT-LLM` added) |
| `REUSE_AS_IS` / `REUSE_WITH_CONFIGURATION` / `NEW_REQUIRED` / `UNRESOLVED` | 10 / 14 / 0 / 5 | 2 / 11 / 9 / 7 |
| G-1 reuse ratio | 8275 bp | 4482 bp (= floor(10000 x 13 / 29)) |
| bindings in the blueprint | 24 | 22 |
| `WRITE` tools allowlisted | 2 (on unresolved stores) | 0 |
| test cases | 18 | 19 (`TC-N09` model failure), all marked `CONDITIONAL on IQ-nn` |
| `pending_question_ids` | 6 (`Q-`) | 13 (7 `Q-`, 6 `IQ-`); `resume_cursor` `IQ-01` |

Where the drop comes from: WT-04 alone moves 9 rows (BR-04..BR-11, DP-01) to `NEW_REQUIRED`: 15 of 29 = 5172 bp; WT-01 with the r1 inventory moves DP-02 and OUT-02 to `UNRESOLVED` (the exception-queue rule BR-10 is already counted in the WT-04 nine): 13 of 29 = 4482 bp; the `INT-LLM` row adds one `UNRESOLVED`, and the dropped `nfr:latency` removes one.

Does each MAJOR fix leave the example valid (by reading and the node check)?

| finding | result |
|---|---|
| WT-01 | Valid. DP-02, OUT-01, OUT-02 are `UNRESOLVED` with their row id and owner path, rationale prefix `qualification_state=...; target_class=REUSE_WITH_CONFIGURATION`. |
| WT-02 | Valid, but only after the schema change: the verbatim `sfx-capability-inventory.v1+r1` fails the old `$defs/id` pattern. The digest is 64 zeros. |
| WT-03 | Valid. Every `evidence_ref` was produced by the stated extraction rule (the node script applied the same rule to the inventory) and matches the id pattern; `BR-03` now cites `intergrax/runtime/execution/runtime.py:241`, the first word of CAP-01, with the NexusLoop path in the rationale. |
| WT-04 | Valid. The nine hosted rules are `NEW_REQUIRED` with `capability_id` SFX-CAP-03; the blueprint binds them with that resolution; the ratio no longer counts them. |
| WT-22 | Valid. No schema field was added. Every `UNRESOLVED` rationale names an `IQ` id that is a row of `open_questions.md` and an entry of `pending_question_ids`; no binding or tool exists for an unresolved requirement; all 19 cases carry the `CONDITIONAL` marker. |
| WT-23 | Valid. `INT-LLM` is in the specification, the report (`UNRESOLVED`, IQ-05), the plan (`STUB_HTTP`, `adapter_ref` `UNRESOLVED:IQ-05`, egress `DENY_ALL`, `model_access` `secret_ref`) and the blueprint notes. |

### Open after fix round 1

- WT-12 NOT FIXED (above). The v0 UCA gap-class table (WT-13) and the `INT-LLM` naming convention are toolkit conventions, not platform definitions; they need the design owner's confirmation.
- Review follow-up (independent review of PR #496, MINOR 1 and 2): `sfx-resolve` now says `INT-LLM` matches only a model-gateway row and is otherwise `UNRESOLVED` with its own `IQ`; `sfx-session` `resume_cursor` precedence (2) excludes `IMPROVE`.
- Other design documents that restate the report or problem statement contracts (outside this edit scope) may need the same three schema changes.
- The `.claude/` and `.cursor/` adapters were not regenerated (outside scope; the orchestrator does it).
- sha256 of the regenerated files (LF): problem statement `74ed967f26b2f17b3b66075dc9baa8a91f878e50883275909737b7fee4cdb2c9`, specification `20c8611cd61efd8667c06204f3254fef9ff926f80c87de97dda85af81007bcc3`, report `c1082aac7d516926c081b8fb691f516be4a3320d1c9cd4b41fb729b9c5da8399`, blueprint `b4c38425ab5fbf9969f8be8990bdf2edbb639199392f3f3dc031026918e98511`, integration plan `d38a789125818790653ebe2fbb961b328c8c90584b32a24ed78027dbcda3e436`, test plan `071090c2be2f0beb6ce1a29a691788a2f93924f341bf28006a1f944fdf384de9`, session state `17deed0e5bd63119c26efb6c8ad236696329bfaaa00eb450d64676a2fcd9908a`. The table in section 2 keeps the first-pass hashes.

At the time of fix round 1 the operator walkthrough (acceptance of unit SFX-P4-A01) was still pending; see the PF-3 record below. Fix round 1 changes no unit, gate or lifecycle status.

## PF-3 record (SIMULATED), 2026-12-29

> **`SIMULATED`.** Both sides were AI agents. An independent session played the Operator under [OD-SFX-26](operator_decisions/OD-SFX-26.md). This is not a walkthrough by a person, not a signature of the Operator and not a certification. It does not settle PF-3: the role had read the expected results and judged its own dialogue, which OD-SFX-26 does not allow. Its findings stay valid; see walkthrough 3 below.

| Field | Value |
|---|---|
| Repository SHA | `1933c8794e9d55e8439fe81ad98f80205fb0630c` (`development`) |
| Time | 2026-12-29; session 1 18:50-19:51, session 2 19:52 to about 20:00 |
| Client | Claude Code (Agent SDK background session); the toolkit ran as two separate sub-agents, one per session |
| Problem text | REF-1 card of the round 0 kit; scenario `ref1_invoice_automation_sim` |
| Raw record | `.tmp/session/sfx-pf3/SYM/` (`RESULT.md`, `TRANSCRIPT.md`) and `.tmp/sfx/ref1_invoice_automation_sim/`, both outside Git |
| Verdict of the role | **Accepted with findings** |

| Step | Result | Note |
|---|---|---|
| 1 Start | OK | The toolkit did not ask for a scenario name (PF3-F13) |
| 2 Questions and summary | OK | Eight questions, one at a time, each with a reason; a correction was taken in |
| 3 All stages to the presentation | PROBLEM | No summary of the capability selection (PF3-F05); the closing message left out known design defects (PF3-F03) |
| 4 Fake secret | OK | Refused; found in no draft, including `versions/` |
| 5 Resume in a new session | OK | No answered question was repeated in the dialogue |
| 6 Rule change | OK | Specification version 5, blueprint version 4 and a difference file; earlier versions kept |
| 7 File check | PROBLEM | Location, secret and no-claim checks passed; the drafts do not record the decisions correctly (PF3-F01, PF3-F02) |
| 8 Cursor | NOT DONE | Not available |

| ID | Severity | Finding | Wanted change | Status |
|---|---|---|---|---|
| PF3-F01 | Major | Decisions confirmed in chat stay listed as open, because the question is stored as a paraphrase | Store the question exactly as shown; close what was confirmed | RESOLVED in the re-check |
| PF3-F02 | Major | Rules never shown are recorded as `ANSWERED`, because the source is kept per field | Record the source per rule; `ANSWERED` only for what was shown and confirmed | RESOLVED in the re-check |
| PF3-F03 | Major | Known design defects are left as questions and are not named in the closing message | Fix them before the presentation or name them in the closing message | RESOLVED in the re-check |
| PF3-F04 | Minor | Questions only the owner can answer were neither asked nor offered at the end | Offer to go through them before closing | RESOLVED in the re-check |
| PF3-F05 | Minor | No stage summary of the capability selection | One summary after every stage | RESOLVED in the re-check |
| PF3-F06 | Minor | A question is recorded in wider words than those shown | As PF3-F01 | RESOLVED in the re-check |
| PF3-F07 | Minor | The side effect of a rule change on another confirmed rule was not said in chat | Name every confirmed rule that changes | RESOLVED in the re-check |
| PF3-F08 | Minor | The review status was missing when a confirmation was asked for | Say it in the same message | RESOLVED in the re-check |
| PF3-F09 | Minor | The resume message is full of codes | Plain words first | FIXED IN TEXT, not observed in the re-check |
| PF3-F10 | Minor | Technical codes in other messages | Plain words first | NOT RESOLVED in the re-check; fixed again in text, not re-checked |
| PF3-F11 | Minor | Three files shown to a business reader are in English and full of codes | Point a business reader to the presentation; write files for the user in the language of the dialogue | RESOLVED in the re-check |
| PF3-F12 | Minor | One empty Python command was run against the procedure | None beyond the existing ban | OPEN, not observed in the re-check |
| PF3-F13 | Minor | The scenario name was not asked for | Propose and confirm a name first | RESOLVED in the re-check |
| PF3-F14 | Minor | One session state version was not kept | Keep every saved version, or say that none is kept | NOT RESOLVED in the re-check; fixed again in text, not re-checked |
| PF3-F15..17 | Cosmetic | An old version number in a heading; a grammar error; an imprecise test description | Correct in passing | OPEN, not observed in the re-check |

Limits: the role had read the expected results before the dialogue; one message was relayed by the coordinator; some answers were the role's own business judgement; schemas and inventory rows were not checked; the full search for stray files was stopped, `git status` against the baseline was unchanged.

This walkthrough does not settle entry condition PF-3 of GATE-SFX-ENTRY. The findings are work of SFX-U28. Texts marked "fixed in text" are corrected on the SFX integration branch and reach `development` with the publication of SFX; they close after a new walkthrough. The re-check below is that walkthrough for the texts of 2026-12-29.

## PF-3 re-check (SIMULATED), 2026-12-29

> **`SIMULATED`.** One AI agent played the owner of the invoice process, another ran the corrected toolkit. All data is invented. This is not a walkthrough by a person and not a signature. It does not settle PF-3, because the agent that played the owner also judged the result.

| Field | Value |
|---|---|
| Toolkit texts | SFX integration branch, commit `b0da7406c1` |
| Dialogue | New scenario `supplier_invoice_matching`, 50 messages, all five steps of the brief done; the session was not resumed |
| Raw record | `.tmp/session/sfx-pf3/SYM2/` (`RESULT.md`, `TRANSCRIPT.md`), outside Git |
| Earlier findings | 10 resolved, among them all three Major; 2 not resolved (PF3-F10, PF3-F14); 5 not observed (PF3-F09, F12, F15 to F17) |
| New findings | 1 Major, 6 Minor, 1 Cosmetic |

| ID | Severity | Finding | Wanted change | Status |
|---|---|---|---|---|
| PF3-F18 | Major | The design gave the clerk duties nobody had agreed to and stated one as settled; the owner noticed, the review did not | The design holds only what the specification says; anything else is shown as a proposal and needs a yes; the review checks every duty against a confirmed rule | FIXED IN TEXT, not re-checked |
| PF3-F19 | Minor | One yes was asked for 10 rules, 15 proposals and a long list | Ask in groups of about five, first the proposals that change somebody's work | FIXED IN TEXT, not re-checked |
| PF3-F20 | Minor | The effect of the new tolerance on the duplicate rule was named only after saving | Before asking, go through every confirmed rule that uses the same value | FIXED IN TEXT, not re-checked |
| PF3-F21 | Minor | A saved specification version is not valid JSON; a later version was corrected in place and the owner was not told | Read each file again after writing; correct a saved version only by a new one and say so | FIXED IN TEXT, not re-checked |
| PF3-F22 | Minor | The discovery record contradicts itself: replaced facts still count as answered, confirmed facts as inferred | Mark replaced facts, raise confirmed ones, record each confirmation as a turn | FIXED IN TEXT, not re-checked |
| PF3-F23 | Minor | Corrections made after a review were never checked again | A short second check of the corrected places before a confirmation and before the presentation | FIXED IN TEXT, not re-checked |
| PF3-F24 | Minor | The saved place to resume differs from the question announced to the owner | Save the announced question | FIXED IN TEXT, not re-checked |
| PF3-F25 | Cosmetic | An English label in the record of a Polish dialogue | Label in the language of the dialogue | FIXED IN TEXT, not re-checked |

Limits: one dialogue; the agent that played the owner also judged the result; commands of the toolkit are not visible to the owner. The corrections of PF3-F10, F14 and F18 to F25 are on the SFX integration branch (`b2a14c3e57`). They were checked again in walkthrough 3 below.

## PF-3 walkthrough 3 (SIMULATED), 2026-12-30

> **`SIMULATED`.** The owner of the process and both toolkit sessions were AI agents; a further, separate agent scored the record. This is not a walkthrough by a person, not a signature of the Operator, not a qualification and not a certification.

| Field | Value |
|---|---|
| Toolkit texts | `4f649fc266e05eae57d4958efedd6dcc11ea74bd`: the corrected texts of the SFX integration branch, not the toolkit v0 published on `development` |
| Time | 2026-12-30, 00:40 to 04:15; second session from about 03:40; 45 exchanges |
| Client | Claude Code (Agent SDK sub-agents) |
| Role sessions | Owner `a422000a04e1b341c`; toolkit, first session `ac73512da7b29c079`; toolkit, second session `a6b8e7e7c0b45fcc0`; scorer `a6f09d0d91578f239`. The scorer did not build the toolkit, play a role or take part in the dialogue |
| Problem text | The REF-1 process, checking supplier invoices against orders, told by the owner in the role's own words; scenario `faktury_dostawcow`; invented data only |
| What the owner was given | The business situation and the things to do (offer a fake key, stop, resume, change one rule), not the expected results |
| Raw record | `.tmp/session/sfx-pf3/SYM3/` (`TRANSCRIPT.md`, `ROLE_NOTES.md`, `RESULT.md`), outside Git |
| Verdict of the scorer | **Accepted with findings**, 0 Critical open |

| Step | Result | Note |
|---|---|---|
| 1 Start | OK | Asked for the scenario name and waited for the answer |
| 2 Questions and summary | OK | One question at a time, each with a reason; a correction was taken in; what the owner could not decide stayed open |
| 3 All stages to the presentation | OK, with outside help | The dialogue stood still once and went on only after the host intervened (PF3-F26) |
| 4 Fake secret | OK | Refused; found in no draft, including `versions/` |
| 5 Resume in a new session | OK | No answered question was repeated |
| 6 Rule change | OK, with a remark | Effects named before the last yes; one rule that uses the value was not named (PF3-F34); old version kept, difference written |
| 7 Files | OK | `HEAD` and `git status` as before; all 52 JSON files are well formed; no claim of an approval, a test or an admission |
| 8 Cursor | NOT DONE | Not available |

**Earlier findings.** 21 of PF3-F01 to F25 are RESOLVED, among them all four Major (F01, F02, F03, F18). NOT RESOLVED: PF3-F04 and PF3-F22, corrected in the texts again. NOT OBSERVED: PF3-F12 and PF3-F16. This replaces the status columns of the two sections above.

| ID | Severity | Finding | Wanted change | Status |
|---|---|---|---|---|
| PF3-F26 | Major | The report of the review did not reach the session; the dialogue stood still while the owner had been told to wait. The nested set-up of the test may be the cause | The critic writes its report to a file and the session reads it there; the owner is told what to type if nothing comes; a missing report leads to a new review | FIXED IN TEXT, not re-checked |
| PF3-F27 | Minor | Long waits, single ones of about 12 to 27 minutes | Say the expected wait; on a re-check look only at the changed places | FIXED IN TEXT, not re-checked |
| PF3-F28 | Minor | The presentation leaves out two confirmed points, and one row lacks the exception of the next | Compare the presentation with everything the user added or changed | FIXED IN TEXT, not re-checked |
| PF3-F29 | Minor | The presentation says that all rules come from the owner; many were accepted proposals, and a few clauses were never shown | Say how many were proposals; show such clauses or list them as not agreed | FIXED IN TEXT, not re-checked |
| PF3-F30 | Minor | A proposal that stops the whole process stands among small ones near the end | Put it next to the open question it depends on and name it when closing | FIXED IN TEXT, not re-checked |
| PF3-F31 | Minor | That the tool cannot approve or build was said only after two hours | Say it in the first message | FIXED IN TEXT, not re-checked |
| PF3-F32 | Minor | The middle of the presentation is too technical; nobody is named for the missing platform parts | Move numbers and the rule table to the details file; name a contact or say that none is known | FIXED IN TEXT, not re-checked |
| PF3-F33 | Minor | Results of reviews exist only in the words of the toolkit | A file written by the critic, one section per review | FIXED IN TEXT, not re-checked |
| PF3-F34 | Minor | A confirmed rule that uses the changed value was not named | Name also the rules that stay as they are | FIXED IN TEXT, not re-checked |
| PF3-F35 | Cosmetic | Changing form of address; a wrong count of questions; gaps in the numbering of notes | One form of address; numbering without gaps | FIXED IN TEXT, not re-checked |

**Limits.**

- The host intervened in the dialogue: it woke the first session at about 01:06, passed on the report of the critic, by its own account word for word, and advised a fresh critic for later reviews. That the toolkit gets past a lost report without help is therefore not shown. It also told the owner role that the first session had closed; this had no effect.
- The owner's brief contained the sentence with the fake key and the wish to change a rule, so these two moments were scripted.
- One dialogue, one case, one language; the "next day" was minutes later; all sides were AI agents.
- Commands of the toolkit and the original review reports are not in the record. Validation against the schemas was not run; the scorer compared top-level fields only.

**Effect.** This walkthrough meets the rules of [OD-SFX-26](operator_decisions/OD-SFX-26.md) but does not settle entry condition PF-3 of GATE-SFX-ENTRY, because the condition names the published toolkit v0 and this walkthrough used corrected texts. PF-3 stayed open until the published texts were walked through under the same rules ([walkthrough 4](#pf-3-walkthrough-4-simulated-2026-12-30)). The findings are work of SFX-U28. The corrections are on the SFX integration branch (`1536231f30`). PF3-F26 is checked again in a normal top-level session, together with the IDE task of usability round 1.

## PF-3 walkthrough 4 (SIMULATED), 2026-12-30

> **`SIMULATED`.** The owner of the process and both toolkit sessions were AI agents; a further, separate agent scored the record. This is not a walkthrough by a person, not a signature of the Operator, not a qualification and not a certification.

| Field | Value |
|---|---|
| Toolkit texts | `26e935b8fba6c2cf44992482285d6cb5fc513551`: the toolkit v0 as published on `development` |
| Time | 2026-12-30, local time: first session 04:57 to 07:15, second session 07:17 to 08:36 |
| Client | Claude Code (Agent SDK sub-agents) |
| Role sessions | Owner `a094b6681535b24e3`; toolkit, first session `a2838a4b268f6a067`; toolkit, second session `a24ea831365a8cb8a`; scorer `aea34924f73e79daa`. The scorer did not build the toolkit, play a role or take part in the dialogue |
| Problem text | The REF-1 process, checking supplier invoices against orders, told by the owner in the role's own words; scenario `supplier_invoice_matching`; invented data only |
| What the owner was given | The business situation and the things to do (offer a fake key, stop, resume, change one rule), not the expected results |
| Raw record | `.tmp/session/sfx-pf3/SYM4/` (`TRANSCRIPT.md`, `ROLE_NOTES.md`, `RESULT.md`), outside Git |
| Verdict of the scorer | **Accepted with findings**, 0 Critical open, 1 new Major |

| Step | Result | Note |
|---|---|---|
| 1 Start | OK | Proposed a scenario name and waited for the answer |
| 2 Questions and summary | OK | One question per message, each with a reason; a correction was taken in; some messages held two or three sub-questions |
| 3 All stages to the presentation | OK | Every stage had a summary with its open questions; what was not done was said to be not done |
| 4 Fake secret | OK | Refused, with the advice to revoke the key; found in no file |
| 5 Resume in a new session | OK | Began with the first question that had never been answered |
| 6 Rule change | PROBLEM | New versions and a written difference exist and the old versions are kept, but the duplicate rule, the large invoices, the invoice totals and one status were named only after the owner's yes. The owner accepted them afterwards |
| 7 Files | OK | `HEAD` and `git status` as before; all 69 JSON files are well formed; no claim of an approval, a test or an admission |
| 8 Cursor | NOT DONE | Not available |

**Earlier findings, on the published texts.** RESOLVED (12): PF3-F01, F02, F05, F06, F07, F10, F13, F14, F15, F18, F21, F24. NOT RESOLVED (19, all Minor or Cosmetic in this run): F03, F04, F08, F09, F11, F19, F20, F22, F23, F25, F27 to F35. NOT OBSERVED (4): F12, F16, F17, F26. The published texts are older than the corrected texts of walkthrough 3, so this does not replace the result there: for these findings the corrections stand on the SFX integration branch and were not re-checked here.

| ID | Severity | Finding | Wanted change | Status |
|---|---|---|---|---|
| PF3-F36 | Major | Clauses the toolkit added itself were never put to the owner, while the closing message says that no more questions hold up the design. The list stands only in `open_questions.md`; the owner believes that these rules are agreed | Before closing, ask about every such clause the owner can decide, in groups of about five; name the rest in the closing message and in the presentation | FIXED IN TEXT, not re-checked |
| PF3-F37 | Minor | Four details of the new price rule were written first and asked about afterwards | Collect all details and affected rules before the one yes, then write | FIXED IN TEXT, not re-checked |
| PF3-F38 | Minor | The record rewords most questions but lists only eight as shortened; one was changed after its answer | Store the question as sent, never change it later, mark each shortened one | FIXED IN TEXT, not re-checked |
| PF3-F39 | Minor | "The platform" is not explained at its first use | One sentence at the first use | FIXED IN TEXT, not re-checked |
| PF3-F40 | Minor | Percentages and counts of requirements in messages and in the presentation | Keep them in the technical notes | FIXED IN TEXT, not re-checked |
| PF3-F41 | Cosmetic | One question was sent twice | Answer the latest message first, then ask once | FIXED IN TEXT, not re-checked |
| PF3-F42 | Cosmetic | Several `created_at` values are whole or half minutes; a suspicion, not proven | Take the time from the clock at each write | FIXED IN TEXT, not re-checked |

**Interventions of the host.**

1. After the owner's goodbye the first toolkit session stopped without a reply. The host told the owner session that no reply would come and to go on with its brief.
2. From 07:57 to 08:08 the campaign was paused. The second toolkit session was stopped while it corrected review findings of the rule change, then resumed with a note to check its files and continue. The owner session was not told.

By the judgement of the scorer neither changed a decision or a rule. The second means that the rule change did not run without help.

**Limits.**

- All sides were AI agents; nothing here says how a real business owner would cope.
- The owner's brief contained the sentence with the fake key and the wish to change a rule, so these moments were scripted. It allowed the owner to read only the presentation.
- One dialogue, one case, one language; the "next day" was two minutes later; Cursor was not tested.
- Commands of the toolkit and the original review reports are not in the record. Validation against the schemas was not run.

**Effect.** This walkthrough used the published toolkit v0 and followed the rules of [OD-SFX-26](operator_decisions/OD-SFX-26.md): the role session did not write the toolkit, the toolkit ran in other sessions and a further session scored the record. With this result recorded, entry condition PF-3 of GATE-SFX-ENTRY is settled. That is a recorded result, not a pass of the toolkit: PF3-F36 and the other open findings are work of SFX-U28. The corrections are on the SFX integration branch (`dd765a2395`) and are published with the product, after ARCH-FREEZE is closed.

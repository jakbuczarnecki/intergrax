# W7 freeze decisions - DRAFT for the Operator and Architect

Working draft. Rows marked **DECIDED** record a decision whose authoritative record is in
`AHS_W7_01_MEASUREMENT_PROTOCOL.md` (section "Approval and freeze"); this file grants no approval itself. On
2026-12-27 the model, the price table pin, the surfaces question, the run-order and bootstrap seeds, the
tokens-per-execution ceiling, the agent under test and the holders of the evaluator and custodian roles were
decided. Every other row stays open
unless it cites the 2026-12-14 approval or the delegated decisions of 2026-12-27 in [`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md). An open value takes effect only when it is written into the protocol
body and approved. The protocol is not frozen and no run is authorized.

## Pins (section 6)

| Pin | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| Model id and revision (**DECIDED** 2026-12-27; protocol section 6 and "Approval and freeze") | Architect; a new vendor is reserved to the Operator | Chosen, candidate 1: provider `claude`, model id `claude-haiku-4-5-20251001`, revision `20251001`. Not chosen: candidate 2, described under "Model candidates" | Both are dated ids with a priced route. `gpt-4.1-mini`, recommended before, shuts down on 2027-01-14 with its dated snapshots | None; recorded |
| Temperature, output tokens | Architect | 0 and 4096 (already approved, 2026-12-14) | Keep the approval | None; it only needs to be in the body |
| Price table pin (**DECIDED** 2026-12-27; protocol section 6 and "Approval and freeze") | Architect | `configs/pricing/model_price_table.json`, `price_ref` `INTERGRAX-MODEL-PRICES-v4-2026-12-26`, digest `8d786cbfdd89bdad15662a821d1a9d6ead128e89e38d65a9789bb683bd92d405`; row `claude:claude-haiku-4-5-20251001` 0.001 / 0.005 USD per 1k (candidate 2: `openai:gpt-5.4-mini-2026-03-17` 0.00075 / 0.0045) | The product pin the accounting owner already enforces | None; recorded |
| Dataset digests (acquisition, search, holdout) (**FILLED** 2026-12-27; protocol section 6 and "Approval and freeze"; a record of fact, not an approval of the tasks) | Custodian supplies, Architect records | Filled from `W7_HOLDOUT_CUSTODY_RECORD.md`: acquisition `sha256:ec73ae865d135ec582ba39075720af44cf7172acee3515eb91e8b1e39ff8ada4`, search `sha256:0e643744c61436d9de3284b8389c1b162ea306c7ea2d382fbdb43997d4c1326a`, holdout `sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b` | Same digest code as the run; acquisition and search recomputed with `ahe_w7 validate`, holdout published by the custodian and recomputed at the release | None; recorded. Known weaknesses: section 5 of the custody record |
| Run-order seed (**DECIDED** 2026-12-27; protocol section 6 and "Approval and freeze") | Architect | 7001 | Any recorded constant; fixed before the holdout exists to anyone who runs it | Arm order could be chosen after seeing data |
| Bootstrap seed (**DECIDED** 2026-12-27; protocol section 6 and "Approval and freeze") | Architect | 20260701 | The value the dossier code already uses; the campaign refuses another one | Intervals not reproducible from the record |
| Tokens per execution ceiling (campaign manifest) (**DECIDED** 2026-12-27; protocol section 5.5 and "Approval and freeze") | Architect | 23000 | 2 700 executions x 23 000 stays under the 63 M cap | Unmeasured executions have no bound to be charged at |
| Code SHA (W7-PIN) | Architect | The `development` commit after the gaps below are closed and the policy 6.1 items are accepted | A pin taken earlier means a second protocol version | No run |

## Roles (section 7)

| Role | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| Independent evaluator (**DECIDED** 2026-12-27 as to who holds it; protocol section 7 and "Approval and freeze") | Architect | Chosen: a separate agent session, started by the campaign orchestrator at the freeze. Recommendation not followed: a named person who wrote no AHE code, candidate, record or rubric and does not operate the campaign; not an agent session | Reason of the recommendation not followed: requirements 1 to 3. Limits of the choice: protocol section 7 | Session id and independence statement are still owed; evidence cannot be accepted without them (H7) |
| Holdout custodian (**DECIDED** 2026-12-27 as to who holds it; protocol sections 6 and 7 and "Approval and freeze") | Architect | Chosen: a separate agent session, `local_b3bf6194-2ff4-4e09-a16b-b836c404a4f3` ("w7-custodian"). Recommendation not followed: a second such person, different from the evaluator; authors or accepts the tasks and keeps the access log | Reason of the recommendation not followed: requirement 2. The two roles remain two different principals; limits: protocol section 7 | None for the custodian: independence statement and holdout digest are recorded (2026-12-27, `W7_HOLDOUT_CUSTODY_RECORD.md`); the release is still to come |

## Also needed before a measured run

| Item | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| LAB host (agent registry, scenario dispatch, safety evaluator, W2 wiring) | Delivered by AHS-W7-02; its offline tests pass with fake adapters, no live call made | Verify with the chosen model before W7-PIN. The port is composed with `production_mode=False`; the search runs without the W3 selection and validation (finding A-1; protocol section 5.1a) | An unverified path can spend without producing evidence | Pin covers unverified code |
| W2 limit of root executions per search | Delivered by AHS-W7-02 | 120 = (1 + 3) x 30 dataset tasks; 3 candidates per search unchanged | The planned search fits the bound | None |
| Agent under test and plan topology (protocol 5.1a) (**DECIDED** 2026-12-27; protocol section 5.1a and "Approval and freeze") | Architect | Accept the three-role LAB agent: two independent specialists and one composition, pinned planner | Both admitted surfaces can act on it; limitations are listed in 5.1a, including `concat` against exact-match success rules | Results cannot be interpreted |
| Measure on the present surfaces, or admit a further surface first (protocol section 4 rule 4) (**DECIDED** 2026-12-27; protocol section 4 rule 4 and "Approval and freeze") | Architect | Chosen: measure the present surfaces. Not chosen: admit a further surface first. Known consequence: T3 is almost certainly not met | Measure now: T3 has an expected difference of zero when both searching arms select `last_wins` (a blind draw contains it with probability 34/35), and T2 reflects the output format on exact-match tasks. Admit a surface first: a separate admission decision (AHS-W5-03), implementation work and a new protocol digest before any measurement | None; recorded |
| Root execution per scenario (AHS-XP-01 record) (**DECIDED** 2026-12-27 under delegation, **conditional, not yet in force**; [`AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md`](../ahe_w2/AHS_W2_06_AND_ROOT_FANOUT_ACCEPTANCE_RECORD.md)) | Execution owner; decided by the campaign orchestrator under the Operator's delegation, the Operator not asked | Accepted (LAB): separate roots, no child work | Repairs of B-1 and B-2 merged by `e774774a36`; in force from the moment `ahe-integration` contains that merge | No measured run until then |
| Acceptance of AHS-W2-06 (**DECIDED** 2026-12-27 under delegation; same record) | Campaign orchestrator under the Operator's delegation, the Operator not asked | Accepted (LAB) with the listed findings | Review verdict PASS_WITH_FINDINGS, no tests run by the reviewer | None; recorded. Attestation of effective model settings stays open with the Execution owner |
| Skipped Claude usage-pricing test (`test_ahs_w7_lab_host_path.py:388`), a step before the freeze | Campaign orchestrator | Run it with the `llm-anthropic` extra before the freeze | It was skipped in the final run of the repairs: the `anthropic` package was missing | Pricing of the Claude adapter usage stays unverified |
| Task class names (section 1) (**SETTLED** 2026-12-14: the approval recorded in protocol "Approval and freeze" covers every value marked PROPOSED, including the names) | Architect | `multi_step_workflow`, `tool_selection`, `policy_constrained_action` | The approved names written as tags; the class-fit check on search only still applies | A class that fails the check is replaced before freezing |

## Model candidates (**DECIDED** 2026-12-27: candidate 1)

Candidate 1 is chosen (protocol section "Approval and freeze"); candidate 2 is the option not chosen. Vendor pages were read on 2026-12-26; no live call was made.

OpenAI deprecations page (https://developers.openai.com/api/docs/deprecations): `gpt-4.1`, `gpt-4.1-mini`, `gpt-4o` and `gpt-4o-mini`, including their dated snapshots, shut down on 2027-01-14.

| Fact | Candidate 1 | Candidate 2 |
|---|---|---|
| Provider slug, model id | `claude`, `claude-haiku-4-5-20251001` | `openai`, `gpt-5.4-mini-2026-03-17` |
| USD per 1M tokens in / out | 1 / 5 | 0.75 / 4.5 (standard tier) |
| Price source | https://platform.claude.com/docs/en/models/haiku-4-5/overview | https://developers.openai.com/api/docs/pricing (price of the model, not of the snapshot separately) |
| Lifetime | Active (legacy); retirement "not sooner than October 15, 2026". That date has passed, so a retirement can be announced with at least 60 days' notice | No shutdown date stated |
| Temperature 0 | Rejected at non-default values on Claude 4.7 and later models and removed for every model in API version `2026-10-21` (https://platform.claude.com/docs/en/about-claude/model-deprecations). The installed SDK (`anthropic` 0.76.0) sends `anthropic-version: 2023-06-01` and the adapter does not override it, so Haiku 4.5 should accept temperature 0 (inferred, not tried in a live call) | Support not stated on the model page; the reasoning guide tells users to remove `temperature` and `top_p` for `gpt-5.4`. In the code, `generate_messages` of the OpenAI Responses adapter does not send `temperature`, so the pinned 0 would not be applied |

## Spend arithmetic

Caps are unchanged: 311 USD and 63 M tokens.

| All 63 M tokens at | Candidate 1 | Candidate 2 |
|---|---|---|
| input rate | 63 USD | 47.25 USD |
| output rate (worst case) | 315 USD | 283.50 USD |

The worst case of candidate 1 exceeds the 311 USD cap by 4 USD. The cap then stops the run before the token cap is reached, and the partial result is reported. For candidate 2 the token cap is reached first.

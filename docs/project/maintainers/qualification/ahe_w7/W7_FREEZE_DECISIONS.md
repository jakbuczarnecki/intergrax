# W7 freeze decisions - DRAFT for the Operator and Architect

Draft only. It records no approval, pins nothing and does not change the protocol body (sections 6 and 7 of
`AHS_W7_01_MEASUREMENT_PROTOCOL.md`). Each value takes effect only when it is written into the protocol
body (a new digest) and approved.

## Open pins (section 6)

| Pin | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| Model id and revision (**PENDING** Operator choice) | Architect; a new vendor is reserved to the Operator | Candidate 1: provider `claude`, model id `claude-haiku-4-5-20251001`, revision `20251001`. Candidate 2 is described under "Model candidates" | Both are dated ids with a priced route. `gpt-4.1-mini`, recommended before, shuts down on 2027-01-14 with its dated snapshots | No freeze, no run |
| Temperature, output tokens | Architect | 0 and 4096 (already approved) | Keep the approval | None; it only needs to be in the body |
| Price table pin | Architect | `configs/pricing/model_price_table.json`, `price_ref` `INTERGRAX-MODEL-PRICES-v4-2026-12-26`, digest `8d786cbfdd89bdad15662a821d1a9d6ead128e89e38d65a9789bb683bd92d405`; row `claude:claude-haiku-4-5-20251001` 0.001 / 0.005 USD per 1k (candidate 2: `openai:gpt-5.4-mini-2026-03-17` 0.00075 / 0.0045) | The product pin the accounting owner already enforces; the body still says PENDING | Cost is not measurable and admission blocks |
| Dataset digests (acquisition, search, holdout) | Custodian supplies, Architect records | Output of `ahe_w7 validate` on the authored partitions | Same digest code as the run | Contamination cannot be ruled out; no run |
| Run-order seed | Architect | 7001 | Any recorded constant; fixed before the holdout exists to anyone who runs it | Arm order could be chosen after seeing data |
| Bootstrap seed | Architect | 20260701 | The value the dossier code already uses; the campaign refuses another one | Intervals not reproducible from the record |
| Tokens per execution ceiling (campaign manifest) | Architect | 23000 | 2 700 executions x 23 000 stays under the 63 M cap | Unmeasured executions have no bound to be charged at |
| Code SHA (W7-PIN) | Architect | The `development` commit after the gaps below are closed and the policy 6.1 items are accepted | A pin taken earlier means a second protocol version | No run |

## Roles (section 7)

| Role | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| Independent evaluator | Architect | A named person who wrote no AHE code, candidate, record or rubric and does not operate the campaign; not an agent session | Requirements 1 to 3 | Evidence cannot be accepted (H7) |
| Holdout custodian | Architect | A second such person, different from the evaluator; authors or accepts the tasks and keeps the access log | Requirement 2 | Holdout digest cannot be published; no run |

## Also needed before a measured run

| Item | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| LAB host (agent registry, scenario dispatch, safety evaluator, W2 wiring) | Delivered by AHS-W7-02; its offline tests pass with fake adapters, no live call made | Verify with the chosen model before W7-PIN. The port is composed with `production_mode=False` | An unverified path can spend without producing evidence | Pin covers unverified code |
| W2 limit of root executions per search | Delivered by AHS-W7-02 | 120 = (1 + 3) x 30 dataset tasks; 3 candidates per search unchanged | The planned search fits the bound | None |
| Agent under test and plan topology (protocol 5.1a) | Architect | Accept the three-role LAB agent: two independent specialists and one composition, pinned planner | Both admitted surfaces can act on it; limitations are listed in 5.1a, including `concat` against exact-match success rules | Results cannot be interpreted |
| Measure on the present surfaces, or admit a further surface first (protocol section 4 rule 4) (**PENDING**) | Architect | Orchestrator's recommendation: measure the present surfaces. Known consequence: T3 is almost certainly not met | Measure now: T3 has an expected difference of zero when both searching arms select `last_wins` (a blind draw contains it with probability 34/35), and T2 reflects the output format on exact-match tasks. Admit a surface first: a separate admission decision (AHS-W5-03), implementation work and a new protocol digest before any measurement | No freeze with a known meaning of T2 and T3 |
| Root execution per scenario (AHS-XP-01 record) | Execution owner | Confirm: separate roots, no child work | Delivered, not yet confirmed | Evidence may not be accepted |
| Task class names (section 1) | Architect | `multi_step_workflow`, `tool_selection`, `policy_constrained_action` | The proposed names as tags; confirm by the class-fit check on search only | Tasks authored under tags that may change |

## Model candidates (**PENDING**: no model is chosen)

Orchestrator's recommendation: candidate 1. It is not a decision. Vendor pages were read on 2026-12-26; no live call was made.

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

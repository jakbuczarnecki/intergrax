# W7 freeze decisions - DRAFT for the Operator and Architect

Draft only. It records no approval, pins nothing and does not change the protocol body (sections 6 and 7 of
`AHS_W7_01_MEASUREMENT_PROTOCOL.md`). Each value takes effect only when it is written into the protocol
body (a new digest) and approved.

## Open pins (section 6)

| Pin | Who decides | Recommended | Reason | Cost of leaving it open |
|---|---|---|---|---|
| Model id and revision | Architect; a new vendor is reserved to the Operator | provider `openai`, model id `gpt-4.1-mini` (the priced id), revision = one dated snapshot, never an alias | Already integrated and priced; 63 M tokens at its output rate is about 101 USD, inside the 311 USD cap | No freeze, no run |
| Temperature, output tokens | Architect | 0 and 4096 (already approved) | Keep the approval | None; it only needs to be in the body |
| Price table pin | Architect | `configs/pricing/model_price_table.json`, `price_ref` `INTERGRAX-MODEL-PRICES-v3-2026-12-13`, digest `e47ef905754082e73da2f07b7d87e75fbd987b8d616a5bc8d2162e312fa915f4`; row `openai:gpt-4.1-mini` 0.0004 / 0.0016 USD per 1k | The product pin the accounting owner already enforces; the body still says PENDING | Cost is not measurable and admission blocks |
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
| LAB host (agent registry, scenario dispatch, safety evaluator, W2 wiring) | Delivered by AHS-W7-02; tests not yet run | Verify in phase B before W7-PIN. The port is composed with `production_mode=False` | An unverified path can spend without producing evidence | Pin covers unverified code |
| W2 limit of root executions per search | Delivered by AHS-W7-02 | 120 = (1 + 3) x 30 dataset tasks; 3 candidates per search unchanged | The planned search fits the bound | None |
| Agent under test and plan topology (protocol 5.1a) | Architect | Accept the three-role LAB agent: two independent specialists and one composition, pinned planner | Both admitted surfaces can act on it; limitations are listed in 5.1a, including `concat` against exact-match success rules | Results cannot be interpreted |
| Measure on the present surfaces, or admit a further surface first (protocol section 4 rule 4) | Architect | Not stated here | Measure now: T3 has an expected difference of zero when both searching arms select `last_wins` (a blind draw contains it with probability 34/35), and T2 reflects the output format on exact-match tasks. Admit a surface first: a separate admission decision (AHS-W5-03), implementation work and a new protocol digest before any measurement | No freeze with a known meaning of T2 and T3 |
| Root execution per scenario (AHS-XP-01 record) | Execution owner | Confirm: separate roots, no child work | Delivered, not yet confirmed | Evidence may not be accepted |
| Task class names (section 1) | Architect | `multi_step_workflow`, `tool_selection`, `policy_constrained_action` | The proposed names as tags; confirm by the class-fit check on search only | Tasks authored under tags that may change |

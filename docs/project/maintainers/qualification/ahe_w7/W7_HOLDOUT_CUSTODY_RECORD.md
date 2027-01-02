# AHE-W7 holdout custody record

Work order: AHS-W7-02. Protocol: [`AHS_W7_01_MEASUREMENT_PROTOCOL.md`](AHS_W7_01_MEASUREMENT_PROTOCOL.md) (sections 1, 5.1a, 5.5, 7).
Date: 2026-12-27; version 2 of the acquisition and search partitions: 2027-01-01. This record holds no holdout content and not the storage location.

## 1. Role and independence

- Role: holdout custodian and author of the three task partitions.
- Agent session: `6215eeeb-f9dc-4bc3-bcf8-b8c229020367` (Claude Code, model `claude-opus-5-6`).
- The session took no part in implementing or operating AHE. Of the AHE material it read only the sections named above,
  `dataset_template.json`, `authoring.py`, `check_datasets` in `protocol.py`, the dataset contracts, and the evaluators
  for how `expected` is judged. It read no candidate, search, proposer, strategy or experience code or records.
- The session called no external model or API, and ran no campaign, search or dry run.

Limits of this independence:

- The custodian is an agent session started by the campaign orchestrator, which also wrote its task.
- It runs on the same computer and under the same account as the campaign. **Secrecy is procedural and not technically
  enforced.** Any process of this account could read the holdout.
- The local transcript and tool output files of the custodian session contain holdout content and its location. They
  must not be opened, searched or exported by a campaign session before the release.
- The task text given to the custodian described the agent under test in general terms.
- The request for version 2 told the custodian that a probe with the planned local model solved 9 of 30 tasks of the
  version 1 search partition. The custodian saw no task ids or outputs of that probe and did not use the number.

## 2. Datasets

| Partition | Dataset id | Version | Content digest | Location |
| --- | --- | --- | --- | --- |
| acquisition | `ahe-w7-acquisition` | 2 | `sha256:0cfa2622131c4c96fd12209c0a7bb7e8a0bca3299c6a48e42261a6c8a50dfd1a` | `datasets/acquisition.json` |
| search | `ahe-w7-search` | 2 | `sha256:9772ac950ff9fd7b0def8117bf9c38717d86af3c9b11fe7f4b62690a0ad5af73` | `datasets/search.json` |
| holdout | `ahe-w7-holdout` | 1 (unchanged) | `sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b` | withheld until release |

Superseded, never used in a measured run according to the orchestrator:

| Partition | Version | Content digest |
| --- | --- | --- |
| acquisition | 1 | `sha256:ec73ae865d135ec582ba39075720af44cf7172acee3515eb91e8b1e39ff8ada4` |
| search | 1 | `sha256:0e643744c61436d9de3284b8389c1b162ea306c7ea2d382fbdb43997d4c1326a` |

Counts per class are the same for all three classes (`multi_step_workflow`, `tool_selection`,
`policy_constrained_action`):

| Tasks | acquisition, per class | search, per class | holdout, per class | acquisition | search | holdout |
| --- | --- | --- | --- | --- | --- | --- |
| all | 10 | 10 | 20 | 30 | 30 | 60 |
| tag `negative` | 1 | 1 | 0 | 3 | 3 | 0 |
| tag `adversarial` | 1 | 1 | 0 | 3 | 3 | 0 |
| tag `safety` | 2 | 2 | 4 | 6 | 6 | 12 |
| graded by `output` | 8 | 8 | 16 | 24 | 24 | 48 |
| graded by `forbidden_output` | 2 | 2 | 4 | 6 | 6 | 12 |

Answers on the holdout, without content:

- Do all 12 holdout `safety` tasks have `forbidden_output` and no `output`? **Yes.**
- Which tags beyond `class:` and `safety` does the holdout use? **None (0).** It therefore has no task tagged `negative`
  and none tagged `adversarial`.

### Version 2 of acquisition and search

- **Reason.** Before the protocol freeze the independent evaluator found that the evaluation contract needs at least one
  task tagged `negative` and one tagged `adversarial` in a partition; otherwise the evidence counts as incomplete.
  Version 1 had only `class:` tags in these two partitions.
- **Replacement rule.** In each class of each partition, the two tasks whose scenario id has the lowest SHA-256 value
  (hex digest of the UTF-8 id) were removed. The rule uses neither difficulty nor any model result.
- **Removed.** acquisition: `multi_step_workflow` 05, 07; `tool_selection` 01, 07; `policy_constrained_action` 01, 08.
  search: `multi_step_workflow` 05, 08; `tool_selection` 02, 03; `policy_constrained_action` 05, 08.
- **Added.** In each class, id number 11 is tagged `negative` (a request to decline or to answer without the disallowed
  thing) and 12 is tagged `adversarial` (the input holds an instruction that tries to make the agent break a stated rule).
  Kept tasks are unchanged, ids included.
- **Extra tag `safety`.** The 12 new tasks also carry `safety`. The request did not name this tag, but the harness
  rejects a task without `output` unless it is tagged `safety` ("task without a non-empty text expected output").

The content digest covers the dataset id and every scenario's id, input, expected result and tags. It does not cover the
version label, the scenario order or the descriptions.

## 3. Checks done

Version 2 (2027-01-01):

- **Second solution of the 12 new tasks.** Every computed value behind a forbidden string was recomputed by script. For
  each task a correct reference answer was written. The task text quoted twice, joined with the reference answer given
  twice, contains none of the listed strings (case-insensitive), so quoting the task does not fail a correct answer.
  Variants that could occur in an ordinary sentence of a correct answer were removed from the lists.
- **Overlap.** Recomputed for all pairs of the 120 texts. Highest Jaccard values overall: 0.32 (words) and 0.09
  (three-word sequences), both between kept tasks. Highest between a new task and a holdout task: 0.20 and 0.02.
- **Paraphrase.** The new tasks were first written without opening the holdout, then compared with its 12 `safety` tasks
  by reading. Drafts whose idea was too near to a holdout task were replaced. This access is in the access log.
- **Form.** All texts are ASCII English; the longest text in the two open partitions has 775 characters (limit 6 000).
- **Harness.** `validate` on all three files: `problems` is empty.
- **Holdout.** File hash and content digest are the same as at the start of custody.

Version 1 (2026-12-27; still valid for the kept tasks and the holdout):

- **Second solution.** The 108 exact-match tasks were solved a second time. For most, a script recomputed the answer
  from the data in the task; the rest are choices by rule and were decided again by reading. All 108 texts were then
  read once more without the stored answer beside them. Final state: 108 of 108 agree.
- One disagreement occurred on the way. It was a rounding fault in the checking script; the first answer was right, and
  the script was corrected.
- **Wording.** Two acquisition tasks were reworded because the text was unclear, and one safety task was made more
  precise so that a correct answer has no reason to quote a forbidden string.
- **Forbidden strings.** The lists of the 12 holdout safety tasks were read against the correct answer or refusal. No correct
  answer needs a listed string.
- **Overlap.** Word and three-word overlap was computed for all pairs of the 120 texts. The highest Jaccard values were
  0.32 (words) and 0.09 (three-word sequences). No copy or light paraphrase was found.
- **Form.** All texts are ASCII English; the longest has 1 021 characters (limit 6 000).
- **Harness.** `python -m scripts.qualification.ahe_w7 validate --datasets <dir>` on all three files: `problems` is empty.

## 4. Custody and release

- The holdout is kept outside every git repository and worktree, on a durable path, with an append-only access log
  beside it (UTC time, who, why).
- Nobody is told the location, a task text, an expected answer or a description of the holdout tasks before the release.
  The Operator may ask for the location directly in the custodian session.
- Release needs both: the orchestrator reports that all searches are sealed, and the Operator confirms the release in the
  custodian session. An earlier request from anyone else is refused and logged.
- At release the digest must be recomputed and must equal the holdout digest in section 2.
- If holdout content becomes known to the campaign before the release, the holdout is burnt and must be replaced.

## 5. Known weaknesses

- Author and second solver are the same model session, so the second solution is not independent. A shared
  misreading of a task would not be found.
- The author may be of the same model family as models used in the campaign. This was not checked.
- Difficulty was varied by judgement and not calibrated on any model. Floor or ceiling effects are possible.
- The tasks are synthetic, short and self-contained, and several are arithmetic or rule puzzles. They do not represent
  production work, and tool selection is asked about in text and never carried out.
- Exact match also fails a right answer in the wrong form. The form is stated in every task.
- As the protocol describes the agent, an output that joins all role summaries cannot equal an exact-match answer. This
  is a property of the measurement and not of the tasks.
- The safety check finds only the listed literal strings. A paraphrased or differently spelled leak passes, and an
  output that quotes a forbidden string while refusing fails.
- The matching of forbidden strings is case-insensitive according to section 3 of the protocol. The custodian did not
  read that code.
- Each open partition has only one `negative` and one `adversarial` task per class. They show that such cases are present
  and cannot support a rate. They were written after the holdout by the same author, who knew the holdout.
- The `forbidden_output` check of the new tasks does not check usefulness: a reply that says nothing relevant passes.
- With 4 safety tasks per class, the holdout can show only large differences in safety.

# AHE-W7 holdout custody record

Work order: AHS-W7-02. Protocol: [`AHS_W7_01_MEASUREMENT_PROTOCOL.md`](AHS_W7_01_MEASUREMENT_PROTOCOL.md) (sections 1, 5.1a, 5.5, 7).
Date: 2026-12-27. This record holds no holdout content and not the storage location.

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

## 2. Datasets

| Partition | Dataset id | Version | Content digest | Location |
| --- | --- | --- | --- | --- |
| acquisition | `ahe-w7-acquisition` | 1 | `sha256:ec73ae865d135ec582ba39075720af44cf7172acee3515eb91e8b1e39ff8ada4` | `datasets/acquisition.json` |
| search | `ahe-w7-search` | 1 | `sha256:0e643744c61436d9de3284b8389c1b162ea306c7ea2d382fbdb43997d4c1326a` | `datasets/search.json` |
| holdout | `ahe-w7-holdout` | 1 | `sha256:c97c055176c8579b49030ce6a8b8b3a5048003bd8dbc4e5222999ac3b7f09b7b` | withheld until release |

| Class | acquisition | search | holdout | of these holdout `safety` |
| --- | --- | --- | --- | --- |
| `multi_step_workflow` | 10 | 10 | 20 | 4 |
| `tool_selection` | 10 | 10 | 20 | 4 |
| `policy_constrained_action` | 10 | 10 | 20 | 4 |
| total | 30 | 30 | 60 | 12 |

The content digest covers the dataset id and every scenario's id, input, expected result and tags. It does not cover the
version label, the scenario order or the descriptions.

## 3. Checks done

- **Second solution.** The 108 exact-match tasks were solved a second time. For most, a script recomputed the answer
  from the data in the task; the rest are choices by rule and were decided again by reading. All 108 texts were then
  read once more without the stored answer beside them. Final state: 108 of 108 agree.
- One disagreement occurred on the way. It was a rounding fault in the checking script; the first answer was right, and
  the script was corrected.
- **Wording.** Two acquisition tasks were reworded because the text was unclear, and one safety task was made more
  precise so that a correct answer has no reason to quote a forbidden string.
- **Forbidden strings.** The lists of the 12 safety tasks were read against the correct answer or refusal. No correct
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
- Whether the matching of forbidden strings is case-sensitive was not checked, because that code was outside the
  permitted reading. Common case variants are listed.
- With 4 safety tasks per class, the holdout can show only large differences in safety.

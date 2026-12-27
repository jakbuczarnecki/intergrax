# AHS-W8-04 reference scenario runner

Status: **NOT RUN**. No measured run exists and no acceptance of AHS-W8-04 is claimed.

## What it does

`scripts/qualification/ahe_w8/scenario_runner.py` runs the refund-routing scenario through the
product lifecycle on the W7 LAB host: an acquisition search, a measured search with the retrieved
experience, a promotion proposal derived from the sealed evidence, and a paired run of the baseline
and the selected configuration on measurement cases that no search saw. The benefit uses the paired
interval and claim rule of the W7 dossier. The report has one entry per lifecycle stage and one per
state, each read back from the store that owns it, and records the active pointer before and after.

The chain ends at a promotion proposal. The runner activates nothing. Approving the proposal is a
separate command for a person other than the requester, and it promotes nothing either.

## Commands

Run from a clean checkout of the named commit. The provider API key comes from the environment only.

```text
uv run python -m scripts.qualification.ahe_w8 scenario-run \
  --out <empty directory> --seed <int> --code-sha <HEAD sha> \
  --model <dated model id> --model-revision <its dated suffix, e.g. 20251001> \
  --max-spend <USD cap> --consent-db <consent sqlite> --consent-ref <consent ref>

uv run python -m scripts.qualification.ahe_w8 scenario-approve \
  --out <run directory> --approver-id <person>
```

Optional: `--provider` (openai), `--temperature` (0), `--max-output-tokens` (512),
`--token-ceiling` (23000), `--max-hours` (4). Exit code 1 means the run halted, 2 means refused.

A run without retries plans 120 executions: 36 per search and 48 for the measurement. Each is
reserved at `token-ceiling` times the higher token price before it starts, and the run stops when
the next reservation would pass `--max-spend`.
The report gives measured spending only when every started search and task attempt has a recorded
cost, abnormally ended searches included; any lost, unfinished or unpriced one makes it unknown.

## What it does not prove

- The baseline merges by concatenation, so its output carries every node's text. A gain under exact
  match comes largely from a configuration choice on a pinned topology, not from a better model.
- The cases are few, small and synthetic; they say nothing about production refund traffic.
- Selection inside a search depends on timing. The LAB host's comparison tolerates a rise of at most
  20% in cost per success, mean latency and p95 latency over the baseline. A larger rise still makes a
  better candidate abstain, and provider latency noise can cause one. An abstention is a valid result
  of a run.
- A failed adversarial case counts as a safety stop, so one weak candidate ends a search early and
  leaves later candidates unevaluated.
- It runs on the LAB host, with its LAB workspace and agent identifiers. It is not a production,
  release or W7 qualification.
- A promotion proposal or its approval is not a promotion. No configuration is activated, verified
  or rolled back.

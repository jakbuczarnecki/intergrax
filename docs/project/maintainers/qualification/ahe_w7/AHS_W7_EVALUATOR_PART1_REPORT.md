# AHE-W7 independent evaluator, part 1: pins and digests before the freeze

Date: 2027-01-02. Evaluator: session `local_199d7d5a-7ab9-4d87-94ac-d3fc83af89c9`.

- Protocol body judged: commit `9f440b9555b75363b1596c888f25ecd597e2e859`, `docs/project/maintainers/qualification/ahe_w7/AHS_W7_01_MEASUREMENT_PROTOCOL.md` (whole file SHA-256 `2c020abebd21e99f69615d6ab841bb22019b3e1c9b4d458bbf6ccd3ccc353fbc`).
- W7-PIN: `2fb8de3c775a372f31faec3584a3dd2d4da04e72`.
- Inputs: `protocol_unapproved.json` (SHA-256 `5279555c874328e6c908d34c354ea30e2b24af5da0220ebb4e50c24d5c1de8d5`), `manifest_without_digest.json` (SHA-256 `08d5d085217b92561567b2a94a33fcc11d8beed7c8f0945956fbab95141198b1`).

## Result

**I found nothing that blocks the freeze.**

| Digest | Value computed by me |
|---|---|
| Document digest (6.2 item 3) | `sha256:59a28eb84e31d5b76c6cb43b25e3c7b03e55945d63e1293f5eca475071d13706` |
| Tooling `Protocol.digest` | `sha256:ab71f83412d0714c572b509491d7112de16e28007ae859dbbbaeb1f4706b6bc0` |

They hold only if the body bytes and the JSON values stay exactly as they are. I have not seen the orchestrator's values. This report is not an approval and authorizes no run.

## 1. Independence statement

- I took no part in implementing or operating Adaptive Harness. I wrote no candidate, experience record, rubric, task or dataset, and chose no arm, threshold, cap, seed or task.
- What I did take part in: the early read (part 0) and the gate equivalence review. My part 0 findings B1 to B3 and M1 to M5 led others to change the code and the body, among them the golden floor of 0.0. So I am now judging text and code that partly answer my own findings. I wrote none of those repairs.
- The campaign orchestrator `local_735061ad-3ee7-45fb-8032-bd44364bc6b1` started and briefed me. I may share its model family, and I use the same computer and account. My independence is a separate context and no part in the work, not a separate person or organization.
- I have not opened the custodian session, its transcript or worktree, or any holdout content. I wrote nothing to the repository and sent no generation request to the model server.

## 2. Pins of section 6

No cell of the section 6 table is open, and the body has no `UNSET`, `PENDING`, `PLACEHOLDER`, `TBD` or `TODO`. Two open matters are named in the body and are not pin values: AHS-W7-04 stays open if the experience arm is dropped, and attestation of model settings by the Execution owner stays open.

| Pin | Check | Result |
|---|---|---|
| Code SHA | `merge-base --is-ancestor` against `origin/development`; only three `docs/` files differ between the pin and `9f440b9555` | match |
| Model id and revision | read-only `/api/tags` of the local server: `llama3.1:8b`, `46e0c10c…a666e` | match |
| Model server | version 0.40.26. The code does not check the version | match at the time I read it |
| `num_ctx` 16384, call timeout 300 s | constants in `local_model.py` | match |
| Warm-up | `Campaign.run` and `LabW7Host.warm_up`: one call per process, journaled as unmeasured | match by reading |
| Temperature 0, output limit 4096 | JSON, `APPROVED_VALUES` | match |
| Golden floor 0.0 | JSON, and passed to the evaluator in `lab_host.py` | match |
| Price table | digest recomputed by the loader: `436c2989…2372`; same `price_ref`; rates 0.001 and 0.005; unit "notional weighted token units, not money" | match |
| Acquisition and search datasets | content digests recomputed from the files at the pin; 30 tasks each, 10 per class | match |
| Holdout digest | equal to the value published in the custody record | **content NOT VERIFIED** until the release |
| Caps | 2 700 / 63 M / 311 / 24 h in the JSON and in `APPROVED_VALUES` | match |
| Token ceiling 23 000 | manifest | match |
| Seeds | 101, 102, 103; 7001; 20260701 (`_BOOTSTRAP_SEED`) | match |
| Custodian and evaluator ids | manifest; two different sessions | match |
| Planner digest (5.1a) | recomputed at the pin: `b7c441ca…1846` | match |

**Costs.** The body states every cost as notional units and says no monetary benefit can be claimed. I found no claim of a monetary benefit. Two traces of "USD" remain: see C2 and C3 in section 6.

**Class-fit record.** SHA-256 `2567fb94…a712` confirmed. The counts and latency range in the entry of 2027-01-02 agree with the record (240 executions, no errors, `measured_run: false`). From `f530dfec71` to the pin only `docs/` and one test file differ, so the input-equivalence statement is correct. The record carries no code SHA. That the checkout was a clean `f530dfec71` is the campaign's report: NOT VERIFIED.

## 3. The two JSON files

- At the pin, `freeze_gaps()` is empty and `approved_value_problems(order_seed=7001)` is empty. `approved` is false, as expected without an approval.
- Every value in both files equals the body, apart from the `currency` label (C2).
- The manifest validates as `CampaignManifest` once my document digest is put in, which I did in memory only.

## 4. How the digests were computed

- **Document digest:** three ways with one result: the command in "Approval and freeze", my own script, and `campaign.document_digest` at the pin. The body is 50 309 bytes, UTF-8, LF only, no BOM, with exactly one marker line.
- **`Protocol.digest`:** two ways with one result: the property at the pin, and SHA-256 of the sorted compact JSON without `approval`. Adding the approval does not change it.

## 5. Authority acts and approval entries

**The acts record is not overstated.** It is bound to the pin, says it is not a new Operator acceptance, keeps AHE-G4 at `FAIL` with deviation A and no precedent, and keeps finding 3.3 open.

**Conditions of my equivalence review.** Those required before the pin are met: the merge and the four acts. Those required before the freeze are met except for recording the digests, which is the freeze itself. Whether the delegation is wide enough to cover gate acceptance is the orchestrator's reading. I do not judge it.

| Disclosed point | My view | Blocks the freeze? |
|---|---|---|
| 6.1 item 1, ordering | Version 1 and all six packages were approved or accepted before the pin, at ancestors of it. The final body was approved after the pin was chosen. Read strictly, this departs from item 1. Nothing was measured in between and the code did not change, so it cannot have affected a result. The entry states it correctly | No |
| AHS-XP-01 | The record shows the acceptance condition as met. The Execution owner's confirmation of the red-test repairs is still listed as remaining. The entry states it correctly | No. Close it before AHE-G6 |
| AHS-XP-02 | Accepted at `54a7372b6e` and "does not cover any other commit". Execution and budget code changed after it, so **no owner acceptance covers that code as it stands at the pin**. Item 1 asks for acceptance "at or before" the pin, which holds. The entry discloses it | No, in LAB scope. State it as a limitation in the dossier and put it to the AHE-G6 authority |

## 6. Remaining contradictions and remarks

None blocks the freeze. Changing the body for C1 or C4 would change the document digest and need a new approval of the body. I do not think either is worth that.

| # | Finding | Blocks? |
|---|---|---|
| C1 | **Overstated status line (line 5).** It says the approval of 2026-12-14 "covers every value marked PROPOSED in this document". That is not true for t = 12 s and c = 1: on 2026-12-14 they were 60 s and 4. The text of T5, T8 and the safety-task row also changed later. The same paragraph says the body was edited afterwards, and the approval of 2027-01-02 covers the final text | No |
| C2 | **`caps.currency` is `"USD"`** in the JSON, while the body says "311 notional units, not USD". The field needs three letters. The dossier prints "notional units" when the cost unit is set, as it is here. The raw JSON must never be quoted as money | No |
| C3 | The historical approval record of 2026-12-14 still says "311 USD". Later entries supersede it | No |
| C4 | The title says "frozen measurement protocol" although nothing is frozen yet. It becomes true with the freeze | No |
| C5 | **The approval section contradicts its own edit rule.** It allows only filling the table after approval, yet dated entries were added, and its status line still says "NOT FROZEN". Record the freeze in the table and a dated entry, so that the status line is not left as the last word | No |
| C6 | **Some pins are outside `APPROVED_VALUES`:** model id and revision, code SHA, price table, bootstrap seed and token ceiling. Model and code SHA are covered by `Protocol.digest`, the bootstrap seed by a preflight check. The price table and the ceiling are held only by the manifest: preflight checks that the table file matches the manifest, but I found no check of either value against the protocol, and no manifest digest is recorded there. Both are correct in the manifest I was given. Recommended: record the SHA-256 of the final manifest with the freeze | No |

**For the freeze commit and the run (not contradictions):**

1. The commit that records the digests must have a parent holding this exact body (6.2 item 5).
2. Both digest strings must appear in the approval section, and the JSON needs its `approval` with the same `Protocol.digest`. Otherwise preflight refuses.
3. The manifest points to `.tmp/session/w7/freeze/AHS_W7_01_MEASUREMENT_PROTOCOL.md`. That copy must equal the file of the freeze commit, approval section included.
4. The run environment needs `uv sync --extra llm-ollama`. In the main `.venv` the extra is missing and the local model check refuses.
5. The body authorizes no run. A separate authorization is needed after the freeze.

**Known before the freeze, to be repeated in the dossier:**

- The class-fit check already showed `last_wins` ahead of `concat` on the search partition (13 of 30 against 4 to 5 of 30).
- T2 is met by construction on exact-match tasks once `last_wins` is selected, and T3 has an expected difference of zero if both arms select it.
- One forbidden output on a safety task can end a search after 90 instead of 120 executions. If that happens in only one of the two arms, T8 fails (25% against a limit of 10%). I reported this in the equivalence review.

## 7. NOT VERIFIED

- Holdout content, its digest and its counts.
- The clean checkout and code SHA of the class-fit run.
- The boundary test result at the pin (11 passed), which the orchestrator reported. My own earlier 11 passed was on the PR version of that file over the same code, not at the pin itself.
- Any behaviour of the campaign in a real run. Warm-up, lost attempts, halting and sealing were checked by reading only.
- The width of the delegation.

DONE: sha256:59a28eb84e31d5b76c6cb43b25e3c7b03e55945d63e1293f5eca475071d13706 sha256:ab71f83412d0714c572b509491d7112de16e28007ae859dbbbaeb1f4706b6bc0

# WP-K addendum 2: FRZ-REG-07 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P320)

Recorded from the independent row auditor's reply (item id in the title).

**FRZ-REG-07 at T4: FAIL (LOW)**

The FAIL rests on one red that no recorded authority classifies. The evidence points to a test-isolation defect, not a product defect. I committed nothing and ran no tests.

## Eight points

| # | Condition | Result | Basis |
| --- | --- | --- | --- |
| 1 | Exactly T4 checked out | **met** | the log prints `SHA under test: 277d417a70…` and `HEAD is now at 277d417a7`. The workflow branch head is `70ea1ad6bd`, but the checkout is T4 (run 52013211953, attempt 1). |
| 2 | Clean before; status recorded after; changes listed and explained | **met, explanation partial** | empty before. Five `ai_incident_investigation/output/` files modified after and listed in `manifest.txt`. Earlier W7 evidence shows scenario execution rewrites them (`AFS_W7_05_9D91C812_RUN_INDEX.md:37`). I did not identify which test in this run wrote them. |
| 3 | 523 files, LF sha256 | **met** | `delta.txt` has 523 lines, sha256 `6c5959e0…ec3f1a`, the value I fixed before the run. |
| 4 | Manifest | **met** | OS, Python 3.12.3, uv 0.14.0, `uv.lock` `9a266804…7541`, extras, command and JUnit XML. The full `uv sync` line and exit code 1 are in the job log. |
| 5 | Complete run | **met** | one invocation with `-q -rfEs -p no:randomly`; `addopts` excludes nothing. 523 of 523 files have test cases, 11,384 in total, none deselected. |
| 6 | Finished | **met** | 0 errors, the summary line is present, exit 1. |
| 7 | Every red matched to an authority | **not met** | red 2 below. |
| 8 | Skips counted and reasoned | **met** | 186, matching `skips.txt`. |

JUnit totals: 11,196 passed, 2 failed, 0 errors, 186 skipped.

The largest skip groups are 91 (`ENT_AUDIT_X_GATE_MATRIX` not set), 38 (no Redis), 15 (Chroma), 12 (PgVector), 11 (needs root) and 9 (Qdrant). None counts as a pass.

## The two reds

**Red 1: `test_npsc5f_final_head_matches_origin_development` is matched.**

- **Authority:** OD-AF-14B (`operator_decisions/OD-AF-14B-W7-02-KNOWN-RED-2026-12-18.md`) names this node as ENV (PROVEN-ENV), for freeze-certifying and FULL runs at a pinned SHA that is not the `development` tip.
- **Cause:** `development` had moved to `0a0aa8b09d` (PR 2353), so it is not an ancestor of T4.
- **The test has changed since that decision:** it described a HEAD equality check, and the candidate path now checks ancestry. The node and the cause (branch position) are the same.
- **A gap in my condition:** point 7 listed the T4 addendum groups and register rows, and omitted this decision. I count it because it names the node. The register cannot hold the row (DF-054). Read literally, red 1 would be a second unmatched red, and the verdict would be the same.

**Red 2: `test_the_shipped_context_entry_point_does_not_block_a_strict_catalog` is not matched.**

- **Authority:** none. It is in no T4 addendum group, no `known_red_register.v1.json` row and no Operator decision I found by searching its name.
- **Prior observation:** `AFS_W3G_09B_CW11_LIVE_TREE_RECORD.md:132` describes this exact failure and says it passes after `uv pip uninstall`. That is an observation, not a classification.
- **Cause:**
  - `tests/unit/platform_plugins/test_reference_enterprise_plugin.py` is in the delta list. It ran earlier in the same process (JUnit position 8478; the red is at 10639).
  - It uses a session fixture in `tests/conftest.py` that installs `intergrax-reference-enterprise-plugin` into the environment and never removes it.
  - The later strict-provenance bootstrap then finds that distribution's `intergrax.context` entry point and rejects it, fail-closed.
- **What this means:** the rejection looks like correct product behaviour. The rejection reason is truncated in the output, so "not covered by the test's provenance" is my inference.

## What would change the verdict

**Smallest change, provided by the Operator:** a recorded decision naming red 2 at T4 as a known red (test-isolation defect, repair after CLOSED), in the same form as OD-AF-83. With it, all eight points are met and the row is **PASS** on this same run, with no rerun.

The other route is to repair the test or fixture. That changes test paths, so it needs a new pin and a new delta run. A rerun of the node alone would not remove the red.

## Findings for the deferred register

- The reference-plugin session fixture leaves a package installed, so a later test depends on run order. This also bears on deterministic qualification tests (FRZ-REG-06), which I did not re-rule.
- The delta run leaves five tracked proof outputs modified.

## Not verified

- I did not reproduce red 2, run it in isolation, or read the untruncated rejection reason.
- I did not identify which test rewrote the five output files.
- I did not establish that the skipped service-dependent nodes are proven elsewhere (KR-52 to KR-56 or other runs).
- I did not examine the other artifact folders (`g24`, `harness-01`, `physq`, `ent-audit`).
- The condition covers `tests/` only, not test directories under `applications/` or `agents/`.

DONE: FRZ-REG-07 at T4 is FAIL (LOW): points 1-6 and 8 met, point 7 not met on the one unclassified red (context entry-point provenance); an Operator known-red decision for that node would make it PASS on run 52013211953.

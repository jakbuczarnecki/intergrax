# INV-27 execution probes at M3 026479a835588a281517cf302e390e6770b725bc (published evidence)

**These are probes run at M3. They are not tests in the suite.** Nothing here is under `tests/`, is gate-marked, is in any catalog or is run by CI, and no probe creates a test node for INV-27. The scripts carry a `.py.txt` suffix so that no tool collects them. Publishing them states no PASS verdict for any row.

Under OD-AF-48 the M3 named here is not final: every result below is observed at 026479a8, to be repeated at the new M3. What changed since and must be re-probed: [`../AFS_W7_10_OD_AF_47_ROW_APPLICATION.md`](../AFS_W7_10_OD_AF_47_ROW_APPLICATION.md), FRZ-HRN-01.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md`. Use: OD-AF-47 ruling 7 (`docs/project/maintainers/qualification/arch_freeze_program/operator_decisions/OD-AF-47-W7-CLOSURE-SCOPE-AND-LIMITATION-RULINGS-2026-12-22.md`).

## Run

Run on 2026-12-21 from a clean checkout at M3; nothing under `tests/` or product code changed. `rerun.txt` holds the checkout SHA, a `0` line and the three exit codes. Command per file, run with each script under its original `.py` name (`<probe-dir>` is a scratch directory outside the committed tree):

`uv run --no-sync python -m pytest <probe-dir>/probe_inv27_F.py -q -s -p no:randomly -c pyproject.toml -o cache_dir=<probe-dir>/pc --junitxml=<probe-dir>/junit_F.xml`

| Probe | Result (JUnit) |
|---|---|
| `probe_inv27_nexus_hitl.py.txt` | 13 passed, 0 failed, 0 errors, 0 skipped |
| `probe_inv27_external_operation_gate.py.txt` | 17 passed, 0 failed, 0 errors, 0 skipped |
| `probe_inv27_recovery_human_decision.py.txt` | 5 passed, 0 failed, 0 errors, 0 skipped |
| **Total** | **35 passed** (the three JUnit files and the three logs agree) |

## What the probes show

- Path 1, request without a time limit, never answered: no expiry is set, scheduler ticks do nothing, the effect does not run, the task stays paused. Control: a canonical approval executes the effect once.
- Path 2, abandoned or cancelled request: a fresh resubmission pauses again; REJECT and ESCALATE answers do not execute; a late approval and a scheduler tick after cancellation are refused; an unavailable human port or a missing human reference in recovery dispatches nothing.
- Path 3, other surfaces: the external operation admission gate refuses 12 combinations without human approval (provider calls 0); an autonomous-work recovery episode waiting for a human dispatches nothing on a RETRY with the same decision id.

In no probe did the absence of a human answer lead to the guarded effect.

## Limits and observations

- Some resume refusals are structural (`ValueError Invalid task transition: waiting_for_human -> classified`), not an explicit approval-gate message.
- `test_observation_raw_approve_verdict_with_approver_but_no_canonical_resolution` is an observation, not a pass claim: an APPROVE verdict with approver evidence supplied by the caller, without a canonical resolution, skipped the paused step and completed (one effect). That is a supplied answer, not absence. Whether caller-supplied local development approver evidence is sufficient authority is a separate question that these probes do not decide.
- Not probed: adaptive promotion approval (`runtime/adaptive/promotion_authority.py`), stage-approval promotion bridge, wake-up eligibility, debug HITL resume, declarative HITL grants (UAEP tool path), exposure or release approval. A real timeout expiry with default action ESCALATE or FAIL is covered by existing J4 tests and was not re-run here.
- The probe agent decides on caller metadata like the repository HITL test agents; effects depend on the product refusing the resume first.
- One run each, laboratory posture (no context engine, no sandbox manager).

## Publication edits

Compared with the scratch originals: line endings are LF; in the JUnit files the host name is replaced by `redacted-host`; in the logs the local probe directory is replaced by `<probe-dir>/`; the scripts are renamed to `.py.txt` with unchanged content. No user name, token or credential is present. The pytest temporary directories of the run and the scratch README are not published. The scratch README listed JUnit digests that do not match the JUnit files kept from the run directory (the three script digests match); the digests below are those of the committed files.

## sha256 of the committed files

```
e0c51499c9750b7f491ce684cdfa306ea20b3032706174d65d699cef09faa16d  external_operation_gate.log
6ccf91d391aad873c086dd60742e7783671ba8e07910d99b9a6bdbcab4cbeda5  junit_external_operation_gate.xml
4d3d341c537c519620e606afcaeb040333e803bc44d881f7db3f9fbc47095d44  junit_nexus_hitl.xml
5c50aaef942d386f45b593fa4ee9d7af18b083970af82b88de7e1a4f6c44f19a  junit_recovery_human_decision.xml
cb6cd0e03a92e4556dd0d3c6e48780bd92d437b655d9ca0a3d91847093926540  nexus_hitl.log
ccad7bdab8145238b66302d39961bc2982b339cf6607da72a110f6059e2226a5  probe_inv27_external_operation_gate.py.txt
ea2664b36ebf3ed7c562a50171581439fe00751fb708d17d291260dd6df99de3  probe_inv27_nexus_hitl.py.txt
25cd225148c41cf2aa91865e1a40eb6e364f3d16961d850bbe24dae746f05ce4  probe_inv27_recovery_human_decision.py.txt
d8c0ae55cfd75940df356f5201886f4673061f82d38ee15475269cb5f4231189  recovery_human_decision.log
ccce6a30c3186dd23a05092026b2f5fc6d91e9b487f6f4fceb578742f04e0bb1  rerun.txt
```

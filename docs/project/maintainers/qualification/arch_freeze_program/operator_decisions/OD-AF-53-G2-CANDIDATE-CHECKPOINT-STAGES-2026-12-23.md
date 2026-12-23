# DECISION - OD-AF-53 G2 candidate checkpoint in two stages

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-53-G2-CANDIDATE-CHECKPOINT-STAGES-2026-12-23 |
| **Stage** | ARCH-FREEZE campaign, AFS-G2-01 checkpoint |
| **Specification** | [`ARCH_FREEZE_DELIVERY_SPECIFICATION.md`](../../../delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md) section 1.8 (paragraph "G2 candidate checkpoint in two stages") and section 1.8a rule 3, G2 row |
| **Basis** | The Operator's order in chat with the campaign orchestrator session (2026-12-23T18:07:00Z), point 2, quoted under **Order**. |
| **Amends** | Nothing in another decision record; it clarifies section 1.8 for the AFS-G2-01 checkpoint only. |
| **Date** | 2026-12-23 |
| **Transcribed by** | AFS-W7-05 implementer (item AFS-W7-05-P46), on the orchestrator's instruction |

## Status

The Operator approved the procedural separation in the order quoted below. The specification text that carries it is PROPOSED and takes effect only when the Operator merges the pull request that carries it into development (Operator-tier path). That merge is the act that puts the text in force. Publication of this record is not evidence.

The order reached the orchestrator as a chat message. This record is a transcription of it, and the Operator's merge is the confirmation of the transcription.

## Order (verbatim, Polish)

"Przed przypięciem G2 jednoznacznie rozstrzygnij konflikt §1.8 z §1.8a dotyczący kolejności kontroli przed scaleniem i po scaleniu. Zatwierdzam proceduralne rozdzielenie tych kontroli, przy zachowaniu wymaganych dowodów, niezależnej weryfikacji i ścisłego checkpointu FCS/M3. Jeżeli wymaga to doprecyzowania specyfikacji, wykonaj minimalną korektę zgodnie z governance, zamiast wielokrotnie interpretować sprzeczne zapisy."

Transcriber's English translation (not the Operator's words):

"Before G2 is pinned, resolve unambiguously the conflict between section 1.8 and section 1.8a about the order of the checks before and after the merge. I approve a procedural separation of these checks, while keeping the required evidence, the independent verification and the strict FCS/M3 checkpoint. If this requires the specification to be made more precise, make a minimal correction in line with governance instead of repeatedly interpreting contradictory provisions."

## What the order is not

It ratifies no SHA, pins nothing, claims no PASS and gives no waiver or tolerance of a red test. It changes no criterion, requirement, acceptance or evidence of any task, does not change the strict checkpoint of FCS and M3, and does not change independent verification.

## The conflict

Line numbers are those of the files in the change that carries this record.

1. Section 1.8 lists AFS-G2-01 as a checkpoint (specification line 116). Contract item (1) needs the `Regression gate / governance-fast` job of the `push` run on `development` whose `headSha` is the checkpoint SHA `S`, and says that no run at another SHA stands in for it (line 117).
2. A G2 candidate is the head of a package branch. Merging it creates another commit, so a `push` run on `development` with `headSha` = `S` cannot exist (`.github/workflows/unit-tests.yml` lines 27-29: `push` on `main` and `development`).
3. The candidate cannot be merged first: `scripts/governance/verify_held_path_freeze.py` requires `g2_sha` to be an ancestor of the checked head (lines 94-101 and 256-257) and denies every held-path difference between the two without a valid exception (lines 269-287).
4. Section 1.8a rule 5 moves the `push` run of `governance-fast` to the real `development` SHA and reports no PASS before the positive run (specification line 143); rule 3 requires "AFS-G2-01 acceptance true" before the pin (line 133). Read literally, the pin needs the checkpoint, the checkpoint needs the merge and the merge needs the pin.
5. On a pull request into `development`, `governance-fast` runs only when the job `governance-changes` finds a changed path under `scripts/governance/`, `scripts/hooks/` or `tests/unit/governance/` (`.github/workflows/unit-tests.yml` lines 180-202 and 208-214); otherwise it is skipped. A rule that demands a `success` of that job before the pin can never be met by a candidate whose pull request changes no such path.

## Decision

1. The AFS-G2-01 checkpoint verification is executed in two stages exactly as the new section 1.8 paragraph says.
2. The candidate stage meets the checkpoint part of the AFS-G2-01 acceptance for the pin under section 1.8a rule 3.
3. PASS of the AFS-G2-01 checkpoint verification is reported only after the development stage; a red development stage is a BLOCKER due before FCS.
4. FCS, M3 and every other checkpoint keep the strict contract: both runs on one `development` SHA.
5. Required evidence and independence stay as they are (Q2, section 1.8a rule 3 "For every pin also", rule 5).
6. If `governance-fast` is skipped because the pull request changes none of the paths that select it, the candidate stage rests on item (2) at `S` alone; the pin record names the `pull_request` run, states the skip and its cause, and claims no result for item (1). The development stage is unchanged: the `push` run on `development` executes the job.

## Not decided here

No G2, R, FCS or M3 pin, no RB-2 activation, no ENTRY, no CLOSED, no PASS claim, no EDER status and no qualification status. The record is not retroactive: it changes no existing pin or record.

The text is to be carried into `development` by package pull request 2299 (branch `afs-w7-05-g2-package`), which also carries OD-AF-50 and OD-AF-52. It was first published as pull request 2302, which cannot be released on its own because the `held-path-freeze` check is red on every pull request based on `development` until the G2 pin is merged. It stays PROPOSED until the Operator merges the carrying pull request.

# RW standing delegation record (OD-AF-23, S1 to S5, re-scoped to `development`)

**Status:** record of a standing Operator decision, republished for `development` as the train (decision D-1, OD-AF-23, register row of 2026-11-26). **Operator signature: pending.** The record has no force until the Operator signs the presented text and merges it. This republished text grants nothing until the Operator has signed it and has merged the pull request that publishes it. It carries no signature line, and no agent writes one. It is not an audit verdict.

**Source:** an English rendering of choices the Operator made in the ARCH-FREEZE orchestrator chat on 2026-11-17 ("Accept S1-S5 (Recommended)" in a question dialog); it is not a verbatim quote. The rules were written down in the session artefact `OPERATOR_PACKET_3.md`, addendum OD-AF-23, under `.tmp/` (not tracked). The re-scoping from `arch-freeze/rw-train` to `development` was recorded as relayed on 2026-11-26. The writer of this text did not see either chat.

**Relation to other records:** it supplements the per-wave records `RW_TRAIN_DELEGATION_RECORD*.md`, which stay unchanged. For amendments inside the S2 envelope, S2 replaces the requirement of those records for a new approval and a new record file; every other limit of those records still applies. The file keeps its earlier name so that existing links stay valid. Approvals already written against an earlier commit of this file keep referring to that commit.

## Series named by this record

This record names the ticket series of the RW product work: `T-IGX-043-*`, `T-IGX-044-*`, `T-IGX-046-*` and `T-IGX-051-*`. The wildcards exist so that the strict approval grammar accepts the record for any ticket of these series. They do **not** authorize signing by themselves.

This record applies to approval commits on `development` made before the final freeze candidate step (FCS). It authorizes nothing new after FCS.

## S1. When the delegate may sign

The delegate writes the approval block of a ticket of a named series only when both conditions hold:

1. **The digest is approved.** The plan digest of the ticket equals the digest that the Operator approved for that ticket in a wave packet (recorded in the ARCH-FREEZE session record of that packet), or it is an amendment of such a ticket that passes S2.
2. **The review is independent.** An independent review verdict REVIEW_PASS exists for the same plan digest, and for an amendment for the same amendment diff.

The delegate recomputes the plan digest from the plan file, refuses on any mismatch, and reports the signed ticket and digest to the orchestrator. The approval commit message names the packet record and its digest row.

## S2. Amendment envelope

An amendment of an approved ticket may be signed at its new digest without a new Operator question only when **all** of the following hold:

- the independent review of the amendment is REVIEW_PASS;
- the amendment adds only test or documentation paths inside the directories the approved plan already edits, or at most one further path that a guard test already named in the approved plan's verification requires because the ticket's own change makes it fail; that path is itself a test or documentation path, or lies inside the directories the approved plan already edits, and it is never a guard baseline, allowlist, ratchet, threshold or exception register, nor a `conftest.py` or pytest configuration change;
- it changes no other part of the approved plan (edit scope, steps, acceptance criteria, thresholds) except the text that lists and verifies the added paths;
- it makes no gate-meaning change beyond what the approved ticket states;
- it adds no IIAC material path, no Operator-only file (including `PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` and `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md`), no path in `scripts/`, `.github/`, `agent-env/`, `.claude/`, `.cursor/` or `governance/` (other than the ticket's own file), no change to `pyproject.toml` or `uv.lock`, no new or changed governance guard, gate or ratchet test (that counts as a gate-meaning change), and no PROD-Q run;
- the ticket is neither a gate-meaning ticket nor an IIAC-material ticket.

## S3. Recommended answers accepted in advance

**Unverified transcription** from an untracked session artefact; not checked against an Operator source.

The recommended answers (the draft defaults) are accepted in advance for every remaining Operator-level question that has one, except the hard gates below.

## S4. Merge authority

**Unverified transcription** from an untracked session artefact; not checked against an Operator source.

The artefact records a rule about merging pull requests into `development`. This record does not publish it as authority: it gives the orchestrator and every other agent no merge right. Push, pull request creation, merge, branch integration and GitHub settings stay human (core rules and `governance/agent-control-plane/role_registry.yaml`). Any agent merge right needs a separate `role_registry.yaml` change signed by the Operator.

## S5. Background implementation

**Unverified transcription** from an untracked session artefact; not checked against an Operator source.

Implementation by background agents with worktree isolation may be launched in any turn, in addition to user-started session cards. Audit, certifier and delegate sessions stay separate sessions.

## Hard gates that remain the Operator's

- A4-040 and Part G;
- the `T-IGX-044-F` digest;
- FCS and the RB-2 activation line (OD-AF-12);
- OD-AF-17 and the GitHub ruleset steps (AR-46 to AR-53 are not granted by this record);
- M3 (OD-AF-14);
- the ENTRY check;
- OD-ARCH-FREEZE-01, OD-AF-15 and OD-AF-16b.

Unchanged: the SHA ladder, the development hold, auditor and certifier independence, no agent signs a decision, merge commits only, no AI attribution.

## Exclusions from signing (the Operator decides each case)

- An amendment of any ticket that changes the meaning of a gate or edits an IIAC material governance path. Such a ticket is signed only under S1 at a digest the Operator approved for that ticket in a wave packet; S2 never applies to it. `T-IGX-044-F` (PT-E05) is such a ticket: every new digest of it needs the Operator's own decision.
- Part G of the PT-WB ticket and A4-040 (the delegate does not sign a PT-WB digest whose plan has Part G as in-scope work), any PROD-Q run, FCS, the RB-2 re-pin and every Operator-only file.
- Any ticket that is not listed in an approved wave packet.

## Ancestry and merge rule

The approval commit of each ticket signed under this text must come after the commit that adds this text. The `Delegation:` reference is the merge commit of the pull request that publishes this text into `development`, or a later `development` commit that contains the file unchanged; it is never an intermediate commit of the pull request branch. The pull request that publishes this text merges with a merge commit, not a squash.

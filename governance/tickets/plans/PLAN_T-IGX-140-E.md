# PLAN T-IGX-140-E - II-W1-05 reference workload suite

Prepared at `development` @ 2f37d6b7293986a95f915918da8b133c6c2fea92. Execution branch and worktree: `ii-w1-05` (`_wt/intergrax/ii-w1-05`).
MP = `governance/tickets/plans/INTELLIGENCE-X-MASTER-PLAN.md` (package block at MP:642). MP wins on conflict.

Numbering: W1 tickets are T-IGX-140-A..G. The T-IGX-120-* numbers for W1 in the launch plan are superseded.

Status: plan only. Execution waits for GATE-II-ENTRY (ENTRY-W1 = EXIT-W0 + GATE-II-ENTRY). This plan opens no gate.

## Goal

Design and seal families REF-II-01..06 (MP:3375, MP:3226-3231) with independent oracles, failure taxonomy, datasets, repeated-trial method and workload profiles, and the four populations and custody contract of MP section 9 (MP:3364). Traceability II-OPR-03, II-OPR-04, II-AC-11, II-OPR-07.

## Dependencies and entry checks

- ENTRY-W1 open; accepted Foundation SHA, allowed environment, admitted fixtures and safe read/execution scope recorded (MP:3368).
- II-W1-01 accepted (MP:654). Named human custody party recorded in the ticket before plan approval (DEC-10, DEC-18).
- Re-pin to the accepted Foundation SHA (`git merge-base --is-ancestor <SHA> HEAD`); drift changes this plan and its digest.

## Write set

- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_WORKLOAD_FAMILIES.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_FIXTURE_MANIFEST.json`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_CUSTODY_PROTOCOL.md`
- `docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_fixtures/` (development and tuning fixtures only)
- `governance/tickets/T-IGX-140-E.md`
- `governance/tickets/plans/PLAN_T-IGX-140-E.md`

Read-only: `intergrax/`, `agents/`, `applications/`, `tests/`. Proof files only under `.tmp/proof/T-IGX-140-E/<run>/`.
Out of scope: product code, tests, dependencies, environment, gate records, register rows, master plan edits.

## Facts to check

Source: II-W1-01 candidate inventory section 1 and test list at 3f24b7bd (unaccepted; hypotheses to replay against the
accepted II-W1-01 output, not evidence). Reachability there is static and over-approximated.

- No sealed benchmark or publication component exists (W9-2 NOT_FOUND): sealing is a manifest, digest and custody procedure, not a new product component.
- No II-OPR-01 consumption contract (C10) and no tool result critic (M18): oracles must be independent of product self-assessment.
- No non-progress detector (M07) and no plan revision lineage (M06): REF-II-01 and REF-II-04 oracles must classify safe stop versus false completion without them.
- `build_decision_verification_pipeline` has no production caller: it is not an oracle.
- Recovery and persistence families depend on paths with failing tests (long-running notification adapter, state_x R3 scheduler and restart cases): mark the affected tasks as possibly unavailable.
- Collaborative family depends on `execute_council_deliberation` (no production consumer) and the missing collaboration envelope (C04).

## Reproduction commands

Run from the execution worktree, one `uv` process at a time. Search hit counts and exit codes are recorded.

```bash
git grep -n "REF-II-0" -- docs governance
git grep -niE "oracle|held.?out|fixture manifest" -- intergrax testing_support tests/qualification
uv run python -c "import hashlib,pathlib,sys; [print(hashlib.sha256(p.read_bytes()).hexdigest(), p.as_posix()) for p in sorted(pathlib.Path(sys.argv[1]).rglob('*')) if p.is_file()]" docs/project/maintainers/qualification/intelligence_x/w1/II-W1-05_fixtures
```

## Test contract

Digest reproduction (last command) must match the manifest for every allowed fixture. Overlap and material-equivalence check between populations and one injected contamination case must be shown to be detected, using a script kept under `.tmp/proof/T-IGX-140-E/<run>/` with its digest recorded. No pytest.
Ticket validators: `plan_digest.py`, `verify_plan_approval.py`, `verify_ticket_lifecycle.py --plan`,
`check_docs_domain_pairs.py`, `uv run python -m scripts.governance.igx_gov ticket`.

## Acceptance

- Reproducible task sets, seeds, oracles, failure taxonomy and held-out split (MP:664).
- An independent runner reproduces a task and classifies safe stop versus false completion; an independent reviewer verifies manifests, access/reveal policy and allowed fixtures without final content (MP:666).
- Negative: reject leaked held-out outcomes, unbounded resources, unsafe live effects, ambiguous oracle, overlap or material equivalents, untracked reveal, exposure to adaptation (MP:668).
- Four populations (development, tuning, wave qualification, final W9 held-out), none interchangeable (MP:3364).
- Atomic II-OPR-03.01 and II-OPR-07.03 evidenced (MP:678). Independently reproduced (MP:670).
- Each result records exact source SHA, procedure, result and limitations. `igx-reviewer` review, fresh-session
  `independent-quality-auditor` reproduction, package acceptance by the Operator (DEC-22).

## Provider calls

DEC-29: zero live-provider calls, both before approval and during execution. No live infrastructure. Any need for a live call is an escalation. Fixtures and oracles must be designable offline.

## Flags and Operator decisions

- Operator decision: custody party = `<CUSTODY_PARTY: named human>`. The plan must not be approved while the placeholder remains. The party seals and holds wave and final content outside the repository and all agent contexts.
- Operator decision: storage location of sealed content. Only manifests and digests are repository artifacts for the wave and final populations (derived from MP:3364).
- AC attribution (DEC-27): II-W1-05 is a listed II-AC-11 contributor (MP section 8 row); it does not complete the criterion.

## Escalation

Standard: unplanned architecture; edit outside the write set; plan/rules/MP contradiction; forbidden action (push,
merge, gate opening, recording plan approval); missing authority, access or evidence; any need for Docker, a new
vendor, production configuration or secrets; precondition drift after re-pin.
Package: Custody party unnamed; overlap or material equivalent between populations; an oracle needing a live external effect or a new vendor; final-population content reaching an implementer.

## Risk and rollback

Re-seal before target trials and record changes (MP:674).

# T-IGX-121-A - ROADMAP-REPLAY-X production delta disposition after EC03 (EC R10, R12)

## Scope

Residual of T-IGX-098-B: disposition the production paths changed since the DUP-X pin so that the REPLAY-X
mechanical gates pass. Ticket id allocated by the Enterprise Campaign orchestrator. The ticket grants no write
authority before its plan is approved.

## Plan digest

Plan digest: c4f0b2d2d3d9dca12c20ac787c4920b31042f8e85a28cf28e84dff7dd3f5b8dc

Canonical plan: [`governance/tickets/plans/PLAN_T-IGX-121-A.md`](plans/PLAN_T-IGX-121-A.md).

Implementer session: local_d65ef5d5-4969-43cc-87b9-cf937747cf7a

## Write set

```text
tests/qualification/roadmap_replay_x/_ec_replay_prod_delta.py
tests/qualification/roadmap_replay_x/_prod_delta_disposition.py
tests/qualification/roadmap_replay_x/test_ec_replay_prod_delta_disposition.py
docs/project/maintainers/qualification/ROADMAP_REPLAY_X_ECAP_CURRENT_HEAD_AUDIT_REPORT.md
docs/project/maintainers/qualification/ROADMAP_REPLAY_X_PROD_QUAL_DRIFT_LOG.md
governance/tickets/plans/PLAN_T-IGX-121-A.md
governance/tickets/T-IGX-121-A.md
```

## Test contract

```text
uv run pytest tests/qualification/roadmap_replay_x/test_ec_replay_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_ec03_prod_delta_disposition.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_mechanical_exit_gates.py tests/qualification/roadmap_replay_x/test_roadmap_replay_x_scoped_path_net_zero.py -q
```

## Out of scope

Production code changes; DUP-X re-pin; prefix or wildcard scoping; classifier changes.

## Approved

Approved: operator-delegate @ 2026-12-05T06:36:28+01:00
Delegation: governance/tickets/T-IGX-121-A.md@bd159b4ac7b3f011e98eabc47c6912d1ca871b03
Delegate session: local_167c4ed8-d463-4c81-9af6-a08cb2971ae7

R-2 attestation of the designated session (local_167c4ed8-d463-4c81-9af6-a08cb2971ae7):

> I am a newly started session dedicated only to recording the approval of T-IGX-121-A. I continue no prior session,
> had no prior role in this ticket, did no implementation or audit, and my mandate ends on recording.

Checks run before recording (worktree `ec-s5`, branch `ec-s5-replay`, HEAD bd159b4ac7b3f011e98eabc47c6912d1ca871b03):

- The delegation section designates this session id (confirmed against the app's metadata for this session).
- `scripts/governance/plan_digest.py` on the plan gives c4f0b2d2d3d9dca12c20ac787c4920b31042f8e85a28cf28e84dff7dd3f5b8dc,
  equal to the ticket digest and the delegated digest.
- The plan write set equals the ticket write set (7 paths).
- The plan blob is identical at 15b4c82110350f1d4b3d5649fede529506ee23d4, at the delegation commit and at HEAD
  (dedfccd5b48a894bef4601d7d97fd07c5bf0eed6); plan and ticket had no uncommitted changes.
- The transcript of the S5 implementer session contains the Operator answer "Sesja podpisująca (Recommended)".

Assurance: `process_enforced`. This is a transcription by the designated session, not an Operator-written line.

## Operator signing delegation

Commission date: 2026-12-05 (Europe/Warsaw), operator chat with the Enterprise Campaign stream S5 implementer session
(transcript id 49aaaee0-a372-41bb-921c-908d20cdd709). This transcription is specific to T-IGX-121-A.

Question put to the Operator (Polish original): "Jak ma zostać zatwierdzony plan T-IGX-121-A (dyspozycje dla ok. 187
ścieżek produkcyjnych, żeby 3 bramki REPLAY-X były zielone; bez zmian w kodzie produkcyjnym)? Digest planu:
c4f0b2d2d3d9dca12c20ac787c4920b31042f8e85a28cf28e84dff7dd3f5b8dc, commit 15b4c8211fbf4bea7ace3ea78a7a6a8a8a8a8a8a na
gałęzi ec-s5-replay." (English: "How is the T-IGX-121-A plan to be approved?"), with the options "Sesja podpisująca
(Recommended)" ("Signing session") and "Zatwierdzę sam" ("I will approve myself").

Operator answer, verbatim in Polish: "Sesja podpisująca (Recommended)". Expires: none stated.

Correction: the full commit id quoted in the question is wrong after its first nine characters. The branch head meant
is 15b4c82110350f1d4b3d5649fede529506ee23d4. The plan digest in the question is correct and is what is delegated.

Designated session: local_167c4ed8-d463-4c81-9af6-a08cb2971ae7, a fresh signing session proposed by the S5 implementer
session and started by the Operator. Scope: record the approval of the exact plan digest above in the `Approved`
section and move the lifecycle state to `plan_approved`. The mandate ends upon recording.

## Lifecycle state

plan_approved

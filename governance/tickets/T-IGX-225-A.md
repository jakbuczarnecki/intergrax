# T-IGX-225-A | SCENARIO-FACTORY-X canonical product roadmap consolidation (documentation only)

Traceability record only: it carries no mandate and no approval and authorizes nothing. Origin: direct Operator order in
chat (SCENARIO-FACTORY-X canonical product roadmap consolidation, 2026-12-07), for this documentation work only.
M-000 is not used.
Renumbering note: previously published in this PR as T-IGX-213-A; renumbered because #1053 merged a different ticket
with that ID. Earlier branch commits carry the old Ref trailer and history is not rewritten.
Implementer session: igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (rebase onto 2562ca78c and reconciliation)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (review findings fix)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (second-round review findings fix)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (final canonical roadmap correction)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (final correction review fix)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (ticket renumber)
Implementer session: further igx-implementer subagent of session 37b88e57-fd09-4984-84ec-71c73731c0b1 (acceptance and SSOT cut-over)

## Lifecycle state

draft

## Advisory review

Verdict on `a5c44392e`: CHANGES REQUIRED, 7 blocking, 11 non-blocking findings. Advisory pre-review only; not a G6
verdict and not a C4 review record. Disposition: B1-B7 and N1-N11 addressed in the documentation set (B6: the
Intelligence dependency moved to a pending-adoption note; N8: REQ-SFX-053 coverage recorded check by check; N11:
recorded as SC-11, not resolved).

Second round, on `741d254a0`: CHANGES REQUIRED, 2 blocking, 6 non-blocking findings. Advisory pre-review only.
Disposition: both blocking findings (GEN integrity rules, closure criteria) and M1-M6 addressed; SC-11 stays unresolved,
with MP section 12 governing. No re-review of these fixes is recorded here.

Final canonical roadmap correction (Operator chat order FINAL CANONICAL ROADMAP CORRECTION - PR #1057, 2026-12-07).
Independent review findings on `e5016a0b1` (B1-B4, N1-N5) are addressed in a follow-up commit.
Validation and review results for the final SHA are recorded in the PR description, not in this file.

## Scope

Consolidate the SFX roadmap into one candidate product roadmap with requirement trace, progress register, Operator
decision register and source register; add navigation notes to the existing SFX documents. The correction replaces
the R1 and R2 graphs with one canonical outcome-unit graph, records the Operator decisions D1-D5 as later scoped
supersession, and adds the closed source register with the cut-over contract.

Second Operator order (chat, "SCENARIO-FACTORY-X final roadmap acceptance, publication and SSOT cut-over",
2026-12-07): record the acceptance and F-01..F-04, make the limited finalization, perform the source-of-truth cut-over
and merge PR #1057 after the applicable checks, through an allowed path only. PR #1057 was merged at the qualified candidate `a30e14cf4` before this finalization (2026-12-07T15:49:09Z, merge `be5f4150b`) with the set still CANDIDATE; a follow-up performs acceptance and cut-over, and merging it is the Operator's act.
No ADR is accepted, nothing is signed, no gate is passed, and no execution mandate or product implementation is
authorized.

## Test contract

- `uv run python scripts/docs/check_docs_domain_pairs.py`
- `uv run python -m scripts.governance.roadmap_neutrality`
- `uv run python -m scripts.governance.igx_gov ticket`
- `git diff --check`

## Write set

- `docs/project/maintainers/qualification/SCENARIO_FACTORY_ROADMAP.md`
- `docs/project/maintainers/qualification/SCENARIO_FACTORY_REQUIREMENT_TRACE.md`
- `docs/project/maintainers/qualification/SCENARIO_FACTORY_PROGRESS_REGISTER.md`
- `docs/project/maintainers/qualification/SCENARIO_FACTORY_OPERATOR_DECISION_REGISTER.md`
- `docs/project/maintainers/qualification/SCENARIO_FACTORY_SOURCE_REGISTER.md`
- `docs/project/maintainers/qualification/scenario_factory_x/SFX_INDEX.md`
- `docs/project/maintainers/qualification/scenario_factory_x/SFX_IMPLEMENTATION_HANDOFF.md`
- `docs/project/capabilities/architecture/SCENARIO_FACTORY.md`
- `docs/project/capabilities/plan/SCENARIO_FACTORY.md`
- `docs/project/capabilities/README.md`
- `docs/project/maintainers/qualification/scenario_factory_x/SFX_WBS.md`
- `docs/project/maintainers/qualification/scenario_factory_x/operator_decisions/OD-SFX-ROADMAP-ACCEPTANCE.md`
- `governance/tickets/T-IGX-225-A.md`

## Out of scope

The SFX master plan file (its blob is a recorded II-W0-06 source binding). Product code, tests, scripts, execution environment, mandates, other programs, any gate or package closure.
Merge is authorized by the second Operator order after the applicable checks and is performed only through an allowed
path; this ticket itself authorizes nothing.

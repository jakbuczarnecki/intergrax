# PLAN T-IGX-158-A - DXA-02 Positioning and messaging

Base: `development` @ 1146025304ae51f478e5fd4f020a6dff64a2c297 (descends from the previously verified
694aa653204b847ffaa4d3480e7342a1c027950b). Branch: `igx/t-igx-158-a-dxa-02`. Worktree slug: `dxa02`. Source:
INTERGRAX - DEVELOPER EXPERIENCE & ADOPTION Master Roadmap v1.0 (approved by the Project Owner), task DXA-02 only.
Documentation only: no product path, README, LICENSE, Quick Start, CI, governance policy, agent configuration or
repository-setting change.

## Step-0 facts (at 114602530)

- Ticket id T-IGX-158-A was unallocated in `governance/tickets/`, PR titles and remote branches (156 and 157 are used).
- The DXA-01 deliverables (roadmap, audit) are on `development` via PR #950, integration commit
  a383831f3f1f332dd1e2444c6f8e35b64a12d01c. The positioning artifact path does not exist yet.
- The roadmap strategic approval by the Project Owner is not a plan-digest approval; this plan needs its own approval.

## Changes

1. Create the single canonical DXA-02 artifact
   `docs/project/maintainers/plans/satellites/DEVELOPER_EXPERIENCE_AND_ADOPTION_POSITIONING.md`: primary positioning,
   audience hierarchy, differentiators, evidence-backed examples, claims register traced to PROOFS.md, ready messaging
   package (README headline and opening, repository description, CTAs, licence notice, illustrative opening with Quick
   Start in the first 30-40 lines), evaluation accessibility, downstream correction items, DXA-01 residual settlement.
2. Update `docs/project/maintainers/plans/DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md` only in the status register,
   evidence references, residual settlement and the satellite link. No change to scope, acceptance, priorities or
   targets.
3. Ticket `governance/tickets/T-IGX-158-A.md` with this plan's digest, review record and lifecycle. No other ticket's
   approval, session or review field is changed (T-IGX-155-A stays untouched; its residuals are recorded in the
   artifact and the roadmap, not by editing that ticket).

The roadmap is already classified in the PDC-X inventory and satellites are not scanned by it, so no inventory change.

## Write set

- `governance/tickets/T-IGX-158-A.md`
- `governance/tickets/plans/PLAN_T-IGX-158-A.md`
- `docs/project/maintainers/plans/DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md`
- `docs/project/maintainers/plans/satellites/DEVELOPER_EXPERIENCE_AND_ADOPTION_POSITIONING.md`

## Tests

- `uv run python scripts/governance/sync_agent_env.py --check`
- `uv run python -m scripts.governance.igx_gov ticket`
- `git diff --check origin/development...HEAD`
- Relative-link existence check of the artifact and the roadmap (script under `.tmp/session/dxa-02/`).
- `uv run pytest tests/unit/governance/test_pdc_x_inventory.py`

## Out of scope

DXA-01 redo, DXA-03..DXA-13, root `README.md`, `LICENSE`, other public documents, Quick Start documents and scripts,
repository metadata, `intergrax/`, `agents/`, `applications/`, architecture documents, other roadmaps, `.github/`,
governance policies, hooks, role registry, agent configuration, GitHub settings, external publication.

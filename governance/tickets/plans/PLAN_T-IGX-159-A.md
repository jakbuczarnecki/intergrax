# PLAN T-IGX-159-A - DXA-03 Public README redesign

Base: `development` @ 4c497f5c5daeb9f384ed720b4f8e814ed7a9d762 (DXA-02 merge, PR #957; ancestry of the last verified
baseline confirmed). Branch: `igx/t-igx-159-a-dxa-03`. Worktree slug: `dxa-03-readme`. Source: INTERGRAX - DEVELOPER
EXPERIENCE & ADOPTION Master Roadmap v1.0, task DXA-03 only, executed under the Operator's DXA-03 mandate. The
mandate is a strategic approval, not a plan-digest approval; this plan needs its own approval line.
Documentation only: no product code, no LICENSE change, no CI, governance policy or repository-setting change.

## Step-0 facts (at 4c497f5c5)

- Ticket id T-IGX-159-A was unallocated in `governance/tickets/`, remote branches and PR titles (156-158 used).
- Root `README.md` has 478 lines; its Quick Start heading is at line 205 and it contains no command. DXA-01 baseline
  rubric: 36/100 (C1..C8 = 2,1,2,2,2,3,1,2).
- Default branch is `development` (`origin/HEAD`). `origin/main` is a stale branch 1904 commits behind; the Builder
  Quick Start says "on the `main` branch". Intended supported baseline: the default branch `development`, pinned to a
  commit or tag for reproducible evaluation (EVALUATION_GUIDE section 3).
- PROOFS.md and WHY_INTERGRAX.md headers say "source-available under the Intergrax Evaluation and Collaboration
  License 1.0"; LICENSE states no such licence (proprietary, no general licence, section 9 permission by request).
- README section anchors used by other documents: `#start-here`, `#try-lkw`, `#explore-the-intergrax-platform`,
  `#local-knowledge-workspace-lkw`, `#platform-capabilities`, `#future-strategic-directions`; they are kept.
- 13 legacy README/reader contract tests under `tests/unit/docs/` already fail on `development` before any change
  (list in `.tmp/session/dxa-03/baseline_failures.txt`); they are not part of this scope and are reported, not fixed.
- Claim refinement recorded here (DXA-02 stays unedited): LLM suppression under unsatisfied evidence is stated as
  demonstrated inside the Governed Evidence Decision Proof only, not as a guarantee for every execution path.

## Changes

1. `README.md`: redesign as a landing page of about 150-220 lines. Order: title, category subtitle and value
   proposition, concrete problem, one licence and evaluation-permission notice, Quick Start (heading and first command
   within the first 40 lines; Windows/Linux/macOS launchers as documented, permission requirement, prerequisites, 20 GiB
   floor, first-run downloads, documented expected output, script-driven indexed-only disclosure, link to full
   prerequisites, troubleshooting and shutdown), "See Intergrax in action" (cited persisted answer, evidence
   admissibility under the bounded proof, durable Ask across restart; text evidence only), Why Intergrax (four
   differentiators with boundaries), real-world scenarios with current canonical status, routes (Try, Build,
   Understand, Explore Evidence, Collaborate) with the platform map table kept in compact form, current status,
   community and licence. Existing anchors are preserved. Information leaving the README is mapped to its canonical
   destination in the ticket (architecture domain table, Decision/Execution/Responsibility sections, platform
   capability and future-direction tables); any content without a destination stays in compact form in the README.
2. `applications/local_workspace_application/docs/product/QUICKSTART.md`: add the permission notice before "Run one
   command"; no command, marker or claim change.
3. `docs/project/builders/BUILDER_QUICKSTART.md`: replace the `main` branch instructions (prerequisites and setup)
   with the default branch `development` pinned to an exact commit or tag; no other change.
4. `docs/project/proofs/PROOFS.md` and `docs/project/overview/WHY_INTERGRAX.md`: replace only the obsolete licence
   header with the LICENSE-consistent wording used in CONTRIBUTING.md.
5. `docs/project/maintainers/plans/DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md`: status register and evidence
   references for DXA-03 only.
6. Ticket `governance/tickets/T-IGX-159-A.md` and this plan, with the review record and lifecycle. No other ticket's
   protected field is changed.

## Write set

- `README.md`
- `applications/local_workspace_application/docs/product/QUICKSTART.md`
- `docs/project/builders/BUILDER_QUICKSTART.md`
- `docs/project/proofs/PROOFS.md`
- `docs/project/overview/WHY_INTERGRAX.md`
- `docs/project/maintainers/plans/DEVELOPER_EXPERIENCE_AND_ADOPTION_ROADMAP.md`
- `tests/unit/docs/test_public_*_contract.py` and other `tests/unit/docs/` contract tests that fail only because they assert the removed README structure (not the 13 baseline failures; assertions are rewritten to the new README, never weakened beyond that; no test deletions)
- `governance/tickets/T-IGX-159-A.md`
- `governance/tickets/plans/PLAN_T-IGX-159-A.md`

## Tests

- `uv run python scripts/governance/sync_agent_env.py --check`
- `uv run python -m scripts.governance.igx_gov ticket`
- `git -c core.whitespace=cr-at-eol diff --check origin/development...HEAD`
- Link, image-path and anchor check of the changed files (script under `.tmp/session/dxa-03/`).
- Command check: every launcher path in the README exists; markers equal the Quick Start.
- `uv run pytest tests/unit/governance/test_pdc_x_inventory.py` plus the README/builder contract tests, compared with
  the baseline failure list (no new failure).
- Rendering check on the GitHub-rendered branch README (desktop and mobile) with px measurements, or NOT_VERIFIED.

## Out of scope

DXA-04..DXA-13, LICENSE, other licence headers (DXA-06), broader navigation (DXA-05), recorded demos (DXA-11),
flagship selection (DXA-09), repository homepage and GitHub settings, product code, architecture documents, `.github/`,
governance policies, hooks, role registry, agent configuration, any field of another ticket.

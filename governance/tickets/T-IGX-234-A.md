# T-IGX-234-A | BV-03: publish the R3 README and reconcile the public documentation contract

Implementer session: local_7498cdd3-a51f-4606-aa99-2a9271983cbb
Mandate: governance/mandates/M-000.yaml
Base: origin/development 33c9ce076

## Scope

- Root `README.md` becomes the accepted R3 candidate (BV-01/BV-02) plus Operator decision D1: the North Star
  graphic links to a new full-size view page. The root README is an Operator-ordered change and is merged by the
  Operator only (protected path).
- New full-size view page for the North Star graphic (D1); the graphic itself is unchanged.
- Five public reader documents: LKW is described as the earlier reference application, and stale licence-name
  references are aligned with `LICENSE` (D2; licence terms unchanged).
- Five docs contract test modules: README-only assertions that encoded the superseded DXA-03/04 layout are replaced
  by equivalent R3 structure checks (category A); wording-bound assertions are rewritten as semantic markers that
  keep the same claim boundary (category B). No README length limit; no protection removed.
- Pre-existing failures outside the README contract (category C) are not fixed here.

## Test contract

- `uv run pytest tests/unit/docs`
- No failure ID appears that is not already failing on the unmodified base `33c9ce076`.

## Write set

- `README.md`
- `docs/project/assets/public/autonomous-organization/fullsize/autonomous-organization-hero.md`
- `docs/project/community/PUBLIC_DOCUMENTATION_MAP.md`
- `docs/project/overview/INTERGRAX_PUBLIC_POSITIONING.md`
- `docs/project/overview/WHY_INTERGRAX.md`
- `docs/project/proofs/PROOFS.md`
- `docs/project/proofs/PROOF_LIBRARY.md`
- `governance/tickets/T-IGX-234-A.md`
- `tests/unit/docs/test_builder_quickstart_contract.py`
- `tests/unit/docs/test_proof_library_public_contract.py`
- `tests/unit/docs/test_public_partner_collaboration_contract.py`
- `tests/unit/docs/test_public_reader_documents_contract.py`
- `tests/unit/docs/test_public_readme_contract.py`

## Out of scope

- DXA and other roadmaps (D3), licence terms, existing graphics, governance mechanisms.
- Pre-existing category C failures in `tests/unit/docs`.

## Lifecycle state

quality_gate

## Review

Independent read-only review (not an implementer session of this ticket): PASS WITH NOTES, no blocking findings. Findings on the maturity marker wrap, the North Star guard and fenced-code anchors were fixed in the follow-up commit; the shared LICENSE header wording in four public documents is left out of scope (pinned by four test modules).

# PT-G01 gap diagnosis (T-IGX-115-I)

Recorded at HEAD `e75d9a98a` (worktree branch on development `3da2fec10`). Diagnosis only: no gate, ledger or FRZ row is changed, nothing is registered in the ENT manifest, red-first is n/a.

## Verification runs

| Run | Result |
|-----|--------|
| Steps 1 of the signed plan (pytest) | `43 passed in 64.58s` |
| `uv run python scripts/maintenance/check_seam_ledger.py` | exit 0, `check_seam_ledger: OK` |

## Items

| Item | Definition source | Tracked coverage | Remaining gap | Proposed write set | Proposed seeded red (assertion) | Held from G2 | Owner of open decision |
|------|-------------------|------------------|---------------|--------------------|---------------------------------|--------------|------------------------|
| S10 seam ledger and closed-world (A4-011) | `WP12_DAG.md:85`; `arch_freeze_program/RW_PLAN.md:456` (NT-ROW-004). `TL-FIX-A S10` text itself: `NOT_DEFINED` | `scripts/maintenance/check_seam_ledger.py`; `test_faudit_remediation.py`; `check_intergrax_no_applications_imports.py` | no closed-world assertion over the seam ledger; planned test file absent | `tests/unit/architecture/test_g01_seam_ledger_closed_world.py` (new) | seed an undeclared cross-seam import in a temporary tree and assert the finding list names it | not determined | seam ledger owner (publishes the closed-world rule) |
| EBH-3 scan extension (A5-001) | `WP12_DAG.md:85`; `RW_PLAN.md:467` (NT-ROW-015) | `test_ebh_3_dependency_ownership_gate.py:22` already scans `intergrax`, `agents`, `applications` | `scripts`, `testing_support`, `platform_proofs` listed as uncovered (`:24`); planned test file absent | `tests/unit/architecture/test_g01_ebh3_scan_roots.py` (new) | assert every uncovered root is either scanned or listed with a recorded disposition; seed a root with a forbidden import | not determined | PT-G01 owner with EBH-3 owner |
| EBH-3 leakage (A2-009) | `RW_PLAN.md:458` (NT-ROW-006), owner PT-WA `T-IGX-043-G` | `test_wa_integrations_shared_leakage.py` (roots `agents`, `applications`, with an allowlist) | owned by PT-WA, not by PT-G01 | none | none | n/a | PT-WA |
| Construction gate S9 (A3-026) | `WP12_DAG.md:85`; `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md` `FRZ-BND-05`; finding EQOA-A3-026 (`OWNER_DECISION_REQUIRED`). `S9` text: `NOT_DEFINED` | `NT-BND-05` (`RW_PLAN.md:39`, `RED_AT_PREFIX`, T-IGX-043-H) | no gate over cross-layer constructors | new test file, path `NOT_DEFINED` | seed a cross-layer constructor outside composition and assert it is reported | not determined | ARCH-FREEZE B7 (downgrade BND-05 or add the gate) |
| S4a profile parity | `WP12_DAG.md:85`. `S4a` text: `NOT_DEFINED`; nearest finding EQOA-A8-003 (mirrored profile models, no parity test) | none found | which models are canonical is undecided | `NOT_DEFINED` | after the ruling: assert field-set equality per mirrored pair | not determined | ARCH-FREEZE (DUP-X scope) |
| S7a direct serving | `WP12_DAG.md:85`. `S7a` text: `NOT_DEFINED`; related A4-040 (direct `uvicorn.run`), W-B Part G | none found | scope of A4-040 ruled out of packet 1 until ENTRY | `NOT_DEFINED` | assert no application calls `uvicorn.run` outside the hosted runner | not determined | Operator Q4 (W-B Part G or RW-SUPPLY) |
| S11 AST check | `WP12_DAG.md:85`. `S11` text: `NOT_DEFINED` | DP-14 AST slice is `T-IGX-046-H` (`check_agent_registry_bypass.py`) | whether S11 is anything beyond DP-14 is unknown | `NOT_DEFINED` | `NOT_DEFINED` | not determined | PT-G01 definition owner |
| AB-20 gate-scope extensions | `WP12_AUTHORIZATION_REQUESTS.md:151` | design only | Campaign B design item; recorded only | none | none | n/a | WP-1 / WP-2 / WP-7 owners |
| `T-IGX-046-F` scaffold | `governance/tickets/T-IGX-046-F.md` (`draft`, digest pending) | RC-1 scaffold only | proposed default: superseded by the 115 slices; the scaffold is not edited here | none | none | n/a | orchestrator |

## Open points

- The `S4a`, `S7a`, `S9`, `S11` and `TL-FIX-A S10` definitions were not found by `git grep` in tracked qualification documents. Proposed default: the owner publishes them before implementation.
- `WP12_TICKETS_DRAFT.md:120` assigns eight findings to PT-G01: A3-026, A4-011, A4-016, A2-009, A8-003, A7-021, A4-040, A5-001. A4-016 is carried by `T-IGX-043-H` (PT-WB); A7-021 did not reproduce.
- Ordering gap: the DAG puts PT-G01 before PT-WA and PT-WB, yet slices of both have landed. Recorded only.
- Prerequisites DS-2, M1 and AR-26 were not verified. Downstream: PT-Q02, PT-S06 (`T-IGX-053-I`). PT-G02 is separate (`T-IGX-046-G`).
- Implementation is proposed as a plan amendment before G2. FRZ rows FRZ-BND-01..03, FRZ-OWN-01, FRZ-OWN-04, FRZ-DOC-02, FRZ-DOC-04 are not promoted.

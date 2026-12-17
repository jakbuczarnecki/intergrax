# Campaign B omega run set (AFS-W6-01)

Status: PARTIAL evidence record. AFS-W6-01 acceptance ("run set complete and reproducible at the pinned SHA") is NOT claimed: heavy waves are NOT RUN and W19 is not dispatched.

Specification: `docs/project/maintainers/delivery-specifications/ARCH_FREEZE_DELIVERY_SPECIFICATION.md` (AFS-W6-01). Preregistration: `CAMPAIGN_B_OMEGA_CHARTER.md` and `docs/project/maintainers/qualification/enterprise_quality_oversight/campaign_b/campaign_b_omega_manifest.v1.json` (committed before any run listed here). Earlier partial record: `RUN_SET_LIGHT_AFS_W6_01.md`.

Pin: `42c33f636371eb84c6ec15ae4e6c3a29d8505401` (origin/development). `git diff --stat bcb445293 42c33f636 -- intergrax agents applications` is empty, so the product tree equals G2 `bcb445293091656b47c22d6589b23398c0c23666`. Executor: AFS-W6-01 implementer session; not an independent audit (AFS-W6-02).

## Results per wave

Legend: PASS = run in this record at the pin; PASS@18f8c0f = passed in `RUN_SET_LIGHT_AFS_W6_01.md` at development `18f8c0f39` (same product tree), NOT re-run at the pin; NOT RUN = no result.

| Wave | Case | Class | Result | Evidence |
|---|---|---|---|---|
| W00 | R00 | light | PASS@18f8c0f | light record, exit 0 |
| W01 | R01a | light | PASS@18f8c0f | exit 0 |
| W02 | R01b | light | PASS@18f8c0f | exit 0 |
| W03 | R02 | light | PASS@18f8c0f | 242 passed |
| W04 | R03 | light | PASS@18f8c0f | exit 0 |
| W05 | R04 | light | PASS@18f8c0f (14 skipped, not a certifying pass) | tracked probe copy |
| W06 | R05 | light | PASS@18f8c0f | exit 0 |
| W07 | R06 | heavy | NOT RUN | see heavy list |
| W08 | R07 | heavy | NOT RUN | see heavy list |
| W09 | R08 | heavy | NOT RUN | pt_b01 |
| W10 | R09 | light | PASS@18f8c0f | 64 passed |
| W11 | R10 | heavy | NOT RUN | see heavy list |
| W12 | R11 | light | PASS@18f8c0f | 48 passed |
| W13 | R12 | heavy | NOT RUN | see heavy list |
| W14 | R13 | heavy | NOT RUN | see heavy list |
| W15 | R14 | light | PASS@18f8c0f | 37 passed |
| W16 | R15 | heavy | NOT RUN | pt_b01 |
| W17 | R16 | heavy | NOT RUN | pt_b01 |
| W18 | R17 | light | FAIL@18f8c0f | STALE, DF-035 (deferred, not repaired) |
| W19 | EBH7-REPLAY | external | PRECHECK PASS; dispatch NOT RUN | runner precheck at the pin, log sha256 (16) `968796ff2cd5b0fd`; the dispatch needs the Operator go (AR-53, DP-61) |
| W20 | R20 | light | PASS@18f8c0f | exit 0 |
| W21 | R21 | light | PASS@18f8c0f | exit 0 |
| W22 | R22 | light | PASS@18f8c0f | 8 passed |
| W23 | R23 | light | PASS@18f8c0f | exit 0 |
| W24 | R24 | light | PASS@18f8c0f (6 passed, 4 skipped) | tracked probe copy |
| W25 | R25 | heavy | NOT RUN | see heavy list |
| W26 | S01 | light | PASS@18f8c0f | 1 passed |
| W27 | S02 | light | PASS@18f8c0f | 9 passed |
| W28 | S03 | heavy | NOT RUN | pt_b02 |
| W29 | A6-006 | excluded | EXCLUDED | Operator ruling 2026-12-17 (delegated), vendor keys; not run, not counted as PASS |
| W30 | FS-1 | light | PASS (39 rows) | log sha256 (16) `a8846d47d8bc8015` |
| W31 | FS-2 | light | PASS (37 rows) | `61ea482d507b3e69` |
| W32 | FS-3 | light | PASS (41 rows) | `afb2dd6b5679b2cb` |
| W33 | FS-4 | light | PASS (45 rows) | `277acc62b6049814` |
| W34 | FS-5 | light | PASS (30 rows) | `15ce9256a2bbe501` |
| W35 | FS-6 | light | PASS (33 rows) | `808a2132d2c6df2d` |

Tracked negatives NT-01..16: 3 failed, 115 passed at 18f8c0f (DF-036, not repaired; see the light record). Not re-run here.

Family sweeps are structural (row count, AFS task resolution, trace presence) over 225 FRZ rows; they say nothing about product behaviour (definition in the charter). New runner and tests: `tests/qualification/campaign_b_omega/run_campaign_b_omega.py`, `tests/unit/campaign_b/test_campaign_b_omega_manifest.py` (5 passed, log sha256 (16) `b3ff4f7827023643`).

## Heavy waves: exact commands and CI coverage

Commands are those preregistered in the manifest (with `--basetemp .tmp/pt/w601o/<case>`); run each from a clean checkout at the pin.

CI heavy profiles (`ci-run --profile <p>` of the governance CLI, SHA-bound: qualification_sha = the pin; it passed earlier at `a3777b965e39a93c12a8cab114448f1fe888c38d`, a different SHA, so it must be dispatched again at the pin):

- `pt_b01`: W09 R08 (whole `tests/qualification/tenant_x`), W16 R15 (whole `dup_x` plus the roadmap_replay_x node), W17 R16 (whole `trace_x`).
- `pt_b02`: W28 S03 (`tests/qualification/harness_01 -q --maxfail=3`).

No CI profile covers (Operator-mode local runs, each in its own process):

- W07 R06, W08 R07, W11 R10, W13 R12, W14 R13: pytest commands as in the manifest.
- W25 R25: `python -I scripts/qualification/campaign_b_w2_alpha/scripts/r25_impact12.py .tmp/pt/w601o/r25-out`.
- W19: GitHub dispatch of profile `ebh7_p3_l3` (needs Operator go AR-53 and DP-61; the runner only prechecks).

## DF candidates (not fixed)

- DC-1: the family sweeps FS-1..FS-6 had no definition in the repository; this record defines them structurally (charter). A semantic definition, if wanted, needs a decision.
- DC-2: R04 and R24 pass with skipped tests (14 and 4); as certifying evidence they are weak.
- Existing: DF-035 (R17 STALE), DF-036 (3 NT red tests).

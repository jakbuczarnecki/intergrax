# DW2 A2-043 - closure SHA per surface found in records and history

Item ECS-S5-27-DW2, finding A2-043 (WB07, area record ECS-S5-21). Base revision `6e0837090cf3301c1fb28e72c70fd3f24b846022`.

## 1. Basis
`ECS-S5-21/V_AUD_INDEPENDENT_VERIFICATION.md` (A2-043 section): four surfaces changed after baseline `258bbf6ab`; the producer records name `258bbf6a` as baseline, not as a certification SHA; missing input: the certified closure SHA per surface and an independent requalification record (HARNESS-W4 owner with the independent verifier role).

## 2. Closure SHA candidates
Source for every SHA: roadmap `docs/project/maintainers/plans/PLATFORM_ENTERPRISE_COMPLETION_ROADMAP.md` closure table (lines 2011, 2036, 2042; EBH-2H also line 441). The surface-to-stage assignment is my inference from the stage subject; no record lists the four surfaces per stage. Commit counts: `git rev-list <sha>..HEAD -- <surface>` at the base revision.

| Surface | Candidate stage | Closure SHA (resolves in git) | Date | Commits on surface since SHA | Since 258bbf6ab | Record state |
|---|---|---|---|---|---|---|
| `intergrax/runtime/resilience` | HARNESS-W4 | `f38e455ccc391dad9a6a64d7867a33cfc5c9b21d` (roadmap line 2042: independent exact-SHA parent closure accepted) | 2026-09-26 | 16 | 1 | See note A |
| `intergrax/runtime/execution` | HARNESS-W4 | same `f38e455cc...` | 2026-09-26 | 81 | 29 | See note A |
| `intergrax/llm_adapters/__init__.py` | EBH-2E | `6fa75172468461dc084a2221a5fdff6f23c1fa1c` (roadmap line 2011: accepted after independent GitHub audit) | 2026-09-23 | 0 | 0 | no change since closure; the file was last changed 2026-09-20, before this SHA |
| `intergrax/memory/default_memory_control_plane.py` | EBH-2H | `86fafaa24ccdfb47faba44ddcec1b6eaec5bf195` (roadmap line 2036 and 441: independent exact-SHA audit accepted) | 2026-09-26 | 3 | 0 | closure SHA is an ancestor of the baseline; the 3 later commits (de384336d, 25aaa1bfd, 4b0f927a2 range) all precede 258bbf6ab (2026-11-15) |

Note A: `ENTERPRISE_EXECUTION_SCALE_RESILIENCE_W4_PARENT_RECERTIFICATION.md` is bound to audited HEAD `e8b51e2a1` and its own status line says "READY FOR AUDIT (not CLOSED)", while the roadmap row cites that document as accepted at `f38e455cc`. The two records disagree; which is authoritative is not decided here.

## 3. Findings
- Every candidate SHA exists in git and is an ancestor of `258bbf6ab`.
- Post-baseline drift (the part the finding is about) is on `runtime/resilience` (1 commit, `c91e2c8ac`, 2026-12-08) and `runtime/execution` (29 commits at the base revision; the AUD counted 27 across the four surfaces at `dda5f6975`). `llm_adapters/__init__.py` and `default_memory_control_plane.py` have none.
- The AUD's "record found" label stays withdrawn: no record binds a closure SHA to the post-baseline delta.

## 4. What remains (nothing decided here)
- Owner of record: HARNESS-W4 owner. Needs to (a) confirm which closure SHA is the certified one for the two W4 surfaces (note A), (b) accept or replace my stage assignment for the four surfaces, (c) the independent requalification at the joint revision (ECS-S6-01 per the closure record). No test was run for this finding.

# PT-Q02: AFS-W4-01, range a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999

**SUPERSEDED by the audit [`PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md`](../audits/PT_Q02_W4_01_AUDIT_a73d15ab3_4d605cc0c.md) (verdict there); kept as the preparation record, not updated below this line; no certification run, no activation**

**Verdict: see the audit.** The text below was prepared by goal item AFS-W4-01-P371, which is not the independent auditor.

## 1 Subject and SHAs

| Name | Value |
| --- | --- |
| Range | `a73d15ab341b30e9748aad03894f6faa75ad4e09`..`4d605cc0ce7ed1a469ee4b9a42441a91e411d999` (5539 commits, 9167 files) |
| G2 | `4d605cc0ce7ed1a469ee4b9a42441a91e411d999`, tree `94974dc4f2505c42326b859f217c6225c450f12a` |
| `development` head read | `9e3589c300510c263b2e6a5ae684e6ba97e3b2a1` |
| G2 of the previous verdict | `75879377930b61c29c420ae3ab7aad2db47abc4e` |
| Delta to read anew | `7587937793`..G2: 92 commits, 256 files, 55 of them on held paths |

## 2 Scope

All product and IIAC changes in the range, and G2 determinism (E-14). Specification `ARCH_FREEZE_DELIVERY_SPECIFICATION.md`, sections 1.8a and 1.8b phase C, task block AFS-W4-01. A finding is a violated mandatory condition.

## 3 Determined by reading and git (preparer; auditor to confirm)

| Check | Result |
| --- | --- |
| G2 is an ancestor of `development` | yes |
| Previous G2 is an ancestor of G2 | yes |
| Held-path diff G2..`9e3589c300` | 0 paths |
| Last commit on `development` changing a non-`docs/` path | `4d605cc0ce` |
| Paths differing G2..`9e3589c300` | under `docs/` only |
| Freeze record | `FREEZE_HOLD`, `g2_sha` = G2 |
| `FINAL_INDEX.json` | `g2_commit` = G2 |
| SHA ladder G2 row | G2, `LOCKED`, OD-AF-99, not ratified; R, FCS and M3 to be re-pinned |
| `.github`, `scripts`, `pyproject.toml`, `uv.lock` between the two G2 | no difference |
| Previous report on `development` | sha256 `e705fe9e8b6c672cd4266cd6684235794f04d439a36028aa66aab9b29d2f7778` |
| `verify_held_path_freeze --repo-root . --head HEAD` at `9e3589c300` | exit 0, 0 held paths changed since G2 |
| `check_arch_freeze_manifest_drift.py check --root .` at `9e3589c300` | exit 0, the final manifests of G2 match the HEAD tree |
| `verify_iiac_policy_activation` at `9e3589c300` | exit 0; `IN_FORCE` from `70e2f27fbc` (bound to the previous G2); product qualification at HEAD `IN_FORCE_PRODUCT_NOT_CERTIFIED` (55 product paths since `7587937793`) |

Carry-forward candidate (section 1.8a rule 2; needs the auditor's own equivalence statement): the verdict for `a73d15ab3..7587937793`, and through it the FRZ-SEC-06 analysis, for inputs unchanged between the two pins.

## 4 Still determinable by reading (auditor)

- E-14 determinism and the history entry: OD-AF-99 supersedes OD-AF-74 and the never-effective pins of OD-AF-88, 91, 92, 95 and 97.
- The 55 held files: the tenant gates for tools, queues, hosts and `/runs` admission; fail-closed behaviour; changed signatures and removed definitions with their callers; static import resolution.
- Tier boundaries and the 12 added `noqa` lines (RB-2 g9 dossier draft, section 4).
- Changed tests and testing support (36 added or modified `test_*.py`, plus helpers and fixtures): weakened assertions, rebound sentinels, pin literals, the added compat-X and replay-X dispositions.
- IIAC: no protocol change and whether the impact matrix needs regeneration.
- Gate non-weakening, including the accepted false hits of OD-AF-90 and OD-AF-93 and the option A removal of F5 (OD-AF-94).
- The open items listed in OD-AF-99 and their classes; observations N-1..N-8 and O-1..O-11 of the previous report, carried or closed.

## 5 Needs a run (not available)

| Item | Why reading is not enough |
| --- | --- |
| Product and tenant tests of the delta at G2 | No full CI run exists at G2; the only full run of the package (52156543680 at `82c0e98eeb`) failed |
| `ci full`, `pt_b01`, `pt_b02`, `pt_v03` with G2 or an input-identical candidate | Previous runs have other held inputs |
| PT-V04 and the PT-B rows outside the CI profiles | Not run for this G2 |
| 56 replay-X rows | PENDING VERIFICATION |
| Posix-only and provider paths | Environment dependent |

The auditor states whether a verdict is possible by reading alone, as the previous one was (it ran no test and read CI results), or waits for the runs of the final certification runbook.

## 6 Per-item verdicts

| Item | Mandatory condition | Violated | Evidence |
| --- | --- | --- | --- |
| E-14 | G2 deterministic | ________ | |
| Product delta | no blocking defect in changed behaviour | ________ | |
| IIAC delta | no unauthorized change of protocol or authority inputs | ________ | |
| FRZ-SEC-06 input | fail-closed provenance not weakened | ________ | |
| Gate non-weakening | no gate or test relaxed in the delta | ________ | |

## 7 Verdict, observations, independence, limits

________ (auditor).

Register row to file after the verdict: `| AFS-W4-01 | PT-Q02 | a73d15ab3..4d605cc0ce7ed1a469ee4b9a42441a91e411d999 | <verdict> | <auditor id> | <report file> | <sha256> |`

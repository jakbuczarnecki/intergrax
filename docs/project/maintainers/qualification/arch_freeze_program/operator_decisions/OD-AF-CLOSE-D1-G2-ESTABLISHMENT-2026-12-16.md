# APPLICATION - OD-AF-CLOSE-D1 establishment of G2 @ 35fbfa7ff

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-CLOSE-D1-G2-ESTABLISHMENT-2026-12-16 |
| **Stage** | ARCH-FREEZE AF-CLOSE (item AFS-G2-02) |
| **Basis** | `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md` **OD-AF-CLOSE-D1**, DECIDED 2026-11-26 (existing decision; no new Operator ruling is recorded here) |
| **Date** | 2026-12-16 |

## Authority

Decision **OD-AF-CLOSE-D1** (DECIDED 2026-11-26): **G2** is the `development` commit after the last product change; from G2 a hard held-path freeze applies (product paths, `pyproject.toml`, `uv.lock`, `scripts/`, `.github/`, IIAC paths), enforced by a CI guard (`scripts/governance/verify_held_path_freeze.py`).

## Application (AFS-G2-02)

AFS-G2-02 applies that decision at one commit:

| Item | Value |
| --- | --- |
| G2 | `35fbfa7ff5d04ab10b72f9d1e93f9ddda4cf0ea3` |
| G2 tree | `2377ca58b87eaadb2d6206a4b6dba63765efd8c9` |
| Basis | the `development` commit after the last product, test and classifier change |
| Candidate gates evidence | AFS-G2-01, PR #2114 (`AFS_G2_01_CANDIDATE_GATES_RECORD.md`) |

Effects of the application: the `G2` row of `ARCH_FREEZE_SHA_LADDER.md` carries the SHA; `held_path_freeze.v1.json` is `ACTIVE`, phase `FREEZE_HOLD`, with this file as its activation history entry and no exceptions.

## Not decided here

No new Operator ruling. No change of the decision text, of the held-path set, or of any qualification status; no exception under the freeze; no claim about R, FCS, M3 or ARCH-FREEZE closure.

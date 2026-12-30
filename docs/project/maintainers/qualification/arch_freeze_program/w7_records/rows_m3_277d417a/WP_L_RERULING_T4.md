# AFS-W7-05-P317 addendum: FRZ-PRD-01 and FRZ-PRD-02 at T4 `277d417a70050850833c078bab1818be92d36145`

Recorded from the independent row auditor's reply (item id in the title).

| Row | Verdict at T4 | What it rests on |
| --- | --- | --- |
| FRZ-PRD-01 | EXCLUDED (X-1), stays OPEN | `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md:114` (OD-AF-24); `ARCH_FREEZE_DELIVERY_SPECIFICATION.md:60` (X-1); `PLATFORM_ENTERPRISE_FREEZE_ACCEPTANCE_CHECKLIST.md:68` and `:97`; `ARCH_FREEZE_FRZ_ACCEPTANCE_MATRIX.md:149` |
| FRZ-PRD-02 | EXCLUDED (X-1), stays OPEN | register `:114`; specification `:60`; checklist `:68` and `:90`; matrix `:150` |

**Correction to my verdict file:** both rows cite "X-1 (OD-AF-18)", and OD-AF-18 is the wrong decision to rest them on.
- The OD-AF-18 register row (`:40`) covers only FRZ-SEC-05/06 (E2B, Modal and Daytona providers). It does not name PRD-01 or PRD-02.
- The decision that ratifies Path B for FRZ-PRD-01 and FRZ-PRD-02 by name is OD-AF-24 (2026-12-16; record `OD-AF-24-PATH-B-FLAGS-2026-12-16.md`), alongside DP-34 and DP-35.
- The specification's X-1 row lists OD-AF-18 among its decision references but does not list OD-AF-24. That is probably where my citation came from.
- The verdicts do not change. Whoever rebinds them should cite "X-1 (OD-AF-24; DP-34, DP-35)".

**Bearing of `git diff --name-only ef79ae447d 277d417a70`:** nothing in it changes these two verdicts.
- The specification, checklist, matrix and OD-AF-24 record are unchanged from T3 through `origin/development` `f995d383df`.
- The register gains OD-AF-77 and OD-AF-78 up to T4 (later rows follow after it). Neither concerns these rows.
- `SFX_CAPABILITY_INVENTORY.json` has a changed line mentioning the PROD-Q live slice. It lifts no exclusion.
- `test_prod_q_p0_integrity.py` changes imports, formatting and a bounded wait after SIGKILL. No evidence for these excluded rows depends on it.
- OD-AF-82 point 1 (product tree versus test files) does not affect them. Its point 2 extends X-1 to FRZ-DOC-06 and FRZ-DEBT-02 only.

**Not verified:**
- The original text of DP-34 and DP-35. I saw only the checklist's citation and the summary in `DS4_DECISION_RECONCILIATION_RECORD.md:27-28`, whose DP-35 line does not list PRD-01.
- The source of OD-AF-18, a session record that the register places under `.tmp/`.
- `AFS_W5_02_PATH_B_FLAG_DECISION_RECORD.md`, the per-row text that OD-AF-24 approves.
- Whether T3 to T4 leaves product code, scripts and workflows untouched for my other ten rows. I took that from the carry-forward audit.
- No tests were run, and nothing was committed or edited.

DONE: FRZ-PRD-01 and FRZ-PRD-02 are EXCLUDED (X-1) at T4 277d417a70050850833c078bab1818be92d36145; the decision citation should read OD-AF-24 with DP-34 and DP-35, not OD-AF-18.

# DECISION - OD-AF-29 (W7-05) R21a..R21h and the held-path fix-pack (option A)

| Field | Value |
| --- | --- |
| **Record ID** | OD-AF-29-W7-R21-HELD-PATH-FIXPACK-2026-12-19 |
| **Stage** | ARCH-FREEZE AFS-W7-05 (R21 rulings; held-path method for the OD-AF-28 class C changes) |
| **Basis** | Operator chat reply on 2026-12-19T09:32+01:00, verbatim (Polish): "Tak, zatwierdzam wszystkie rekomendowne opcje. Kontynuuj autonomicznie roadmapę." It answered an escalation that offered (1) options A/B/C for the held changes, A recommended, and (2) R21a..R21h, option (a) recommended for each. Authority: Operator. Ratification of this record is the Operator's merge. |
| **Date** | 2026-12-19 |
| **Transcribed by** | AFS-W7-05 implementer, on the orchestrator's instruction |

## Status

DECIDED (Operator approved option A for the held changes and option (a) for each of R21a..R21h, 2026-12-19). R22 is not ruled.

## Held-path finding

`held_path_freeze.v1.json`, phase FREEZE_HOLD, honours no exception: any `intergrax/` change against G2 `bcb445293091656b47c22d6589b23398c0c23666` fails `held-path-freeze` (PR #2211, run 50464285948). `HELD_PATH_EXCEPTION_RECORD_FORMAT.md` states: "A needed held change is an escalation and, if accepted, a new G2." OD-AF-28 set only M3'' and did not set a new G2.

## Ruling: option A (one fix-pack integration pull request)

All OD-AF-28 class C product changes land in ONE fix-pack integration pull request, merged by the Operator with a merge commit: PLG-07 (#2211), Q2-D2 (#2213), TEN-01/A8-017 (#2214), CFG R8 C-1, and the conditional CTR-03, BND, REL-10 and OWN-04 items if triggered.

- The new G2 is the last commit of that pull request that changes a held path (precedent OD-AF-W4-01-R1 B2 and the addendum G2'').
- Later commits of that pull request change docs only. They set `held_path_freeze.v1.json` `g2_sha` with a new history entry, the ladder G2 row and the EBH-7 pins.
- FCS is re-pinned to a commit whose held paths equal the new G2 (OD-AF-W4-01-R1 B5).
- The SHA values are named in a later addendum, not in this record.

Rejected: B (individual merges with development red) and C (drop the class C changes).

## Rulings R21a..R21h (each option (a))

Option texts are quoted from the closure plan of AFS-W7-05 (section 2).

### R21a - A4-024 / A4-030 / PDC-D2-R012 (STA-02, 06, CFG-04, 07)
Question: do the landed fixes close A4-024 and A4-030; is D2-R012 (CE-02 NOT ENTERED) outside STA-06?
Ruled: "(a) Closed by fix; the non-production ambient read (`task_memory/store.py:79`, `events/store.py:90`) ratified as documented laboratory selection (never read when `production_mode=True`); D2-R012 outside STA-06, carried by FRZ-DEBT-04 (R14) and DP-38."
Consequence: "STA-02/06 and CFG-04 close as D+E, no code. (b) adds C+T and a new pin; (c) defers the freeze behind a not-entered stage. No criterion weakened: production posture fails closed with red tests."

### R21b - A4-025 ambient env reads (CFG-01, 07)
Question: is the classified closed-world gate (33 reads / 26 files) enough for "no hidden ambient state"?
Ruled: "(a) Accept the classified inventory as evidence, with a D record tagging each read (typed-profile mirror / lab-only / diagnostic); gate stays as a ratchet." The recommendation carried the proviso "provided the record shows no read is a provider/vendor/model selector (those are gated by CONFIG-X FC-3)".
Consequence: "D plus Q4. (b) is large and needs a new pin."

### R21c - W3-06 R5/R6 OpenCV default (CFG-02, 06)
Question: `vision_profile.py:155` and `modality_production_resolver.py:41` default to OpenCV when unset.
Ruled: "(a) Ratify OpenCV as the one documented local deterministic default (in-process, no network/vendor/credential); named expected residual in the CONFIG-X inventory (part of T-1)."
Consequence: "CFG-02/06 close with C-1 only; the residual is visible and ratcheted. (b) widens the M3'' red-first set."

### R21d - CFG-08 gate-meaning extension (reserved C-GATE)
Question: approve a new blocker: a call to a public lab accessor outside a `LabSelectorOptIn` construction?
Ruled: "(a) Approve T-1 exactly (new blocker class; no existing assertion loosened)."
Consequence: "Consequence of (c): CFG-08 cannot pass, since the blind spot that let R8 through stays. Cost of (a): one scanner rule, 2-3 tests, re-entry." Option (b) was recommended only if API hardening is wanted and is not taken.

### R21e - agents/ imports and CX-08/CX-10 (CTL-08, 10)
Question: the gate already restricts agents to contracts leaves and exits 0.
Ruled: "(a) Ratify the gate as the owner decision (no allowlist change); add the gate and `test_wa_agent_import_rule.py` to the CX-08 and CX-10 evidence (T-2); update replay count."
Consequence: "T-2 (small catalog change, replay count 44 -> 46) and re-entry; (b) is D only but narrows what CX-08/10 prove." The recommendation reads: "it puts the gate into the control-plane proof and does not narrow scope."

### R21f - PDC-D2-R005 (STA-05) and PDC-D8-R007 (STA-07)
Question: EX-D2-03 and EX-D8-02 are PASS_SCOPED exceptions (not composed / dormant in shipped hosts).
Ruled: "(a) Out of STA-05/07 (STA-05 = durable stale fences, `test_sxf_q09`; STA-07 = POLICY_DURABILITY classification); the exceptions are cited in both rows and dispositioned in FRZ-DEBT-04 (R14)."
Consequence: "STA-05/07 close as E+D, no new claim. (b) is feature delivery, outside the freeze's no-new-scope posture."

### R21g - HRN-08: row U transport parity and CE-02
Question: record l.312-316: cancel parity tested, pause not exposed on HTTP/MCP; CE-02 assigned to PDC-X by DP-38.
Ruled: "(a) Reclassify pause/resume/autonomy parity as outside frozen scope with a justification record; claim only cancel parity (add `test_runtime_control_cancel_transport_parity.py` to the Q6 run); CE-02 stays with PDC-X and FRZ-DEBT-04 (R14)." The recommendation was conditional: "if the Operator confirms the frozen scope never promised pause parity"; the blanket approval confirms it.
Consequence: "HRN-08 closes as D. (b) is a feature."

### R21h - STATE-X NOT RUN nodes (REC-01/04/06, STA-04/05)
Question: five Redis nodes and the q29 baseline node cannot run.
Ruled: "(a) KNOWN_RED class ENV (I-8) for the five Redis nodes with reopen condition "Redis service available" (same shape as R11); the q29 node: create the baseline worktree at 4ed4c01d under `.tmp/state-x-r1r1-baseline` and run it (E)."
Consequence: "the D record must map each of STA-04/05 and REC-01/04/06 to non-Redis nodes; if it cannot, use (b)."

## No weakening

No acceptance criterion is weakened by any ruling. The held-path method changes how product changes reach `development`, not what any row requires.

## Not decided here

R22 (PLG-07 integration slug/override); the new G2, FCS and M3'' SHA values; any PASS claim, qualification status, FRZ row status, ENTRY or CLOSED; any change of code, test or gate by this record itself.

## Record note (AFS-W7-05 documentation correction; the rulings above are unchanged)

- R21a and R21g quote the pointer "FRZ-DEBT-04 (R14)" for CE-02. R14 is OD-AF-28 R14, the disposition of undisposed register entries under DEBT-04 and DEBT-05. Its prepared list ([`AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md`](../w7_records/AFS_W7_10_DEBT_DISPOSITIONS_R14_O5.md)) contains no CE-02 entry (PDC-D2-R010, R011 and R012 are not listed). The ruling text is quoted as given; read "(R14)" there as not reaching a CE-02 disposition. The CE-02 owner pointers are DP-38, ADR-PDC-02 and the closure record [`AFS_W7_05_CE02_CLOSURE_RECORD.md`](../w7_records/AFS_W7_05_CE02_CLOSURE_RECORD.md). The same "(R14)" appears in R21f for EX-D2-03 and EX-D8-02, whose rows are also not in that list; that is not corrected here.
- R21g covers cancel parity only. It does not claim pause, resume or autonomy parity, and it does not cover any other runtime-control surface. The cancel parity test is to join the Q6 run; no recorded run contains it yet.
- This note adds no status, verdict or Operator decision.

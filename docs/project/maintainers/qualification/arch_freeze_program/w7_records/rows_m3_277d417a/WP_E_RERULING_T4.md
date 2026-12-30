# WP-E addendum: FRZ-HRN-02 and FRZ-HRN-08 at T4 `277d417a70050850833c078bab1818be92d36145` (AFS-W7-05-P315)

Recorded from the independent row auditor's reply (item id in the title). Nothing committed, no tests run. Records below are under `docs/project/maintainers/qualification/`, read at `origin/development` `f995d383df`.

| Row | Verdict at T4 | Change from T3 |
| --- | --- | --- |
| FRZ-HRN-02 | **NOT DETERMINABLE, class P** | none |
| FRZ-HRN-08 | **RESIDUAL** (OD-AF-82 point 3), limitation text still to be written | was NOT DETERMINABLE, class P |

WP-E total at T4: 26 PASS, 1 RESIDUAL, 1 NOT DETERMINABLE. The other 26 rows rest on the carry-forward audit you reported.

## FRZ-HRN-02

**Basis**
- `arch_freeze_program/w7_records/AFS_W7_D1_HARNESS_FINAL_RECORDS.md` ends at section 6, the scorecard at `9d91c8120c`. It has nothing for T3 or T4, and my search of the W7 records found no other A-Z scorecard for either pin.
- My T3 runs still apply: T3..T4 changes nothing in `intergrax/`, `agents/`, `applications/`, `scripts/`, `.github/`, `pyproject.toml` or `uv.lock`.
- OD-AF-82 does not cover this row. It says evidence only, and a row that stays red comes back to the Operator individually.
- The CI job `harness-01-authoring` (run 52013211953, 7 passed) covers public authoring surfaces only, not rows A-Z.

I cannot rule the scorecard from the records: the per-row readings for F, C, G, R, O and `hooks/parity.py` have not been made.

**Required content.** Append to that file `## 7. A-Z scorecard at 277d417a70 (<date>, append-only)`.
- **Opening:**
  - Full T4 SHA and its pin and ratification status as the ladder records it.
  - "Product tree" means product paths (OD-AF-82 point 1).
  - Writer item id, and that the section changes no status.
  - Each run reference names my verdict file section and run name, or a later run with command, exit code, counts and JUnit sha256. T3 runs are labelled as carried to T4.
- **7.1 Classifications:**
  - Rows A-Z as in section 4 of `HARNESS_FINAL_CURRENT_HEAD_CERTIFICATION.md`: 24 ENTERPRISE QUALIFIED; P and W OUTSIDE FROZEN PLATFORM SCOPE - WITH EVIDENCE.
  - The product delta from `9d91c8120c` (374 files, 34 removed).
  - A statement with path:line that each limit text still holds for F (context engine resolver, removed `context_engineering.py`), C (four removed integration files), G (removed `network_egress.py`), R (four removed vectorstore providers), O (`pause.py`, `escalation.py`, `coordinator.py`) and `hooks/parity.py`.
- **7.2 Run references,** one line per row:

| Rows | Runs and limits to record |
| --- | --- |
| A, B | A: harness_01 134 (V03 = run 51832108288 at `2faaf6edf6`, carried). B: invoker gates, toolprov 509, websearch 2; 4 skips; 19 PostgreSQL nodes not shown |
| C, D | C: plug_03 18, plug_04 4, vendor import gates. D: strict composition installed digest, d6 plugin provenance |
| E, F, G | E: session_01 26. F: ce_01 20, ce_02 21. G: sandbox UAEP and sandbox manager posture tests |
| H, I, J, K | H: bg_01 22. I: sched_01 20. J: xd_11 observability (no node for "does not mint execution truth"). K: causal evidence admission paths |
| L, M, N | L: governance 141. M: memory 5. N: gr12 and three MSE files, with OD-AF-42 ruling 6 |
| O, P, Q, R | O: see 7.3. P: state_x 747, 6 skipped. Q: d6 secrets (no node for "tenant refs"). R: vectorstore cross-tenant isolation (PgVector skipped) |
| S, T, U, V | S: config_x 199. T: inspect_01 97, OD-AF-42 ruling 7. U: ctrl_x 79 and cancel parity test only. V: host_01 20, mcp_server_x 183 |
| W, X, Y, Z | W: none. X: capability discovery composition and gate tests (no host wires it). Y: three breaker files. Z: runtime security tests, cross-tenant file, `test_sec_ent.py` |

- **7.3 Row O:** probe results, script and JUnit digests, command, the path3 message difference, the observation node, what was not probed, OD-AF-47 ruling 7.
- **7.4 Invariants INV-1..34:** runs and recorded limits (INV-4 hash only; INV-15; INV-17 exception OD-AF-44; INV-23; INV-27 three absence paths; INV-30).
- **7.5 PARTIAL, GAP and TARGET reading:** the HRN-08 limitation below.

## FRZ-HRN-08

**Basis**
- Checklist line 297: "no PARTIAL/GAP/TARGET remains in frozen scope".
- No classification uses those words (certification line 83).
- At T4, `intergrax/runtime/hooks/parity.py:50` (`BEFORE_LLM_INFERENCE`) and `:52` (`BEFORE_LLM_OUTPUT`) are `NOT_WIRED`, and `:51` (`AFTER_LLM_INFERENCE`) is `PARTIAL`.
- OD-AF-82 is recorded as ratified and names this row.

**What point 3 covers:** the two `NOT_WIRED` points and "10 `NOT_COMPOSED` entries not covered by the earlier decision", as outside frozen scope and recorded as RESIDUAL with a limitation.

**What it does not cover**
- `parity.py:51`. Its authority is OD-AF-64 point 4, ratified by OD-AF-67.
- Row U pause, resume and autonomy parity. Its authority is OD-AF-29 R21g.
- CE-02, and global backup/restore, which certification section 15 lists as TRACKED FREEZE DEBT.
- HRN-02, any row status by itself (the record says "Recorded only"), or any other SHA.

**Gap to close in the limitation text**
- The composition manifest at T4 lists **11** `NOT_COMPOSED` entries, not 10: EX-L-04, L-10, L-14, D1-03, D1-05, D1-06, D2-03, D3-02, D5-02, D7-02, D8-02.
- OD-AF-82 names neither the ten nor the earlier decision. Several earlier decisions touch individual entries, so I cannot tell which one is excluded.
- The limitation must list all 11 and the 2 points, each with its authority. An entry with neither point 3 nor an earlier decision goes back to the Operator.

## Not verified
- Which of the 11 entries point 3 excludes, or each entry's composition state in code at T4.
- The CI job log or artifact; the 7 passed figure is yours.
- The T4 ladder and pin ratification status.
- Whether OD-AF-67's wording limits OD-AF-64 to G2 `4b391807`. I read its SHA as attaching to OD-AF-12 only.
- The authority for the global backup/restore debt, and the CE-02 closure record at T4.
- The five sets of per-row readings listed for HRN-02.

DONE: at T4, FRZ-HRN-02 is NOT DETERMINABLE (P, A-Z scorecard section owed) and FRZ-HRN-08 is RESIDUAL under OD-AF-82 point 3, with the limitation record owed and the 11-versus-10 entry count to reconcile in it.

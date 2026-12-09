# K0.4 plan: AF-CLOSE absorption inventory (WORKLIST)

## Context

AF-CLOSE decision D-2 moved all remaining pre-G2 product and tooling work into lanes K1-A..K1-F and K3.
The work is listed in several overlapping registers. This task produces one de-duplicated list:
`.tmp/session/arch-freeze/close/WORKLIST.md`. That is the only file written after `GO K0.4`.
No commit, no branch switch, no pytest, no product edit.

## Sources (located at HEAD `646e63953`)

| Key | Source | Known now |
|---|---|---|
| EC7 | `.tmp/session/ec-v7-a-r2/{a03-a05,a06-a07}-dispositions.md`, `final-report.md`, `operator-decision-packet.md`; `agent-env/plans/ec-v7-a*.md` | Part D `7ff094a24` is on HEAD. Open: schedule-store ports, 3 enqueue sites, A03 two import callers, A06 E2-E4 (`e4857f515` NOT on HEAD), A07 / 043-M tail. A01/A02 look covered by 077-A/B (verify). |
| T77 | `governance/tickets/T-IGX-077-{A,B,C}.md` + plans; `seam_ledger_lib.py`, `closed_world.py` | Commits on HEAD; tickets still `plan_approved`. |
| ECF | `.tmp/session/ec-campaign-f/{OPERATOR_DECISION_PACKET,EXECUTION_EVIDENCE}.md` | Group B = OD-FC3, OD-FC1R, OD-SERVE, OD-DYN, OD-REC-E, OD-ENQ. Item text not found on disk so far (packet cites a chat packet); it also names the retired `rw-train` branch. |
| KR | `arch_freeze_program/known_red_register.v1.json` + `.md` | 28 rows, 20 FIX / 8 ENV. FIX includes KR-03, which the brief omits. |
| RW | `arch_freeze_program/rw_plan.v1.json`, `RW_PLAN.md` | 39 CODE_FIX rows; 3 have no owner ticket (FRZ-FRZ-10, TEN-02, TEN-07); `lane_order`, `serialization_pairs`, `overlap_hotspots`. |
| FIND | `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md` | FIND-AF2-01..23; 21 is resolved. |
| PKG-G | `governance/tickets/plans/PLAN_T-IGX-076-A.md:219` | 4 tasks (one gate run, registry cleanup, annex confirmations, gaps outside A-F). |
| PT | tickets 043-*, 051-*, 053-I, 065-A, 073-E + plans | Mixed states; many have commits. "Ticket exists" says nothing about done or not done. |
| GATE | brief cluster table; `.tmp/session/af-g/gate-unit-4.log` (UTF-16; earlier runs `gate-unit.log`, `-2`, `-3`; `coverage-decision.txt`) | Totals match: 545 failed, 25 errors, 13560 passed. It lists 545 `FAILED` and 25 `ERROR` node ids; only 1 `FAILED` line has a message and there are 44 `E ` lines, so most causes are not in the log. The log itself prints no SHA seen so far. |

(`arch_freeze_program/` is under `docs/project/maintainers/qualification/`.)

## Method

1. **Gate log.** Decode `gate-unit-4.log`, group all 570 node ids by test file, and match them to the clusters using
   the log's detail plus static grep of the named symbols. A cluster count the log cannot confirm keeps the brief's
   number, marked `UNVERIFIED (brief)`. All node ids not tied to a cluster go into "triage" rows grouped by test
   directory and lane, so the 570 are fully accounted for. The invoker cluster is `owned by K0.1`.
2. **Harvest** every source into raw records (source ref, claim, paths, FRZ ids). Large JSON is parsed with
   scratchpad Python (`python -I`). Reading stays within the sources above, their cited paths and ticket plans.
3. **State check per record**, by read-only git and grep at HEAD:
   `OPEN` | `LANDED_UNQUALIFIED` (code on HEAD, proof or closure missing: verification-only row) |
   `VERIFY` (cannot be decided statically) | `K0.1/K0.2` (already owned). The "none implemented-qualified" claim
   about RW rows is not read as "none implemented". A row is dropped only into the exclusion appendix, with a citation.
4. **De-duplicate.** One row per distinct change (same defect and same write set). All other references become
   aliases on that row. Expected merges: ECF OD-REC-E/OD-ENQ with the EC7 A05 residuals and 051-E; KR-04 with the
   governance-identity gate cluster; KR rows with PT-* owner nodes; KR-13/14/15 with PKG-G task 2;
   FIND-AF2-12 with the 051-D/E RW rows; FIND-AF2-09 with 051-A; FIND-AF2-10 with 051-B.
   Rows sharing only a ticket stay separate. An unproven merge stays as two rows with a "possible duplicate" note.
5. **Write sets.** Do not use `ticket_write_sets` as is: `scripts/governance/build_rw_plan.py:333` truncates it to
   80 paths (A, B, C, G, H and 051-A sit exactly at the cap) and it comes from a path scan of the plan text.
   Derive per row from the ticket plan's edit sections plus the cited paths, then check that each path exists.
   Product, test and script paths are listed separately. A wide set is a directory glob marked `(est.)`.
   Unknown is `UNDETERMINED`, never guessed.
6. **Lane assignment**, by the owner of the primary product path:
   - K1-A: `intergrax/runtime/{nexus,execution,task,long_running,vendor_knowledge}`, queue and recovery, message-bus enqueue
   - K1-B: `intergrax/contracts/**`, `intergrax/applications/contracts/**`, `agents/**`, import-direction, cycle and typing fixes
   - K1-C: security, trust, tenant, agent distribution, dependencies (`pyproject.toml`, `uv.lock`)
   - K1-D: `intergrax/integrations/**`, `rag/**`, MCP, plugins, vector stores
   - K1-E: 043-* PT nodes. Each row keeps `lane=K1-E` and gets `exec_lane=` (the lane owning its paths), so K1-E adds no writer
   - K1-F: test-only and registry-cleanup rows
   - K3: `scripts/**`, `.github/**`, `governance/**` tooling
   A row spanning lanes gets one primary lane and a `touches=` list.
7. **Row schema:** `id (WL-<lane>-NN) | title | source refs (aliases) | lane / exec_lane | state | write set |
   depends on | FRZ rows unblocked | kind PC/TL/ENV | size S/M/L`.
   Size: S = up to 3 product files or test/tool only; M = 4-10 files, one subsystem; L = over 10 files, several
   subsystems, or a new port or contract. FRZ ids come only from a source (RW row, ticket, gap register);
   otherwise `none cited`. ENV rows are listed only where a proving run must land or be recorded before G2.
8. **Overlaps.** A scratchpad script intersects expanded write sets for every lane pair. The report gives a matrix,
   the hotspot files with row ids and a required serialisation order. Known hotspot:
   `intergrax/applications/_shared/**` (043-A/B/C/G/H, 051-A/B/E), including `harness_host_runtime.py`
   (043-J/G, 051-A) and `queue_worker_wiring.py` (043-B, 051-E). It cannot be treated as owned by one lane.
9. **Lane order.** Batches of at most 2 writers with zero path intersection, checked by the same script.
   Constraints: row dependencies; RW `lane_order` and `serialization_pairs` (043-G/PT-WA first, then 043-H,
   051-A last); master waves 2-3 (K1-A and K1-B first); Ollama fix not merged before MCP P8; no IIAC rebind
   before G2; K3 held-path guard lands before G2 and is activated at G2. Where the master "start K1-A + K1-B"
   conflicts with disjointness, split into sub-batches and say so.

## WORKLIST.md layout

1. Header: read pin, date, method, state legend, totals per lane, kind and size.
2. Rows, one table per lane.
3. Source coverage index: every source id mapped to a WL id or an exclusion.
4. Exclusions with reason: post-G2 qualification, audit or Operator items (for example KR-08..11, FIND-AF2-04/06/18),
   proven-landed items, DP-30 or canonical deferrals. A deferral made by an older ticket is not an exclusion
   when D-2 absorbs it.
5. Overlap matrix and hotspots.
6. Proposed lane order (batches).
7. Contradictions and open points for the orchestrator.

## Points already found

- Master section 5 puts FIND-AF2-11 in K1-A, but its owner 051-C (trust) is in K1-C. Default: K1-C, with K1-A in `touches`.
- KR-03 (FIX) is missing from the brief and master list. Default: include after a state check.
- ECF Group B waits for SCOPE and product-path go. Those become dependency `GA.3` on the rows.
- Sibling K1 planning sessions work in parallel. WORKLIST is the assignment baseline, and differences with their
  plans in `agent-env/plans/af-close/` that exist at writing time are noted, not silently adopted.

## Verification

- Scratchpad coverage script: all 39 RW FRZ ids, all 28 KR ids, FIND-AF2-01..23, 6 ECF Group B ids, EC7 residuals,
  077-A/B/C, PKG-G tasks 1-4, 053-I, 065-A, 073-E and all 8 gate clusters appear in a row or an exclusion.
- Each row has all schema fields; WL ids are unique; every non-estimated path exists at HEAD or is marked `(new)`.
- Every proposed 2-writer batch has an empty path intersection.
- `git symbolic-ref HEAD` still succeeds; `git status` shows no new tracked-tree change from this session
  (this plan file is the one exception, written by plan mode).

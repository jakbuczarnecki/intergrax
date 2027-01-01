# ARCH-FREEZE node ledger (R0)

Packet: V5 read pin (@ canonical development). Prior packet: V4 identity lock (2026-11-25). DAG SSOT: [`WP12_DAG.md`](./WP12_DAG.md).

**Ledger scope.** This ledger records node state, not runs. The per-session disposition sections below (from "S1.6c node dispositions" onward and the P0 focal table) are frozen history: they are not extended; run evidence goes to the pull request description and the node state table stays the current record.

**AFS disposition.** Each of the 218 historical node IDs has an owning AFS task, VOID (X-4) or OPTIONAL (X-5) in [`ARCH_FREEZE_NODE_AFS_DISPOSITION.md`](./ARCH_FREEZE_NODE_AFS_DISPOSITION.md) (AFS-W2-01); node state stays here.

**Recount pins (V5 @ 2026-11-25):** `origin/development` = `5935fa4f0cd3596852b3a6500f9d4e1d613a53df` (**canonical integration head**; **not** G2, **not** R, **not** FCS, **not** M3). `origin/arch-freeze/rw-train` = `e9bebe0aca6f6e80d4f1aa7d52d51292133e8e4a` (published train tip; **not** G2). Historical V4 pin `7657745c38500653c57980b0b477f611a86cccdc` and P0 pin `11787a7e196cbfea32a982bfa260f02a34fe05fc` are ancestors, not the V5 read pin. Local `arch-freeze/fc-train` `ad1fb7f24eec2e730b0e286c60d6dc5b1aeb640a` is cite-only vs prior recounts; use `origin/` for train evidence. `origin/arch-freeze/fc-train` is absent. PT-Q02 candidate `ea923cf03d88fc9d22637796e9002eb9d68e6e59` is **stale**, is **not** an ancestor of `5935fa4f`, and is **not** G2. Local `arch-freeze/rw-train` may be behind `origin/` — use `origin/` only.

**Main-table status histogram (150 data rows):** `UNK` 90, `REQ` 14, `PARTIAL` 16, `DONE-FORMAL` 22, `VOID` 3, `OPEN` 3, `VALIDATED` 2 (T-AF2-RW-PLAN and REV-MASTER). G2, R, FCS, M3, ENTRY and ARCH-FREEZE remain unset.

**Update 2026-11-27** (ticket `T-IGX-073-E`, AF-W2-SCOPE-CLOSE-01): SCOPE, T-AF2-RW-PLAN-AUDIT → **DONE-FORMAL**; PT-B01/PT-B02 predecessor text → **PREDECESSOR_CONTRACT_SATISFIED** (diagnostic); independent **RW_PLAN_AUDIT=PASS** @ `73835a889fcebe4393113abd25d9cf9aeceda7c1`; **`SCOPE=CLOSED`**; **W3_ENTRY=AUTHORIZED**; OP-B / red-first obligations unchanged.

**Update 2026-11-26** (ticket `T-IGX-078-A`, checked at `development` `646e63953`): eight rows changed status (M-NOW, T-AF2-OD-RECORD, T-AF2-PLAN-PUBLISH, T-AF2-SSOT-RECONCILE-A, T-AF2-DAG-REGEN, T-AF2-DS-EXC-PACKAGE, T-AF2-VALIDATOR-AMEND, T-AF2-RED-CLASSES); the SCOPE and T-AF2-RW-PLAN-AUDIT texts were corrected, so SCOPE and T-AF2-RW-PLAN-AUDIT each have one status in both tables. For W0 rows, `DONE-FORMAL` means the deliverable is merged. It is not an FRZ promotion and not P0 `CLOSED`. The ticket files of T-IGX-050-A, B, C and J still read `plan_approved`; this update does not edit them.

Dirty tree classification: [`continuation/P0_DIRTY_TREE_DISPOSITION.md`](continuation/P0_DIRTY_TREE_DISPOSITION.md) (165 paths; not applied to fc-train in P0).

**P0 disposition vocabulary (read-only @ INTEGRATION_HEAD):** `ABSENT`, `LOCAL`, `PUBLISHED`, `VALIDATED`, `QUALIFIED`, `CLOSED`, `BLOCKED`, `PARTIAL` (residual work), `VOID` (optional DAG). Full 149-row ledger retains legacy `DONE-FORMAL` / `REQ` / `UNK` columns below; **do not** promote `CLOSED` here without an in-repo independent closure record.

### P0 focal node disposition (@ `11787a7e` / train `e9bebe0ac`)

The SCOPE, T-AF2-RW-PLAN-AUDIT and T-AF2-RED-CLASSES rows were refreshed at `646e63953` on 2026-11-26. The other rows keep the P0 pin and its own vocabulary (for example PUBLISHED or ABSENT); where they differ from the main table, they are P0-pin dispositions, not current statuses.

| Node | P0 disposition | Evidence @ pin |
| --- | --- | --- |
| SCOPE | **DONE-FORMAL** | **CLOSED** @ AF-W2-SCOPE-CLOSE-01 (`SCOPE_FORMAL_CLOSEOUT_RECORD.md`). 12/12 hard predecessors satisfied; `RW_PLAN_AUDIT=PASS` (published); `RED_FIRST_EVIDENCE=INCOMPLETE`; `OP_B_PENDING=12`; `G2=OPEN`. Historical OPEN @ `a92a023e` superseded. |
| PT-WA | **PUBLISHED** (slice) / **PARTIAL** | PR **#680** @ train; W3 gate remnants local only |
| PT-WB | **PARTIAL** | Plan §1.4; no closure record |
| PT-WD | **PARTIAL** | RC0 / WD tickets open |
| PT-WF | **PARTIAL** | G-09 published; E2–E4 absent @ train |
| PT-WE | **VOID** | DAG optional |
| PT-FC1 | **PUBLISHED** | PR **#680** |
| PT-FC2 | **PARTIAL** | Train slice `711ee4a11` |
| PT-FC3 | **PUBLISHED** / **PARTIAL** | PR **#688** + **#812** @ `e9bebe0ac` |
| PT-FC4 | **PUBLISHED** | PR **#668** |
| PT-G01 | **PARTIAL** | `T-IGX-046-H` plan_pending |
| PT-G02 | **PARTIAL** | `T-IGX-046-G` draft |
| PT-D08 | **PUBLISHED** | PR **#665** |
| PT-E05 | **ABSENT** / **PARTIAL** | No product closure |
| PT-T01 | **ABSENT** / **PARTIAL** | `T-IGX-065-A` in_progress |
| RW | **PARTIAL** | Slices on train; not qualified closed |
| T-AF2-RW-TENANT | **PARTIAL** | PR **#811** partial |
| T-AF2-RW-SUPPLY | **PARTIAL** | PR **#684** partial |
| T-AF2-RW-TRUST | **PARTIAL** | Trust train-sync slices |
| T-AF2-RW-RUNTIME | **ABSENT** / **PARTIAL** | Plan approved; slice not complete |
| T-AF2-RW-RECOVERY | **PARTIAL** | RC0 open |
| T-AF2-RW-GATES | **ABSENT** / **PARTIAL** | KR gates open |
| T-AF2-RW-TYP | **ABSENT** | No closure @ pin |
| T-AF2-DEPS-BATCH | **ABSENT** | `T-IGX-051-H` plan only |
| T-AF2-RW-PLAN-AUDIT | **DONE-FORMAL** | Independent audit round 2 **PASS** @ `73835a889fcebe4393113abd25d9cf9aeceda7c1` (`continuation/RW_PLAN_AUDIT_STATUS.md` AF-W2-INDEPENDENT-AUDIT-02, AR-12-07). Round 1 FAIL @ `aabd3925c` historical. Checker: `RW_PLAN_AUDIT=NOT_PERFORMED`. |
| T-AF2-RED-CLASSES | **PARTIAL** - red-first card **DECIDED** (that card only) | Register and lint `b3e89fd69`; `continuation/RED_FIRST_V5_RED_CLASSES_DECISION.md` (`a61eeaedf`); GAP FIND-AF2-16 still OPEN |
| G2 | **ABSENT** | `ARCH_FREEZE_SHA_LADDER.md` L26 NOT SET |
| R | **ABSENT** | LAD L27 NOT SET |
| FCS | **ABSENT** | LAD L28 NOT SET; **≠** INTEGRATION_HEAD |
| M3 | **ABSENT** | LAD L29 NOT SET |
| REV-MASTER | **VALIDATED** | `REV_MASTER_FORMAL_CLOSEOUT_RECORD.md` |

Status vocabulary (ledger rows):  `DONE-FORMAL`, `REQ`, `PARTIAL`, `UNK`, `OPEN`, `VOID` (optional DAG nodes not activated).
REQ flag: `Y` iff status is `REQ`. SHA: acceptance or merge SHA when cited in tracked evidence; otherwise `NONE`.
Abbreviations: ODR = `ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`; LAD = `ARCH_FREEZE_SHA_LADDER.md`; GAP = `ARCH_FREEZE_CLOSED_WORLD_GAP_REGISTER.md`.

Row count: 149

| id | status | ticket | SHA | evidence | REQ flag | FRZ family |
|---|---|---|---|---|---|---|
| AUTH-PRE | DONE-FORMAL | - | NONE | ODR L37,L43; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-1 | DONE-FORMAL | NONE | NONE | ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md L82; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-2 | DONE-FORMAL | NONE | NONE | ODR L83; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-3 | DONE-FORMAL | NONE | NONE | ODR L84; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-4 | DONE-FORMAL | - | AF-02D | ODR L85; DS4_DECISION_RECONCILIATION_RECORD.md L21,L49; DAG L39; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-5 | DONE-FORMAL | NONE | NONE | ODR L86; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-6 | DONE-FORMAL | NONE | NONE | ODR L87; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-ADM | UNK | - | NONE | DAG L158; ODR L26; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| DS-EXC | DONE-FORMAL | T-IGX-050-C | NONE | ODR L30 (DECIDED); @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-050-C=plan_approved | N | - |
| DS-Q | DONE-FORMAL | NONE | NONE | ODR L36; MEP L517; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | EVOL, FRZ |
| ECAP-EXEC | UNK | T-IGX-052-E | NONE | ODR L63 (DP-54); @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-052-E=draft | N | - |
| ENTRY | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| FCS | UNK | - | NONE | LAD L28 (FCS NOT SET); canonical head `7657745c` ≠ FCS (V4); historical P0 pin `11787a7e` is an ancestor only | N | - |
| M-NOW | DONE-FORMAL | NONE | 76516c4dd | PR #589 merge; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| M1 | DONE-FORMAL | - | feaa2a87d | DAG L67; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| M3 | OPEN | - | NONE | LAD L29 (M3 NOT SET); OPEN ladder (P-R0-A) | N | FRZ |
| PDC-TAIL | DONE-FORMAL | - | feaa2a87d | DAG L51; ARCH_FREEZE_SHA_LADDER.md L25; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-AUD-DOC | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-AUD-ENF1 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | AUD, REG |
| PT-AUD-ENF12 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | AUD |
| PT-AUD-ENFA | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-B01 | PARTIAL | - | 7960ae7f | **PREDECESSOR_CONTRACT_SATISFIED** (diagnostic, non-certifying); B1 19/19 @ B; independent audit AUDIT-07 PASS; not product qualification | N | SEC |
| PT-B02 | PARTIAL | - | 7960ae7f | **PREDECESSOR_CONTRACT_SATISFIED** (diagnostic); B2 9/9; S03 127 PASS; 4 NOT_EXECUTABLE_AT_BASELINE documented | N | - |
| PT-B1W | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-B2W | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-BA | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-C01 | UNK | T-IGX-052-G | NONE | CHECKPOINT.md L42-47 (prep only); CHECKPOINT header stale (e69e1ff58); P-R0-A annex; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-052-G=plan_pending | N | - |
| PT-D01 | PARTIAL | T-IGX-042-A | NONE | governance/tickets/T-IGX-042-A.md; WBS L36; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-042-A=plan_approved | N | DOC |
| PT-D02 | UNK | T-IGX-042-D | NONE | MEP L519 (#607); @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-042-D=plan_approved | N | DEBT |
| PT-D03 | UNK | T-IGX-046-A | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-D04 | UNK | T-IGX-046-E | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-D05 | REQ | T-IGX-042-C | NONE | WBS L36; MEP L519 (#606); @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-042-C=plan_approved | Y | DOC |
| PT-D06 | UNK | T-IGX-046-B | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-D07 | REQ | T-IGX-042-B | NONE | WBS L36; MEP L519 (#608); @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-042-B=plan_approved | Y | DOC |
| PT-D08 | REQ | T-IGX-046-D | 397580bfe | PR #665 merge (agents/README.md, neo4j/USAGE.md); git log origin/arch-freeze/rw-train; @train e9bebe0ac; T-IGX-046-D=plan_approved | Y | - |
| PT-D09 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-D10 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | PRD |
| PT-D11 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-D12 | REQ | T-IGX-046-C | NONE | WBS L36; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-046-C=plan_approved | Y | DOC |
| PT-D13 | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-E00 | REQ | T-IGX-044-A | NONE | ent_audit_x/ENT_AUDIT_X_IIAC_MANIFEST_DRAFT_POINT_IN_TIME_RECORD.md; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-044-A=plan_approved | Y | AUD |
| PT-E01 | REQ | T-IGX-044-B | NONE | .github/workflows/enterprise-audit.yml; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-044-B=plan_approved | Y | REG |
| PT-E02 | REQ | T-IGX-044-C | NONE | .github/workflows/ticket-governance.yml; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-044-C=plan_approved | Y | REG |
| PT-E03 | UNK | - | NONE | RC0 L20-32 (NOT_MERGED); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | REG |
| PT-E04 | UNK | T-IGX-044-E | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-E05 | REQ | T-IGX-044-F | NONE | plan section 1.4; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-044-F=plan_approved | Y | - |
| PT-FC1 | REQ | T-IGX-043-A/N | 65ef1f196 | PR #680 train merge SHA; CHECKPOINT.md L120 (#680); CHECKPOINT header stale (e69e1ff58) â€” P-R0-A annex; T-IGX-043-A=plan_approved; @dev 51edb2a7 / train be0ce70d (P-R0-A) | Y | PRD |
| PT-FC2 | PARTIAL | T-IGX-043-B/E | 711ee4a11 | plan section 1.4; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-043-B=quality_gate | N | REL |
| PT-FC3 | PARTIAL | T-IGX-043-C/F | c443865e9 | PR #688 @ train; vision follow-up PR #812 e9bebe0ac; dev regression 413fb9186 cite-only; @train e9bebe0ac; T-IGX-043-C=plan_approved | N | PRD |
| PT-FC4 | REQ | T-IGX-043-D | 33a91bfdd | PR #668 merge intergrax/skills/execution_pinning_durability.py; git log origin/arch-freeze/rw-train; @train e9bebe0ac; T-IGX-043-D=plan_approved | Y | - |
| PT-FRZ-RR | DONE-FORMAL | T-IGX-073-A/B/C | aaabfc6c8 | PT_FRZ_RR_FORMAL_CLOSEOUT_RECORD.md L11,L23,L24; ODR L95; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-073-A=closed | N | all FRZ rows |
| PT-G01 | PARTIAL | T-IGX-046-H | NONE | T-IGX-046-H L56-58; CHECKPOINT.md L134; CHECKPOINT header stale (e69e1ff58); P-R0-A annex; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-046-H=plan_pending | N | BND |
| PT-G02 | PARTIAL | T-IGX-046-G | NONE | T-IGX-046-G L15-17; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-046-G=draft | N | OWN, CTR, PLG |
| PT-PB | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-Q02 | UNK | - | NONE | LAD L26 (G2 NOT SET); wave audit not PASS (P-R0-A) | N | all |
| PT-Q03 | UNK | - | NONE | LAD L27; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-Q04 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | TEN |
| PT-Q05 | UNK | T-IGX-052-G | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | OWN |
| PT-Q06 | UNK | T-IGX-052-G | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | HIST, OBS |
| PT-Q07 | UNK | T-IGX-052-G | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | TEN |
| PT-Q08 | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-Q09 | UNK | T-IGX-052-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-Q10 | VOID | - | NONE | DAG L145 (OPTIONAL); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | HIST |
| PT-Q11 | UNK | T-IGX-052-H | NONE | LAD L16-18; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-052-H=plan_pending | N | - |
| PT-Q12 | UNK | T-IGX-052-G | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | HIST |
| PT-Q13 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | HIST |
| PT-R01 | UNK | T-IGX-047-A | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | DEBT |
| PT-R02 | UNK | T-IGX-047-A | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | DEBT |
| PT-R03 | UNK | T-IGX-046-E | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | DEBT |
| PT-S01 | UNK | - | NONE | ODR L40; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | AUD |
| PT-S02 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | AUD |
| PT-S03 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | AUD |
| PT-S04 | UNK | T-IGX-053-I | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | AUD |
| PT-S05 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-S06 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-S07 | UNK | - | NONE | DAG L60 (OPTIONAL, DP-67); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | AUD |
| PT-T01 | UNK | T-IGX-065-A | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| PT-V02 | UNK | - | NONE | continuation/RC0_EVIDENCE.md L68; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-V03 | UNK | - | NONE | RC0 L59-73 (BLOCKED_EVIDENCE); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-V04 | PARTIAL | T-IGX-073-E | NONE | T-IGX-073-E L1,L9; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-073-E=in_progress | N | - |
| PT-V05 | UNK | - | NONE | RC0_EVIDENCE.md L71; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-V06 | UNK | - | NONE | RC0 L59-73; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | REG |
| PT-VBN | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | RPL |
| PT-WA | REQ | T-IGX-043-A/G | 65ef1f196 | CHECKPOINT.md L120 (#680); CHECKPOINT header stale (e69e1ff58); P-R0-A annex; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-043-A=plan_approved | Y | BND |
| PT-WB | PARTIAL | T-IGX-043-H | NONE | plan section 1.4; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-043-H=plan_approved | N | OWN |
| PT-WD | PARTIAL | T-IGX-043-I/M | NONE | CHECKPOINT.md L40; RC0 L20-32; CHECKPOINT header stale (e69e1ff58); P-R0-A annex; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-043-I=plan_approved | N | - |
| PT-WE | VOID | - | NONE | DAG L104 (OPTIONAL, conditional on DP-43/RA-1); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| PT-WF | PARTIAL | T-IGX-043-J | db69a9e44 | G-09 product e6b1d97f7 via PR #718; E2-E4 absent @ train (PLAN_T-IGX-043-J, DEF_CB_B2_S03_PT_WF_DISPOSITION.md); dev dc083f6ea not on train; T-IGX-043-J=in_progress | N | SEC |
| REV-MASTER | VALIDATED | - | deea67621120403edb2d9bdd33e3eed8903199de | REV_MASTER_FORMAL_CLOSEOUT_RECORD.md FORMAL_PASSED=YES; corrective record L22; ancestor of `7657745c` (V4). Not SCOPE, not G2. | N | - |
| RW | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| SCOPE | DONE-FORMAL | T-IGX-073-E | 73835a88 | CLOSED @ AF-W2-SCOPE-CLOSE-01: 12/12 predecessors; RW_PLAN_AUDIT PASS (published); RED_FIRST_EVIDENCE=INCOMPLETE; OP_B_PENDING=12; W3_ENTRY=AUTHORIZED; pre-G2 exit 1 expected; G2, R, FCS, M3 NOT SET | N | - |
| T-AF2-BASELINE-PIN | DONE-FORMAL | - | 7960ae7f6 | LAD L25 (AUDIT_BASELINE_2 PINNED); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| T-AF2-BND-CLOSURE | UNK | - | NONE | RC0 L59-73; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | BND |
| T-AF2-CI-HEAD-RUN | PARTIAL | - | 43858457516 | GAP L52; KNOWN_RED_REGISTER.md L12; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | REG |
| T-AF2-CLOSED-WORLD | UNK | T-IGX-050-E (absent) | NONE | RC0 L59-73; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| T-AF2-DAG-REGEN | DONE-FORMAL | - | 24b9c9e72 | PR #613 merge published the regenerated WP12_DAG.md (README.md: regenerated 2026-11-16); a later regeneration, 2026-11-26, is T-IGX-078-A; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| T-AF2-DEPS-BATCH | REQ | T-IGX-051-H | NONE | plan section 1.4; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-051-H=plan_approved | Y | - |
| T-AF2-DS-EXC-PACKAGE | DONE-FORMAL | T-IGX-050-C | 06f862c5b | PR #612 merge; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| T-AF2-ECAP-REVISION | UNK | T-IGX-050-I / T-IGX-052-D | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-AF2-ENT-BASELINE-PREFREEZE | UNK | T-IGX-052-A | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-AF2-EXPECTED-RED-PROBE | UNK | - | NONE | MEP L456; KRR L47,L60; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | REG |
| T-AF2-FRZ-MATRIX | UNK | T-IGX-050-D | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | all |
| T-AF2-MAIN-SYNC | VOID | T-IGX-050-K (absent) | N/A | MEP L845 (NOT REQUIRED); GAP L52; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| T-AF2-MANIFESTS | UNK | T-IGX-050-G / T-IGX-052-B | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | BND, CTR, DOC, FRZ |
| T-AF2-OD-RECORD | DONE-FORMAL | T-IGX-050-A | 24b9c9e72 | PR #613 merge (ODR); GAP FIND-AF2-08; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| T-AF2-PLAN-PUBLISH | DONE-FORMAL | T-IGX-050-A | 24b9c9e72 | PR #613 merge (MEP, WP12_DAG.md, SOURCES.sha256); GAP FIND-AF2-08; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| T-AF2-POST-BASELINE | UNK | - | NONE | ODR L88-94; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | - |
| T-AF2-RED-CLASSES | PARTIAL | T-IGX-050-J | b3e89fd69 | Register and lint merged; red-first card DECIDED (`continuation/RED_FIRST_V5_RED_CLASSES_DECISION.md`, `a61eeaedf`); GAP FIND-AF2-16 OPEN; re-checked at `646e63953` (T-IGX-078-A) | N | CMP, REG |
| T-AF2-REQUAL-HIST-PASS | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | HIST, CMP, TEN, EVOL, FRZ-11, AUD |
| T-AF2-RM499-ENTRY | UNK | T-IGX-050-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-AF2-RW-GATES | UNK | T-IGX-051-F | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | OBS |
| T-AF2-RW-PLAN | VALIDATED | T-IGX-073-D | 73835a88 | SCOPE predecessor **SATISFIED** @ audit SHA; mechanical VALIDATED ≠ product qualification; `RED_FIRST_EVIDENCE=INCOMPLETE` | N | all CODE_FIX rows |
| T-AF2-RW-PLAN-AUDIT | DONE-FORMAL | T-IGX-073-E | 73835a88 | Independent **RW_PLAN_AUDIT=PASS** round 2 @ `73835a889fcebe4393113abd25d9cf9aeceda7c1` (`continuation/RW_PLAN_AUDIT_STATUS.md`); checker `RW_PLAN_AUDIT=NOT_PERFORMED` | N | - |
| T-AF2-RW-RECOVERY | PARTIAL | T-IGX-051-E | NONE | RC0 L34-42; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-051-E=plan_approved | N | REL |
| T-AF2-RW-RUNTIME | REQ | T-IGX-051-D | NONE | plan section 1.4; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-051-D=plan_approved | Y | CTR, REL |
| T-AF2-RW-SUPPLY | REQ | T-IGX-051-B/N | 711ee4a11 | CHECKPOINT.md L120-124; CHECKPOINT header stale (e69e1ff58); P-R0-A annex; @dev 51edb2a7 / train be0ce70d (P-R0-A); T-IGX-051-B=plan_approved | Y | PLG, SEC |
| T-AF2-RW-TENANT | UNK | T-IGX-051-A | 876af7e5d | PR #811 partial slice only (full A1 write set absent @ e9bebe0ac); git log origin/arch-freeze/rw-train; T-IGX-051-A=plan_approved | N | SEC |
| T-AF2-RW-TRUST | PARTIAL | T-IGX-051-C | dbaebfa8c | Trust slices via PR #699 train-sync (e28de385f); NT-TRUST-06 trace @ 26b6115a1 (#717); T-IGX-051-C=in_progress | N | SEC |
| T-AF2-RW-TYP | UNK | T-IGX-051-G | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | TYP |
| T-AF2-SSOT-RECONCILE-A | DONE-FORMAL | T-IGX-050-A | 24b9c9e72 | PR #613 merge; GAP FIND-AF2-08; re-checked at `646e63953` (T-IGX-078-A) | N | - |
| T-AF2-SSOT-RECONCILE-B | UNK | T-IGX-050-A2 | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-AF2-TYP-MEASURE | UNK | - | NONE | RC0 L59-73; @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | TYP |
| T-AF2-VALIDATOR-AMEND | DONE-FORMAL | T-IGX-050-B | a7f023615 | PR #628 merge; the traceability validator passes at `646e63953`; T-AF2-VALIDATOR-INDEP-REVIEW stays PARTIAL | N | - |
| T-AF2-VALIDATOR-HARDEN | OPEN | - | NONE | S1.6c follow-up @ 993c071ae: wave5 R2 findings 2-5, see section below | N | - |
| T-AF2-VALIDATOR-INDEP-REVIEW | PARTIAL | - | NONE | T-IGX-050-L L1; @dev 51edb2a7 / train be0ce70d (P-R0-A); S1.6c disposition: LANDED (#653 f794c4ad4), see section below | N | - |
| T-AF2-VBN-DOSSIER | UNK | T-IGX-050-H / T-IGX-052-C | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | RPL |
| T-AF2-W8-INDEP-CONFIRM | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | FRZ (01/02/09/10/13) |
| T-B7-CMP-REVAL | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | CMP |
| T-B7-COORD-ARCH-FRZ | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-B7-ECAP-2C | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | all |
| T-B7-FRZ-FRZ | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | FRZ |
| T-B7-LOCK-FREEZE-SHA | OPEN | - | NONE | LAD L29 (= M3); @dev 51edb2a7 / train be0ce70d (P-R0-A) | N | FRZ |
| T-B7-PFP-ACTIVATE | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | EVOL |
| T-B7-PFP-VERIFY | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | EVOL |
| T-B7-PROMOTE-BND | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | BND |
| T-B7-PROMOTE-CTR | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | CTR |
| T-B7-PROMOTE-DEBT | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | DEBT |
| T-B7-PROMOTE-DOC | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | DOC |
| T-B7-PROMOTE-OBS | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | OBS |
| T-B7-PROMOTE-OWN | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | OWN |
| T-B7-PROMOTE-PLG | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | PLG |
| T-B7-PROMOTE-PRD | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | PRD |
| T-B7-PROMOTE-REG | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | REG |
| T-B7-PROMOTE-REL | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | REL |
| T-B7-PROMOTE-RPL | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | RPL |
| T-B7-PROMOTE-SEC | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | SEC |
| T-B7-PROMOTE-TYP | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | TYP |
| T-B7-TEN-REVAL | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | TEN |
| T-B8-ECAP-16 | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |
| T-B8-ROADMAP | UNK | - | NONE | no in-repo closure cite @dev 51edb2a7 (P-R0-A) | N | - |

## S1.6c node dispositions (2026-12-04, read pin `993c071ae`)

Recorded by ARCH-FREEZE task L-03 (ticket `T-IGX-073-E`) from the S1.6a recon, the S1.6b independent check and the orchestrator ruling on the wave5 R2 review. 68 matrix rows marked S1.6 (other roadmap text says 59 / 62): **LANDED 33, RESIDUAL 34, VOID 1** (S1.6b: 32 / 35 / 1; the ruling moves `T-AF2-VALIDATOR-INDEP-REVIEW` to LANDED).

LANDED means the deliverable is merged to `development`; it is not a PASS, closure or formal status. The status column of the main table above is unchanged; where it differs, this section is the S1.6c disposition. Test counts are recorded text. GitHub settings were not read. Ticket lifecycle fields are not changed here.

| Node | Disposition | Evidence | Residual / note |
|---|---|---|---|
| PT-AUD-ENF1 | RESIDUAL | ledger UNK; no commit | audit not run (after E01,E02,E03,R02); no ticket; S1.6h |
| PT-AUD-ENF12 | RESIDUAL | ledger UNK; no commit | after S02,S03 (unapplied); S1.6h, before PT-S04 |
| PT-B01 | LANDED | #604 7960ae7f6; continuation/CAMPAIGN_B_DIAGNOSTIC_ACCEPTANCE_RECORD.md (0a4755281) | PREDECESSOR_CONTRACT_SATISFIED (19/19, AUDIT-07 PASS; 073-E): record only |
| PT-B02 | LANDED | #604 7960ae7f6; continuation/CAMPAIGN_B_DIAGNOSTIC_ACCEPTANCE_RECORD.md (0a4755281) | PREDECESSOR_CONTRACT_SATISFIED (9/9, S03 127 pass, 4 NOT_EXECUTABLE): record only |
| PT-D01 | RESIDUAL | T-IGX-042-A; #605 4dc5502e4 | H18-H21 unapplied; SFX_SCENARIO_MECHANISM_MAP.md absent |
| PT-D02 | LANDED | T-IGX-042-D; #607 2ab57e36d | docs landed; ledger/lifecycle stale |
| PT-D03 | LANDED | T-IGX-046-A; #618 010ccbab9 | docs landed; ledger/lifecycle stale |
| PT-D04 | LANDED | T-IGX-046-E; #656 cb60f683f; T-IGX-046-F 74b0fd3a1 (9 held hunks released) | docs landed; ledger/lifecycle stale |
| PT-D05 | RESIDUAL | T-IGX-042-C; #606 00f316e42 (8/17 hunks); 994b40380 | medium confidence; H12 and EDER label lines missing (AR-24); if AR-24 labels are not D05 scope: LANDED |
| PT-D06 | RESIDUAL | T-IGX-046-B; #621 ed13dca5a | DB-E-H03 (DP-47) and H04 unapplied |
| PT-D07 | RESIDUAL | T-IGX-042-B; #608 ddf5d6fcd | H34 open (W9:Q5); DAG D07 lists further blocked hunks |
| PT-D08 | LANDED | T-IGX-046-D; #665 397580bfe | docs landed; ledger/lifecycle stale; independent review S1.5a |
| PT-D12 | LANDED | T-IGX-046-C; #617 29c69b1c2 | docs landed; ledger/lifecycle stale |
| PT-E00 | LANDED | T-IGX-044-A; #626 e0aae663d | docs landed; ledger/lifecycle stale |
| PT-E01 | LANDED | T-IGX-044-B; #616 93b70d744 | docs landed; ledger/lifecycle stale |
| PT-E02 | RESIDUAL | T-IGX-044-C; #641 73d1af66c | RW_PLAN:464 test test_e02_approved_line_strict_form.py not tracked; equivalent coverage not verified |
| PT-E03 | RESIDUAL | no ticket; RC0 L20-32 NOT_MERGED; b02278643 (EQOA-A6-006 blocker) | test/script work absent; the acceptance claim at T-IGX-043-I:81 (e0f64ed7f) is unsupported; needs ticket or explicit closure decision |
| PT-E04 | LANDED | T-IGX-044-E; #623 a8b325c06 | lifecycle plan_approved stale; close before PT-Q02 |
| PT-E05 | RESIDUAL | T-IGX-044-F; bc8ebaf9a | implemented, quality_gate; S1.5a review; 2 ACT-N11 reds until RB2 |
| PT-G01 | RESIDUAL | T-IGX-046-H; 2fb2e2844, f364202f0, d80ed0875 (c5b9c2e39) | gates merged; test/script work still absent; node is wider than T-IGX-046-H; ticket plan_pending, needs Operator digest (P-4) |
| PT-G02 | RESIDUAL | T-IGX-046-G; a4e35e458, 4daef3ca5 (1436f5d93) | validators merged, 74 pass; open pending TYP-MEASURE (S1.3d) |
| PT-Q02 | RESIDUAL | ledger UNK; LAD L26 G2 NOT SET | wave audit; candidate ea923cf0 stale (not ancestor); S1.4/S1.6/S4/S7 |
| PT-R01 | LANDED | T-IGX-047-A; #620 c9ca2b406 | EDER data load; docs landed; ledger/lifecycle stale |
| PT-R02 | RESIDUAL | T-IGX-047-A (ledger map); no PT-R02 commit | test/script work absent; 047-A records load, reconciliation and proposed owners only; R02 closure not cited |
| PT-R03 | RESIDUAL | T-IGX-046-E; 979816340; #656 cb60f683f | owner vocabulary landed only; severity/impact triage open |
| PT-S01 | RESIDUAL | ledger UNK; ODR L40 AR-45+AR-50 "DECIDED (not yet used)" | NO ruleset change recorded as applied; human-only (P-9) |
| PT-S02 | RESIDUAL | ledger UNK; ODR OD-ENT-02 "not satisfied by live branch protection" (11-16) | NO ruleset change recorded as applied; after S01 |
| PT-S03 | RESIDUAL | ledger UNK; no cite | NO ruleset change recorded as applied; after S02. Live GitHub NOT queried |
| PT-S04 | RESIDUAL | T-IGX-053-I draft | S1.6/S4, after Q03,S03,ENF12 |
| PT-S07 | VOID | WP12_DAG.md:64 (OPTIONAL, DP-67); P-9 "off (void)" | void unless enabled |
| PT-V02 | RESIDUAL | RC0 BLOCKED_EVIDENCE; no commit; no recorded run found | NO recorded run |
| PT-V03 | RESIDUAL | RC0 BLOCKED_EVIDENCE; no commit; no recorded run found | NO recorded run (harness_01 command only partial) |
| PT-V04 | RESIDUAL | continuation/PT_V04_REPLAY.md (3150a5202); SCOPE_PREDECESSOR_INDEX SATISFIED (diagnostic) | run recorded (3 failed, 21 passed, recorded text); disposition of the 3 reds in SCOPE/W3 |
| PT-V05 | RESIDUAL | RC0 BLOCKED_EVIDENCE; no commit; no recorded run found | NO recorded run; AR-13 not granted (ODR) |
| PT-V06 | RESIDUAL | RC0 BLOCKED_EVIDENCE; no commit; no recorded run found; T-IGX-044-C L32 defers replay to this node | NO recorded run |
| PT-WA | LANDED | T-IGX-043-G; #642 05699b633 (64/75; 957e80ef7) | slice; 11 paths not analysed; 043-G/043-A implemented_pending_pt_q02 |
| T-AF2-BND-CLOSURE | RESIDUAL | RC0/RC1 BLOCKED_EVIDENCE | script untracked; no ticket; re-run on CLOSED-WORLD |
| T-AF2-CI-HEAD-RUN | RESIDUAL | run 43858457516 (GAP L52; KRR L12) PARTIAL | re-run at G2 candidate (S1.6f) |
| T-AF2-CLOSED-WORLD | RESIDUAL | RC1 CLOSED_WORLD_RC1_SUMMARY.json diagnostic: strict_pass true, 7 mandatory undisposed, 21 unknown | not certification; no ticket (050-E absent; S1.4b) |
| T-AF2-EXPECTED-RED-PROBE | RESIDUAL | MEP L456; KRR L47,L60 | no closure; re-run at G2 candidate (S1.6f) |
| T-AF2-FRZ-MATRIX | LANDED | T-IGX-050-D; #624 e037ed5a3 | planning record merged; S1.6e docs residual (ledger update) |
| T-AF2-RM499-ENTRY | LANDED | T-IGX-050-F; #630 23aec1227 | entry map merged; S1.6e ledger update |
| T-AF2-SSOT-RECONCILE-B | LANDED | #627 c6ee650e1, 17b277412, 0165a4874 | MEP-AF2 maps this node to 050-A2 |
| T-AF2-TYP-MEASURE | RESIDUAL | RC0/RC1 BLOCKED_EVIDENCE | typ_measure.py untracked; blocks PT-G02 |
| T-AF2-VALIDATOR-INDEP-REVIEW | LANDED | T-IGX-050-L; #653 f794c4ad4 (0c015346a, ba40168fe) | orchestrator accepts the wave5 R2 review (PASS_WITH_FINDINGS; reviewer was a subagent of that session and did not author the validator) as evidence; findings 2-5 go to T-AF2-VALIDATOR-HARDEN |
| T-B7-LOCK | RESIDUAL | no ledger row; no commit cite | final lock, S7 |
| T-B7-LOCK-FREEZE-SHA | RESIDUAL | ledger OPEN; LAD L29 (=M3) | S1.6/S7 |
| T-IGX-042-A | LANDED | #605 4dc5502e4 | field plan_approved is stale (S1.6c) |
| T-IGX-042-B | LANDED | #608 ddf5d6fcd | field plan_approved is stale (S1.6c) |
| T-IGX-042-C | LANDED | #606 00f316e42 | field plan_approved is stale (S1.6c) |
| T-IGX-042-D | LANDED | #607 2ab57e36d | field plan_approved is stale (S1.6c) |
| T-IGX-044-A | LANDED | #626 e0aae663d | field plan_approved is stale (S1.6c) |
| T-IGX-044-B | LANDED | #616 93b70d744 | field plan_approved is stale (S1.6c) |
| T-IGX-044-C | LANDED | #641 73d1af66c | field plan_approved is stale (S1.6c) |
| T-IGX-044-E | LANDED | #623 a8b325c06 | field plan_approved is stale (S1.6c) |
| T-IGX-044-F | RESIDUAL | bc8ebaf9a | quality_gate; see PT-E05 (S1.5a) |
| T-IGX-046-A | LANDED | #618 010ccbab9 | field plan_approved is stale (S1.6c) |
| T-IGX-046-B | LANDED | #621 ed13dca5a | field plan_approved is stale (S1.6c) |
| T-IGX-046-C | LANDED | #617 29c69b1c2 | field plan_approved is stale (S1.6c) |
| T-IGX-046-E | LANDED | #656 cb60f683f | field plan_approved is stale (S1.6c) |
| T-IGX-046-G | RESIDUAL | 4daef3ca5 (1436f5d93) | see PT-G02 (S1.3d/S1.6) |
| T-IGX-046-H | RESIDUAL | d80ed0875 (c5b9c2e39) | plan_pending; see PT-G01 (P-4) |
| T-IGX-047-A | LANDED | #620 c9ca2b406 | field stale; PT-R02 closure not cited |
| T-IGX-050-D | LANDED | #624 e037ed5a3; plan file via 78ceb6e3f | field plan_approved stale |
| T-IGX-050-E | RESIDUAL | ticket file absent | S1.4b creates |
| T-IGX-050-F | LANDED | #630 23aec1227 | field plan_approved stale |
| T-IGX-050-L | LANDED | #653 f794c4ad4 (delegation #657 44d1e5d10) | field plan_approved stale; review covered by T-AF2-VALIDATOR-INDEP-REVIEW |
| T-IGX-078-A | LANDED | aabd3925c (67610930c, ac0bca160) | field plan_pending stale |

### Follow-up node T-AF2-VALIDATOR-HARDEN

Findings 2-5 of the wave5 R2 review of `scripts/governance/verify_arch_freeze_plan_traceability.py` (line numbers at the read pin). Open; no ticket yet.

| R2 finding | Severity | Location | Defect |
|---|---|---|---|
| 2 | MINOR | `:306-308` | state is read as the first word token: `SUPERSEDED-BY-CURRENT-AUTHORITY` parses as `SUPERSEDED` and skips the `authority_ref` check |
| 3 | LOW | `:313-315` | `authority_ref` values `N / A`, `unknown yet`, `NOT APPROVED`, `REFUSED` pass; the docstring (line 18) overclaims |
| 4 | LOW | `:227-238` | a blank or indented line ends the WBS table; later rows are skipped silently |
| 5 | LOW | `:183`, `:213` | duplicate FRZ row: the last one wins and escapes F4 |

## Roadmap 5.2 node dispositions (2026-12-07, read pin `8cde53913`)

Recorded under ticket `T-IGX-182-A` (mandate M-002). Same meaning and limits as the S1.6c section: LANDED is a merged deliverable, not a PASS, closure, FRZ promotion or independent review; the status column of the main table is unchanged. For the nodes listed here this section is newer than the S1.6c rows. "Operator / owner" marks an item an agent does not decide. The EQO-A hunk drafts are not tracked, so "covered" below means a later tracked change addresses the same file and subject, not that the drafted text was compared.

| Node | Disposition | Evidence | Residual / note |
|---|---|---|---|
| PT-D01 | RESIDUAL | `T-IGX-042-A`, #605 `4dc5502e4` (18 hunks); H20-H21 SUPERSEDED: section "Existing Repository Scenario Mechanisms vs SFX Boundary" of `SCENARIO_FACTORY.md` (`T-IGX-090-A`, `994b40380`) maps the four mechanisms and their owners, so `SFX_SCENARIO_MECHANISM_MAP.md` is not created | Operator / owner: H18, H19 (open question W9:Q5); no single owner of the scenario-readiness contracts is named (the fact H21 waited for) |
| PT-D05 | RESIDUAL | `T-IGX-042-C`, #606 `00f316e42` (8 of 17 hunks); `994b40380` covers the files of H06-H08 and H11-H15; the decision register rows for H04 (OD-EVOL-11, OD-EVOL-FORMAL, OD-ENT-00) state their replacement | Operator / register owners: `EDER label` lines (AR-24); the qualification index column is still empty and EDER README section 9.5 gives the labels to the register owners |
| PT-D06 | RESIDUAL | `T-IGX-046-B`, #621 `ed13dca5a`; H03 blocker DP-47 was decided 2026-11-17 and `PDC_INDEX.md` carries the `PDC_GAP_REGISTER` row and a currency note; `PROOF_RECEIPTS.md` has the model disambiguation (`994b40380`) | Operator / owner: H04 facts (tenant scoping, retention owner, failure and recovery of the proof store); `PROOF_RECEIPTS.md` states none of them |
| PT-D07 | RESIDUAL | `T-IGX-042-B`, #608 `ddf5d6fcd` (36 hunks in 23 files; H34 excluded by its plan) | Operator / owner: H34 (W9:Q5); `EVOL_X_CHANGE_SAFETY.md` status line still reads "W1 architecture freeze (draft ADR)" |
| PT-E02 | LANDED | `T-IGX-044-C`, #641 `73d1af66c`; `ticket-governance.yml` runs `verify_ticket_approvals.py`; `tests/unit/governance/test_ticket_approval_validator.py` refuses free-text, malformed and duplicate approval lines (passed 2026-12-07) | the file name bound to NT-E02-01 in `RW_PLAN.md` (`test_e02_approved_line_strict_form.py`) is not tracked; the behaviour is covered by the validator test; replay is PT-V06 |
| PT-E03 | LANDED | `T-IGX-182-A` `f5da6ac62` (write set of `T-IGX-115-J`): acceptance `conftest.py`, content gate `check_architecture_debt_register.py`, two `test_e03_*` files; `P1-ARCH-01` settled Closed | not covered: DP-66 `.github/` automation (A6-006 stays partly open), the `ENT_AUDIT_X_GATE_MATRIX` skip, any certifying run; `T-IGX-115-J` carries no separate work |
| PT-R02 | LANDED | `T-IGX-115-K`, `0eec5efde` and `889bd4d0b` on `development`; script exit 0 and both test files passed 2026-12-07; workflow `enterprise-debt-register` green on `development` | not a required check; independent audit is PT-AUD-ENF1 |
| PT-R03 | RESIDUAL | `T-IGX-046-E`, #656 `cb60f683f` (owner vocabulary); `register.jsonl` at the pin: 1073 rows all `INGESTED`, 682 severity `UNRATED`, 489 FRZ impact `UNKNOWN`, 132 `OPERATOR_ONLY`, 0 with `accountable_person` | Operator / owners: triage is by owners with no mechanical ratings (DP-02); a `BLOCKS` impact needs Operator confirmation |
| T-AF2-ECAP-REVISION | RESIDUAL | W2 draft `ECAP_REVISION_DRAFT.md` (`T-IGX-050-I`); `T-IGX-052-D` is `draft` | final version waits for T-AF2-MANIFESTS and the Operator edits PT-D09 / PT-D10 |
| T-AF2-MANIFESTS | RESIDUAL | W2 drafts under `manifests/` (`T-IGX-050-G`); `T-IGX-052-B` Part A (generator, drift gate) on `development`; the gate reports `INACTIVE: G2 is NOT SET and no final manifests are published` | Part B from G2, after FCS |
| T-AF2-RED-CLASSES | RESIDUAL | register and lint `b3e89fd69`; `continuation/RED_FIRST_V5_RED_CLASSES_DECISION.md` (`a61eeaedf`) | GAP FIND-AF2-16 is OPEN: the red classes are closed by their owner nodes |
| T-AF2-VBN-DOSSIER | RESIDUAL | W2 draft `ARCH_FREEZE_VBN_FREEZE_SHA_DOSSIER.md` at `332c5217c` (`T-IGX-050-H`); `T-IGX-052-C` is `draft` | final is regenerated at the pre-pin tip; independent acceptance is PT-VBN |

## Pre-G2 gate node dispositions (2026-12-07, read pin `26dcea239`)

Recorded under ticket `T-IGX-193-A` (mandate M-002). Same meaning and limits as the section above. For the nodes listed here this section is newer than the earlier rows. Verification at the pin: one `uv run pytest` run over the five `test_g01_*` files, the two NT-G02 bindings, the PT-G02 inventory test, the TYP-05 and three TYP ratchet tests and the two closed-world test files, 140 passed; `check_seam_ledger.py` and `check_frozen_contract_typ_ratchet.py` exit 0. No baseline, target or disposition file was changed.

| Node | Disposition | Evidence | Residual / note |
|---|---|---|---|
| T-AF2-VALIDATOR-HARDEN | LANDED | `T-IGX-193-A`: R2 findings 2-5 fixed red-first in `verify_arch_freeze_plan_traceability.py`; 242 tests of its test file pass; the validator passes on the repository state | the `authority_ref` check is syntactic: it does not prove that the named authority exists or approves; independent review of this change is pending |
| PT-G01 | RESIDUAL | `T-IGX-046-H`, #837 and #1002: DP-14 AST slice, seam ledger closed world, EBH-3 extra roots, profile parity, direct-serving count, importlib prefix check | construction gate S9 (A3-026) built under `T-IGX-211-A` (`test_rw_gates_construction_ownership.py`: `RuntimeContext(...)`, `RuntimeContext.build`, `NexusLoop(...)`); independent review pending. FRZ-BND-05 keeps the `RuntimeContext` scan of OD-AF-W3-BND05-01 variant A |
| T-AF2-TYP-MEASURE | LANDED | tracked `measure_frozen_contract_typ.py` and `measure_frozen_contract_typ05.py` replace the untracked session scripts; replay recorded in `T-IGX-046-G` (#1009) | the `Any`/`object` baseline and reduction target stay with the Operator (051-G) |
| PT-G02 | LANDED | `T-IGX-046-G`, #1009; NT-G02-01, NT-G02-02, the evidence-surface inventory and the TYP-05 test are tracked and pass; the TYP-MEASURE predecessor is satisfied by the replay, with no baseline chosen | inventory presence is not FRZ coverage; no FRZ promotion |
| T-AF2-CLOSED-WORLD | RESIDUAL | engine `arch_freeze_b1_closed_world_inventory.py` is tracked (no script is missing); `--strict-certify` at the pin: exit 1, `undisposed_mandatory:7`, closed-world gates pass, 21 extractor unknown nodes, 0 unknown modules, 0 unresolved mandatory pairs, inventory digest `831abb56f9e7e9e657b0948242f7515273a731327ffddffff06b873791cb7aca` | the same count as `CLOSED_WORLD_RERUN_EVIDENCE.md`, whose proposed dispositions need a reviewer to confirm the moved calls and an owner to assess the `exec` site; dispositions file not edited |

## W-21 and PT-V pre-G2 node dispositions (2026-12-08, read pin `c8bfaa9a4`)

Recorded under mandate M-002. Same meaning and limits as the sections above. For the nodes listed here this section is newer than the earlier rows. `078-E`, `065-A` and the PT-V06 command were run at the pin by the recording session. PT-V02 to PT-V05 were not re-run: their counts are taken from the cited PR descriptions and run notes. This is diagnostic pre-G2 evidence, not a qualification or certification result, and the recording session is not an independent verifier. No FRZ status, matrix, register or script was changed.

| Node | Disposition | Evidence | Residual / note |
|---|---|---|---|
| 078-E (W-21) | LANDED | commit `4b14219e2` (no associated PR found); at the pin: `test_rw_plg08_dynamic_registration_scope.py` and `test_rw_gates_not_composed_raises.py`, 6 passed; `check_not_composed_reachability.py --probe` OK (`RevisionTrustAdmissionNotComposedError`) | covers the NOT_COMPOSED probe only; FRZ-PLG-08 stays open (DP-30, DP-37); no independent review was performed |
| 065-A (W-21, PT-T01) | LANDED | #886 `19a1ca9db` (NT-02 repair `c00f1b4ca`); at the pin: matrix registry and NT-02 posture tests 30 passed, tracked negatives 17 passed, `ruff check tests/unit/campaign_b` clean | the deliberate-defect red runs NT-PTT01-01..04 (plan section 5A) were not re-run; no independent review was performed; a passing matrix is not FRZ coverage |
| PT-V02 | RESIDUAL | #1201 `29f1c4f5d`: 49 passed (C-1 module, published C-2 node, MCP deadline/resilience module; needs the `mcp` extra) | no C-3 node id is published, so C-3 was not run; no independent verification session |
| PT-V03 | RESIDUAL | #1201 `29f1c4f5d`: harness_01 126 passed, 1 failed before the classification fix, gates module 41 passed after it; ebh_5 243 passed | the full harness_01 set is not recorded as re-run after the fix; the "etc." part of the set has no published command and was not run; no independent verification session |
| PT-V04 | RESIDUAL | run at the #1201 branch head: 187 passed, 3 failed; traceability OK; F10 `--check` STALE | the three ROADMAP-REPLAY-X gates are pinned to the DUP-X acceptance SHA `a7d83925` and need re-certification at a new anchor; F10 matrix stays unchanged and STALE |
| PT-V05 | RESIDUAL | AR-11: #1204 `5590d1799` (long-path blob read; unit set 23 failed, 300 passed before the fix, `test_baseline_promotion_iiac.py` 36 passed after) and #1207 `678b75a11` (integration and acceptance: 75 passed, 183 skipped, 0 failed). AR-12: `build_impact_map.py --since-sha` exit 0 for 12 stage certification SHAs, all escalating to full (#1204) | the full AR-11 unit set is not recorded as re-run after the fix; gate-matrix (91) and semantic (91) tests not run, one bash-only test skipped; AR-13 not granted; no independent verification session |
| PT-V06 | RESIDUAL | at the pin: `verify_ticket_approvals.py --all`: exit 1, 492 checked, 114 failed, 55 accepted only through the legacy exceptions file | not a PASS: historical ticket records and exception entries need an owner disposition; earlier counts were 114 failed (#1204) and 107 (run notes); no independent replay session |

## Residual node and PT-V06 reconciliation (2026-12-09, read pin `aeb3bda72`)

Recorded under mandate M-002 (package R3, N-01). Same meaning and limits as the sections above. For the nodes listed here this section is newer than the earlier rows. The recording session ran one command at the pin: `verify_ticket_approvals.py --all` (its exit code was not captured). PT-V02 to PT-V05 have a recorded result and no unrun published command, so they were not re-run: no C-3 node id and no "etc." command is published for PT-V02/V03, and PT-V05 has no command for its unrun gate-matrix and semantic tests. The plan file `ARCH_FREEZE_RUN_M002.md` is not present on `development`; its counts are taken from the task statement and the rows above. This is diagnostic pre-G2 evidence, not a qualification or certification result, and the recording session is not an independent verifier. No FRZ status, matrix, register, ticket or script was changed.

| Node | Disposition | Evidence | Residual / note |
|---|---|---|---|
| PT-V02 | RESIDUAL | unchanged: 49 passed (#1201 `29f1c4f5d`) | C-3 not run (no published node id); no independent verification session |
| PT-V03 | RESIDUAL | unchanged: classification fixed, `ebh_5` 243 passed | full harness_01 set not recorded as re-run after the fix; no published command for the "etc." part; no independent session |
| PT-V04 | RESIDUAL | unchanged: 187 passed, 3 failed | the three ROADMAP-REPLAY-X gates are pinned to `a7d83925` and need Operator re-certification at a new anchor; F10 matrix stays STALE |
| PT-V05 | RESIDUAL | unchanged: AR-11 done (#1204, #1207); AR-12 exit 0 for 12 SHAs (#1204) | AR-12 not reported as a verified result beyond #1204; AR-13 not granted (Operator); no independent session |
| PT-V06 | RESIDUAL | at the pin: 499 checked, 117 failed, 53 accepted only through `legacy_approval_exceptions.json`. Failure reasons over the 117 (a ticket can carry more than one): 60 delegate approval without `Delegate session:`, 19 no `## Lifecycle state` section, 15 approval line malformed, 14 stale exception (ticket text changed, void), 4 write set outside mandate M-000, 1 stale exception (ticket not tracked), 1 duplicate `Approved:` line | not a PASS. Count reconciliation: the earlier counts (107 in run notes, 114 at `c8bfaa9a4` with 492 checked and 55 legacy) cannot be diffed as sets because no list of the 107 failing tickets is recorded; the totals differ because the ticket set grew (492 to 499 checked) and exception entries went void or changed (55 to 53 accepted, 14 stale). Historical ticket records and exception entries need an owner disposition; no independent replay session |
| PT-E05 | RESIDUAL | `T-IGX-044-F`, `bc8ebaf9a`: IIAC validator hardening on five material governance paths, implemented | the ticket records that `ACT-N11` stays red for the edited paths until the single RB-2 re-pin; the re-pin and the S1.5a independent review are not recorded; Operator / independent session |
| PT-R03 | RESIDUAL | unchanged from the 2026-12-07 row: `register.jsonl` 1073 rows, 682 severity `UNRATED`, 489 FRZ impact `UNKNOWN`, 0 with `accountable_person` | triage is by owners with no mechanical ratings (DP-02); a `BLOCKS` impact needs Operator confirmation |
| PT-E02 | RESIDUAL | `T-IGX-044-C`, #641 `73d1af66c`; validator behaviour covered by `test_ticket_approval_validator.py` | the `RW_PLAN` test file `test_e02_approved_line_strict_form.py` is not tracked; the replay is PT-V06, which is not a PASS (117 failed above); independent verification pending |
| PT-E03 | RESIDUAL | `T-IGX-182-A` `f5da6ac62`: acceptance conftest, content gate and two `test_e03_*` files | DP-66 `.github/` automation (A6-006 partly open), the `ENT_AUDIT_X_GATE_MATRIX` skip and any certifying run are not covered; no independent review |
| PT-R02 | RESIDUAL | `T-IGX-115-K`, `0eec5efde` and `889bd4d0b`: script exit 0 and both test files passed on 2026-12-07 | not re-run at this pin; not a required check; independent audit is PT-AUD-ENF1 |

## W-09, W-10 and W-19 acceptance re-verification (2026-12-09, read pin `18068071f`)

Recorded under mandate M-002 (package R2). Same meaning and limits as the sections above; no PASS, FRZ promotion or independent verification is claimed. The recording session read the cited code paths at the pin and ran two `uv run pytest` invocations. Run 1 covered 15 test files and gave 123 passed and 36 failed: all 36 failures were missing optional dependencies (`ollama`, `chromadb`, `qdrant_client`) in a fresh environment. Run 2 repeated the 6 failing files with `--extra llm-ollama --extra vector-chroma --extra vector-qdrant`: 70 passed, 1 failed. The files that passed in run 1 were not repeated. Of the 15 files, 14 pass and one test fails (below). The failing test is not caused by the environment.

| Row | Status | Evidence | Residual |
|---|---|---|---|
| W-09 (051-N, EX-D1-02) | OPEN | The strict launcher refuses `NOT_COMPOSED` (`strict_production_serving_launcher.py:395`; `test_gca_strict_serving_trust_admission.py` passes). `ProductionLifecycleLauncher` sets `require_composed_trust_admission=True` (`production_lifecycle.py:220`). `test_rw_supply_*`, `test_rw_supply_attestation_and_revocation.py`, `test_rw_gates_not_composed_raises.py` pass. | `ReferenceProductionLifecycleLauncher` (`reference_production_lifecycle.py:157`, activation at line 196) builds `DeployActivatePipelineContext` without `require_composed_trust_admission`, so the default `False` lets a `NOT_COMPOSED` admission through. This is the gap named in the W-09 row. Both launchers are named by the row's acceptance claim, so it is not met. No test pins the reference launcher refusing `NOT_COMPOSED`. The `ollama`/`chromadb` dependent `test_reference_production_lifecycle_launcher.py` passes with the extras. **Correction (AFS-W3-23, checked at `b0350ca2f`):** superseded after the pin. The gap is fixed by `ad4d42fa3` (#1342): `reference_production_lifecycle.py:198` sets `require_composed_trust_admission=True`, and `tests/unit/applications/test_reference_launcher_trust_admission_enforced.py` pins the refusal. This row keeps the 2026-12-09 reading above as history; it records no independent verification. |
| W-10 (EX-D8-01) | DONE-FORMAL (scoped) | LKW: `artifact_retention.py` composes one artifact store, the sweep handler (`AUDIT_EVIDENCE` receipt) and a per-tenant schedule; `background_worker_factory.py` registers it (#1206 `1d212213e`, #1216). `test_strict_host_protections.py`, `test_strict_host_boot.py`, `test_lkw_background_worker_bootstrap_conformance.py` and `test_legal_retention_composition.py` pass (with extras). The producer `produce_audit_evidence_artifact` exists in `runtime/nexus/artifacts/retention.py`. | Only the LKW and Legal hosts compose retention (`legal_application/host/retention_wiring.py`). No retention composition was found for `governed_contractor_application`, `dispute_sim_application`, `research_application`, `lab_application`, `attestation_demo`, `poc_template_application`, `intergrax_assistant_application` or the scaffold. The row says "shipped composition": whether the other hosts are in scope is an Operator or plan decision; if yes the row stays open. No independent verification. **2026-12-13 pointer:** the scope question is decided as transcribed: retention is composed in the strict-production hosts only (register row AF-PKG2-D03, option (c); disposition record R38, D-03). The composition work is owned by AFS-W3-23-P3 and is NOT landed; the status stays OPEN. **Check at `30f433a3d` (AFS-W2-03-P14, 2026-12-13); status NOT changed.** AFS-W3-23-P3 is merged (#1780, `3b0c8e485`) and pins the scope in `tests/unit/architecture/test_afs_w3_23_serving_classification.py` (13 tests of that file and `test_g01_direct_serving_count.py` pass). Strict-production hosts (those exporting `StrictProductionAsgiPlaceholder` in `host/main.py`): `dispute_sim_application`, `governed_contractor_application`, `legal_application`, `local_workspace_application`, `research_application`. Composing retention: `legal_application` (`host/retention_wiring.py:34`, `open_artifact_store_at` at `:67`, called from `host/factory.py:220`) and `local_workspace_application` (`host/artifact_retention.py:91`, `open_artifact_store_at` at `:120`, registered by `host/background_worker_factory.py:135-155`). Missing: `research_application`, `governed_contractor_application` and `dispute_sim_application` compose no retention. The pinning test explains this by the absence of a sweep consumer (they wire no queue worker with `artifact_sweep_tenant_ids`; `include_queue_worker` defaults to `False`), but the row's criterion is retention composed in each strict-production host, so it is not shown; whether "no sweep consumer" satisfies option (c) is for the decision owner. Also missing: no test pins the Legal or LKW composition itself. `test_legal_retention_composition.py`, `test_strict_host_protections.py` and `test_strict_host_boot.py` named above do not exist at this pin; the P3 test only counts `open_artifact_store_at` callers. `test_lkw_background_worker_bootstrap_conformance.py` was run: 10 passed, 4 failed (`AttributeError: 'RuntimeEventGovernanceEvidencePersistence' object has no attribute 'list_positioned_for_run'`), the same on `development` without this change. **AFS-W3-23-P6 (2026-12-13, PROPOSED; status stays OPEN):** premise checked from code at `4d1394f1a`. `research_application`, `governed_contractor_application` and `dispute_sim_application` call no artifact-store opener, `RuntimeContext.artifact_store` is `None` and never assigned (`agent_runtime_context.py:157`, `create_artifact` raises at `:261`, spill is a no-op at `plan_context_invocation.py:66`), and none wires a sweep consumer; the shared SQLite bundle opens `artifacts.sqlite3` (`sqlite_composition.py:127`, `memory_wiring.py:312-322`) but nothing reads it. The governed contractor policy bundle store and replay artifact store are separate concepts. Responsibility statement: `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md`, section "Responsibility statement"; fail-closed AST gate in `test_afs_w3_23_serving_classification.py` (store without retention fails; seeded cases and the two composing hosts covered). The statement narrows an Operator decision and is proposed until register row AF-PKG2-D03-A1 is merged by the Operator. **AFS-W3-23-P7 (2026-12-14): status DONE-FORMAL, scoped.** Register row AF-PKG2-D03-A1 is in force: the Operator merged it (PR #1822, `07c77b747494e1197adb96b7c47a215122f6c56b`). Covered: only the five shipped strict-production hosts (hosts whose `host/main.py` exports `StrictProductionAsgiPlaceholder`): `legal_application` and `local_workspace_application` compose retention; `research_application`, `governed_contractor_application` and `dispute_sim_application` compose no runtime artifact store and no sweep consumer and are covered by the responsibility statement in `AFS_W3_23_SERVING_AND_RETENTION_CLASSIFICATION.md`. Not covered: lab, demo, assistant, poc and scaffold hosts (not strict-production), any retention period (D-04 open), and any host added later (the gate fails it). Evidence at `a9df86103`: `test_afs_w3_23_serving_classification.py` and `test_g01_direct_serving_count.py` pass (26 tests); the AST gate finds no strict-production host that composes an artifact store without retention (PRs #1821, #1822). No independent verification. |
| W-19 (051-A tenant defaults) | OPEN | Static: the keyed caller is tenant-bound (`harness_principal.py`); `GET /v1/tasks/{task_id}/status` takes `tenant_id` (`harness_task_routes.py:195-201`); attestation `boundary-events` filters by the verified tenant under `require_authenticated_principal` (`attestation_demo/serving/fastapi_router.py:131-134`); the LKW run route binds to `LkwTenantAuthority` (`serving/fastapi_router.py:79-89`); the 355-A, 301-A, lab, scaffold and attestation tenant test files pass (`test_tenant_residuals_fail_closed.py`, `test_tenant_residuals_lab_scaffold_attestation.py`, `test_strict_task_routes_require_principal.py`, `test_checkpoint_introspection_tenant_fail_closed.py`). | (1) `tests/unit/applications/test_serving_defaults_tenant_fail_closed.py::test_lkw_workspace_tenant_is_never_defaulted` fails: it builds a `Request` scope without `app`, and `resolve_lkw_request_tenant` (`tenant_authority.py:65`) reads `request.app` (`KeyError: 'app'`); the expected 400 `tenant_id_required` is not reached. A test or authority defect from #1206, not environment. (2) Not checked: the `run-async` TypeError with the SQLite index, and the "49 failed + 17 errors" baseline of the touched apps' tests; neither was re-run. (3) The row text still names residuals that this pass found fixed in code (status route, lab, scaffold, attestation); that text is stale. (4) The no-auth branch under STRICT was not exercised beyond the tests above. **Correction (AFS-W3-23, checked at `b0350ca2f`):** item (1) is fixed by `d60873e9b` (#1343): `resolve_lkw_request_tenant` (`tenant_authority.py:65-69`) returns 400 `tenant_id_required` when the scope carries no app, and `test_serving_defaults_tenant_fail_closed.py:112` and `:121` pin it. The test was not re-run for this correction. Items (2) and (4) stay unchecked. |

## AFS-W8-06 closure publication (2027-01-01)

Dispositions at the closure publication. They record the cited acts only; no FRZ promotion or independent verification is claimed by this ledger. The older rows above (including `ENTRY`, `FCS`, `M3`, `G2`, `R`, `DS-ADM`, `T-B7-*`, `T-B8-*`) and the histogram keep their historical readings.

| Node | State at publication | Evidence |
| --- | --- | --- |
| AFS-W8-01..03 | records published; W8-03 row verdicts `PASS_SCOPED` | [`w8_records/`](w8_records/) |
| AFS-W8-04, AFS-W8-05 | acts applied | [OD-AF-123](operator_decisions/OD-AF-123-APPLICATION-OF-OD-AF-122-STEP-3-AF686CD4-2027-01-01.md) |
| AFS-W8-06 | closure text published; `<S>` = `1d6173e62b18d0bd141855d4ae7a4a98a6f75312`; ladder row written | [closure publication](w8_records/AFS_W8_06_CLOSURE_PUBLICATION.md) |
| AFS-W8-07 | handoff record written; acceptance met by decision, not literally (OD-AF-118 point 8) | [handoff record](ARCH_FREEZE_ECAP16_HANDOFF.md) |
| AFS-W8-08 | terminal check recorded; N13 met (scoped) | [terminal record](w8_records/AFS_W8_08_N13_TERMINAL_VERIFICATION.md), [OD-AF-125](operator_decisions/OD-AF-125-APPLICATION-OF-OD-AF-122-STEP-7-AT-1D6173E6-2027-01-01.md) |

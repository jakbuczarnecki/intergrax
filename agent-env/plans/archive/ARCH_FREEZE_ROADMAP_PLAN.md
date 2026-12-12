# ARCH-FREEZE full roadmap execution plan (W3 → CLOSED)

> **Archive.** The canonical product roadmap is now [`ARCH_FREEZE_ROADMAP.md`](../../docs/project/maintainers/qualification/ARCH_FREEZE_ROADMAP.md) (requirement trace: [`ARCH_FREEZE_REQUIREMENT_TRACE.md`](../../docs/project/maintainers/qualification/ARCH_FREEZE_REQUIREMENT_TRACE.md)). This file is kept as history and evidence only. Do not read it to determine current tasks, order or procedure.

Status: **ARCHIVED - historical record, not an active plan (superseded 2026-12-06)**. Nothing below is a task, launch card or instruction; current tasks are only in the canonical roadmap linked above. Original status line: revision 5, ready for launch. Prepared 2026-12-04 by the ARCH-FREEZE orchestrator (native Claude Code orchestration). No implementation was started to produce this plan.

Base: `development` @ `3334f1706` (PR #827 AF batch 1, #828, #829 merged; #828/#829 touch no W3 write set). Sources (all paths under `docs/project/maintainers/qualification/arch_freeze_program/` unless stated):
- `MEP-AF2_v2.1.md` incl. Appendix V6 (MEP:937-990), which overrides sections J/K: no train branch, W3 runs on `development`, G2/R/FCS/M3 redefined, held paths frozen from G2, D-4 = max 2 writers.
- `RW_PLAN.md` (§7 lifecycle, §9 serialization edges, §15/§17/§18 G2 conditions), `rw_plan.v1.json`, `ARCH_FREEZE_NODE_LEDGER.md`, `KNOWN_RED_REGISTER.md`, `WP12_OPEN_QUESTIONS.md`, `docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md`, delegation records.
- Ticket files `governance/tickets/T-IGX-*.md` and canonical plans `governance/tickets/plans/`.

> **Procedure superseded (T-IGX-152-B, MEP-AF2 Appendix V7 N9):** the procedural content of §0, §3, §4, cards L-01..L-07, the shared ledger-writer rule and the P-packet is superseded by `agent-env/rules/intergrax-core.md`, `docs/project/technical/devos/PARALLEL-EXECUTION.md`, [`AF_EXECUTION_AUTHORIZATION_RECORD.md`](../../docs/project/maintainers/qualification/arch_freeze_program/AF_EXECUTION_AUTHORIZATION_RECORD.md) and the [decision register](../../docs/project/maintainers/qualification/ARCH_FREEZE_OPERATOR_DECISION_REGISTER.md) (E-1..E-15); stages S0-S9, nodes, edges and acceptance below stay binding.

## 0. How to use this plan

- Each stage (S0-S9) has subsections with task tables. A task is launchable when all its `Depends` are DONE and its `Authority` is satisfied.
- Task kinds: **W** writer (own worktree under `D:\Projekty\_wt\intergrax\<slug>`, Operator-selected model, plan mode first), **R** read-only research, **V** independent verification (fresh session, never the implementer/planner), **A** independent auditor (needs Operator START confirmation, MEP:554), **O** Operator-only signature/decision, **I** integration (PR to `development` with merge commit, no squash/rebase; Operator-authorized per batch).
- Integration: agents never create PRs, merge, push or integrate branches. They hand over V-PASSed branch SHAs; the Operator creates and merges each AF-CLOSE batch PR (merge commit), per core rules and P-5.
- Concurrency: max 2 W at a time (V6 D-4, MEP:974); max 6 live sub-sessions, max 5 implementers (MEP:558); **one pytest process program-wide** behind the shared lock `D:\Projekty\_wt\_locks\pytest.lock` (MEP:559, 043-A plan:379); overlapping write sets serialize (MEP:392, 560, 834-838).
- Every W task: plan → orchestrator review against ticket scope, write set and digest → implement on own branch → `igx_gov ticket` → V review → I batch.
- Shared ledger rule: every OP-B evidence branch edits the same ledger files (`RW_PLAN.md`, `rw_plan.v1.json`, `SOURCES.sha256`, `continuation/RED_FIRST_GA2R_RESULT.{json,md}`, `tests/unit/governance/test_build_rw_plan.py`, `T-IGX-073-E.md`). Because these files are shared, **evidence writers do not edit them**: a writer commits only its ticket write set, its ticket file and its own new `continuation/RED_FIRST_EXECUTION_FRZ-<row>_*.log` files, plus a settlement note in its ticket. One serialized **ledger writer** (task L-03, later the S1.4 docs session; one at a time) applies each V-PASSed settlement to the shared files. Integration follows the batch-1 recipe (`.tmp/session/arch-freeze-orch/INTEGRATION_BATCH_1.md`): merge commits in a fixed order, regenerate with `build_rw_plan.py` (never hand-merge), fix `len(missing)` and the GA2R `totals` by hand after each merge, then `--pre-g2`.
- Amendment plans (043-A, 051-H, 051-G) are drafted by a plan-only session (`igx-architect`) into `.tmp/session/arch-freeze-orch/amendments/`; the S1.4 docs writer commits them. Plan-only sessions take no writer slot.
- A product change after G2 returns the program to W3/W4 (new RB); a test/gate change after M3 returns to W6/W7 (MEP:729-730).

## 1. Baseline (verified 2026-12-04)

| Item | State |
|---|---|
| SHA ladder | G2, R, FCS, M3, ENTRY, ARCH-FREEZE: NOT SET (MEP:956, ledger:7) |
| OP-B (12 rows) | RED_AT_PREFIX 6: BND-05, DEBT-02, EXE-02, SEC-06, TYP-01, TYP-03. EVIDENCE_MISSING 6: BND-06 (043-J), DEBT-03 (051-H), DEBT-04 (051-F), PLG-05 (043-A), TEN-02 (078-D), TYP-05 (051-G) |
| `--pre-g2` | exit 1 (expected until S2 done) |
| Landed W3 | 043-A, 043-B, 043-G, 043-H, 051-B, 051-D, 051-E, 051-H (Part OP-B); `arch-freeze/rw-train` fully contained in `development` |
| Implemented, `quality_gate` (code on `development`, awaiting audit/closure) | 043-C, 043-D, 043-E, 043-I, 043-M, 043-N, 044-F, 046-D, 051-I |
| Plan digest MISMATCH (re-approval needed) | 043-J, 051-C, 051-F, 051-G, 065-A (`verify_plan_approval.py` FAIL @ 3334f1706). 051-N: verifier OK (approved 2026-11-29 over `9915282d`; the ticket's later `Plan digest: c2c6c138` paragraph is a stale draft note, cleaned in S0.1) |
| Digest MATCH, approved, not landed (`verify_plan_approval.py` OK) | 043-F (draft lifecycle), 046-G, 051-N, 078-C, 078-D (A1 on `af-a5-078d`), 078-E, 051-A. 052-I: digest recorded, no Approved line |
| Unmerged branches with commits | `af-w3/ticket-043m` (2), `w3/t-igx-043-i-evol-coverage` (1), `w3/t-igx-043-m-wave-diff` (1), `w3/t-igx-078-c-typed-exposure-completion` (2) |
| In flight | AF-A4 (051-A): 2 commits on local `af-a4-051a` (`945a66f29`, `893761dbe`, base `ed7322dc8`), full regression running, not pushed; AF-A5 (078-D) stopped with 5 commits on local `af-a5-078d` @ `b4a2070f4` (base `ed7322dc8`, not pushed): TEN-02 red-first candidate under amendment A1 (Operator-approved 2026-12-04T09:17:30+01:00, digest `3b080450`), ON HOLD for integration (P-8) |
| Post-G2 tickets | 052-F/G/H have digests, no approval; 052-A/B/C/D/E, 053-A/C..J digest pending; PT-Q02, PT-Q03, PT-Q13, FCS, ENTRY, ECAP-2C, PFP-ACTIVATE/VERIFY, 13× PROMOTE-*, W8-INDEP-CONFIRM, FRZ-FRZ, B8-ECAP-16: **no ticket** |
| Known-red register | 28 rows: FIX 20, ENV 8; FIX rows block M3; KR-15..19, KR-24 have no owner |
| Delegation | Standing record 2 covers 043/044/046/051 digests **only on `arch-freeze/rw-train`, before FCS**; OD-AF-20 covers 050/052 docs+ticket-only PRs; OD-AF-23 (S1–S5 standing delegation re-scoped to development-as-train) DECIDED 2026-11-26 (ODR:171); the published `RW_TRAIN_STANDING_DELEGATION_RECORD.md` is still train-scoped (:13) and S3–S5 are cited from a session artefact only |

## 2. Decisions taken autonomously (recommended options)

Taken under the Operator instruction of 2026-12-04 ("adopt recommended options"). None of them is an Operator signature; items that only the Operator may sign are in section 3.

| ID | Question | Decision | Basis / consequence |
|---|---|---|---|
| D-01 | Integration target | `development` (no train branch) | MEP V6 (MEP:943, 973). Ticket texts naming `arch-freeze/rw-train` are read as `development`; landing records note it |
| D-02 | Digest mismatches (5 tickets) | One Operator re-approval packet of the current digests (section 3, P-1) **and** republish the OD-AF-23 record re-scoped to `development` (P-2) so future W3 approvals on `development` can be delegated | Without P-2 every amendment needs the Operator; cost = 1 docs PR |
| D-03 | DEBT-03 red-first | Keep option (a) (already recorded, OPERATOR_ITEMS:66): seeded red case required. Owner: amendment of T-IGX-051-H adding a compatibility-seam counting gate node + seeded case | Needs new 051-H digest (P-1) |
| D-04 | PLG-05 | Amendment of T-IGX-043-A using `plugin_provenance` (now available after 051-B) | New 043-A digest (P-1); also fixes the 6 STRICT-with-discovery tests recorded as 051-B residual (MINOR-1/2) |
| D-05 | 051-A ordering | §9 lists predecessors 043-C, 043-J, 043-N, 051-C, 051-N, 078-C. AF-A4 may finish on its branch, but **no integration** of 051-A before those land; rebase-by-merge of `development` into the branch before review | Avoids out-of-order product change |
| D-06 | DP-54 (ECAP-EXEC executable) | **YES — already DECIDED by the Operator 2026-11-17** (ODR:63, :86; WP12_DAG:141). T-IGX-052-E stays open; its scripts/.github part must land before G2 (MEP:964, RW_PLAN:1877) | Not an orchestrator decision; 052-E plan approval goes to P-4 |
| D-07 | OD-AF-06, OD-AF-16a, OD-AF-18, OD-AF-17 | OD-AF-06/16a/18: already DECIDED A (ODR:31-34). OD-AF-17: OPEN and reserved (ODR:91, MEP:923); recommended A, but only the Operator answers, and **before G2** because option A edits `scripts/qualification/verify_ebh7_p03_immutable_evidence.py` (scripts frozen from G2, MEP:960) | P-7, task S2.7 |
| D-08 | WP12 open questions (Q01..Q17) | **Proposed only** (Operator-only, WP12_OPEN_QUESTIONS:1): recommended options per WP12 (Q12 "A or C"); Q15 per row needs the Operator (gate-meaning, DP-60, not delegable). Q01/Q11/Q12/Q14/Q15/Q17 already dispositioned (WP12 §F) | Added to P-4 |
| D-09 | Missing post-G2 tickets | Scaffold them in S1.4; PR merge of docs/ticket-only scaffolding under OD-AF-20. Plan `Approved:` lines (incl. K3 guard, KR-FIX tickets, 053-*) go to the Operator (P-1/P-4); OD-AF-20 does not cover them (ODR:47, MEP:584) | No product code in the scaffolding PR |
| D-10 | KR rows without owner (KR-15..19, KR-24) | Assign to new W3 tickets created in S1.4 (product FIX must land before G2, otherwise M3 is impossible without a new RB) | FIX rows block M3 |
| D-11 | 043-I residual failures | Treat as unverified; S0 recon task measures them; fix inside 043-I write set if needed | |
| D-12 | Auditor separation | Orchestrator choice, stricter than MEP:596 (≥2 auditors, ECAP-2C ≠ PT-Q02): four distinct auditor sessions for PT-Q02, ECAP-2C, PT-VBN, W8-INDEP-CONFIRM, plus separate auditor sessions for PT-AUD-ENF1 and PT-AUD-ENF12 (S1.6h); certifier and activation delegate separate (MEP:596-598); no implementer session may equal an auditor, certifier or delegate session (MEP:614) | |
| D-14 | Writer cap | AF-A4 and AF-A5 count against the 2-writer cap (MEP:974) until committed and stopped; S0.1 + S0.4 run sequentially in one docs session; S1.4 always occupies a writer slot; before every launch the file-scope intersection is computed (MEP:560) | |
| D-13 | Unmerged W3 branches (043-I, 043-M, 078-C) | Recon in S0; integrate via V + I if inside approved write set, else discard with record | |

## 3. Operator launch packet (one message; only the Operator can do these)

| # | Item | Needed by |
|---|---|---|
| P-1 | Re-approve current digests (values in `ARCH_FREEZE_OPERATOR_PACKET.md`): 043-J, 051-C, 051-F, 065-A; 051-G: choose the Any/object baseline and TYP-05 reduction target (051-G plan §4, ticket:13), then approve the amended digest from L-04; approve later amendment digests of 043-A (PLG-05) and 051-H (DEBT-03) when S1 sessions produce them | S1.1-S1.3 |
| P-2 | Sign the republished OD-AF-23 record (decision already taken, ODR:171; S0.4 re-scopes the published record to `development` and publishes S3–S5) | all delegated W3 approvals |
| P-3 | Optional: Operator re-decision of DP-54 only if descoping ECAP-EXEC is wanted (default: stays YES) | — |
| P-4 | Approve plans: 052-I, 052-E (ECAP-EXEC), 053-H (PT-S05), 053-I (PT-S06), 052-B (manifests), K3 held-path guard, KR-FIX tickets, other 053-*; answer open WP12 questions (D-08); 051-N questions Q-AB-02 (GM-AB-1), Q-AB-04, Q-AB-06, Q-AB-07 | S1.4, S2, S5 |
| P-7 | OD-AF-17 answer (recommended A: baseline JSON on identity allowlist) — reserved item: a one-word "P-7: A" from the Operator is still needed before S2.7 | S2.7 |
| P-5 | Integration path: before G2 only AF-CLOSE merges product changes (MEP:945, D-2); the D-3 orchestrator merge-only override (ODR:121) is not in force without the Operator-signed `role_registry.yaml` change (ODR:142). A (recommended): V-PASSed batches go to the AF-CLOSE lane and the Operator merges each batch PR (merge commit). B: sign the role_registry change | every I task |
| P-8 | Reconcile AF-A5 amendment A1 (078-D red-first evidence committed while S0 freeze said "no new implementation") with the freeze: keep the branch as the S1.1f candidate (recommended) or discard it | S1.1f |
| P-9 | GitHub ruleset stages PT-S01..S03 (S1.6g), human-only; PT-S07 optional, recommended off. P-4 also gets T-IGX-046-H (PT-G01) | before S1.6h / S4.6 |
| P-6 | START confirmations for independent auditors (PT-AUD-ENF1, PT-AUD-ENF12 in S1.6h; PT-Q02 at G2; ECAP-2C, PT-VBN at M3; W8-INDEP-CONFIRM) — given when each stage is reached | S1.6, S4, S7, S8 |
| Reserved (later) | OD-AF-12 (RB-2 line), FCS, OD-AF-14 (M3), ENTRY, OD-AF-15, OD-AF-16b, OD-ARCH-FREEZE-01, DS-ADM, OD-AF-10, OD-AF-11 | S4-S9 |

## S0. Housekeeping and recon (docs/read-only, start immediately after launch)

| Task | Kind | Content | Depends | Exit |
|---|---|---|---|---|
| S0.1 | W (docs) | Landing records for 043-A, 051-B, 051-H (PR #827); refresh RW_PLAN §7 lifecycle via `build_rw_plan.py`; mark the stale `c2c6c138` digest paragraph in T-IGX-051-N as superseded | — | ticket files say landed; RW_PLAN regenerated |
| S0.2 | R | Recon of quality_gate tickets (043-C/D/E/I/M/N, 044-F, 046-D, 051-I): what is on `development`, what is missing, 043-I residuals | — | table per ticket: DONE-on-dev / gap |
| S0.3 | R | Recon of unmerged branches 043-I, 043-M, 078-C (D-13) | — | integrate / discard per branch |
| S0.4 | W (docs) | Republish `RW_TRAIN_STANDING_DELEGATION_RECORD.md` re-scoped to `development` incl. S3–S5 (OD-AF-23, ODR:171; P-2) | — | PR ready for Operator |
| S0.5 | O | Operator decisions: blanket "accept recommended options" of 2026-12-04 recorded in `.tmp/session/arch-freeze-orch/OPERATOR_DECISIONS_2026-12-04.md`; P-2 signature, P-7 one-word answer, P-9 ruleset changes, P-1b counts and P-1c digests still come from the Operator when presented | S0.4 for P-2 | each item recorded verbatim by a writer |

## S1. W3 remainder (product), lanes ordered by RW_PLAN §9

Max 2 writers at a time. Order within the stage is the lane order below.

### S1.1 OP-B evidence lane (pre-G2 critical)
| Task | Ticket | Rows | Depends | Authority |
|---|---|---|---|---|
| S1.1a | 043-A amendment | PLG-05 | P-1 (new digest); serialize with S1.1c (`harness_host_runtime.py`), S1.2c (host `factory.py` ×8, scaffold) and S1.3a (`nexus_loop.py`) | Operator. Amendment must name the product composition paths wiring `installed_digest_resolver` into `PluginProvenanceAdmission` and a red-first node that fails for the real reason (RW_PLAN:112, :174, :319-320; 043-A plan:533) |
| S1.1b | 051-H amendment | DEBT-03 (seam gate + seeded red) | P-1 | Operator. Adds a compatibility-seam inventory gate script + test, today outside the write set (051-H plan:85, ticket:64, RW_PLAN:97); scripts/tests only, disjoint from every other W3 write set once ledger files are excluded (ledger rule) |
| S1.1c | 043-J | BND-06 (+ part 2) | P-1, 043-N | re-approval |
| S1.1d | 051-G | TYP-05 | P-1 (baseline + target + amended digest) | Operator. Amendment (L-04) adds the OP-B red-first section: the current TYP-05 prefix red fails for FileNotFound, not behaviour (RW_PLAN:193). Landing order per RW_PLAN §9 (:676-678): **051-F → 051-G → 078-C**; 078-C owns the ratchet-baseline refresh (WL-K1-B-02), which settles the 051-G plan:30 note |
| S1.1e | 051-F | DEBT-04, REG-09 | P-1, 051-N | re-approval |
| S1.1f | 078-D | TEN-02, TEN-07 | 051-A landed (landing order per A1) | approved (A1, digest `3b080450`); evidence on `af-a5-078d` @ `b4a2070f4`, held: fresh V review, then P-8, then integration after 051-A |

### S1.2 Trust / supply / gates lane
| Task | Ticket | Depends |
|---|---|---|
| S1.2a | 051-C (TRUST) | P-1, 043-C, 043-H |
| S1.2b | 051-N | 051-B (landed); approval valid (2026-11-29). Start check needs the Q-AB-02 / GM-AB-1 answer before Part B; Q-AB-04/06/07 stay separate Operator obligations (ticket :32, :92) — all in P-4 |
| S1.2c | 043-C closure (quality_gate → landed) | S0.2 |
| S1.2d | 043-N, 043-M closure | S0.2, S0.3, S1.2c (043-C before 043-N, RW_PLAN:638); 043-M also after 043-I closure (S1.5a; RW_PLAN:637, 666) |
| S1.2e | 043-F (draft → approved plan → implement) | 043-C |

### S1.3 Tenant / typing lane
| Task | Ticket | Depends |
|---|---|---|
| S1.3a | 078-C (TYP-01/03 landed evidence; RPL-04) | 051-F, 051-G, S0.3 |
| S1.3b | 051-A (AF-A4 in flight) | 043-C, 043-J, 043-N, 051-C, 051-N, 078-C (D-05) |
| S1.3c | 078-E | 051-F |
| S1.3d | 046-G | — |
| S1.3e | 065-A (outside train) | P-1 |

### S1.4 Ticket scaffolding (docs/ticket-only, OD-AF-20)
| Task | Content |
|---|---|
| S1.4a | Plans + digests for 053-H (PT-S05), 053-I (PT-S06), 052-B (manifest drift gate), K3 held-path guard, 046-H (PT-G01) |
| S1.4b | New tickets for T-AF2-CLOSED-WORLD (S1.6d), PT-Q02, PT-Q03/RB-2, FCS record, PT-Q13, ECAP-2C, PFP-ACTIVATE, PFP-VERIFY, PROMOTE-* (13), W8-INDEP-CONFIRM, FRZ-FRZ, B8-ROADMAP, B8-ECAP-16, POST-BASELINE |
| S1.4c | New FIX tickets for KR-15..19, KR-24 (D-10) |
| S1.4d | Plans/digests for 052-A/C/D, 053-A/C/D/E/F/G/J (W5) and approval requests for 052-F/G/H |

### S1.5 Quality-gate closure
| Task | Kind | Content |
|---|---|---|
| S1.5a | V | Independent review per quality_gate ticket (043-D/E/I, 044-F, 046-D, 051-I) against ticket scope; residual fixes by the owning W |
| S1.5b | W | KR FIX tickets from S1.4c |

### S1.6 W1/W2 residual nodes (added in revision 4 after the coverage check)

SCOPE closed on its hard edges only (MEP:519). The ledger still shows W1/W2 nodes as UNK, REQ or PARTIAL (68 coverage-matrix rows cite S1.6; 62 cite only S1.6) (`ARCH_FREEZE_NODE_LEDGER.md`, V5). Their ticket files read `plan_approved` while commits exist, so the lifecycle field is stale. Later stages consume them:
- PT-D01/05/07/12 feed PROMOTE-DOC.
- PT-D02 and PT-R01..R03 (EDER) feed PROMOTE-DEBT and N7.
- PT-S01..S03, PT-AUD-ENF1 and PT-AUD-ENF12 feed AUD-10 and N10.
- PT-G01 is a G2-only gate. PT-G02 is the FRZ evidence surface for the OP-B rows.
- PT-E04, PT-D08 and PT-E05 feed PT-Q02.
- CLOSED-WORLD, BND-CLOSURE and TYP-MEASURE feed PT-WA, TYP-05 and N3.
- FRZ-MATRIX, SSOT-RECONCILE-B and RM499-ENTRY feed N3 and N4.
- CI-HEAD-RUN and EXPECTED-RED-PROBE define the expected-red set at G2.

The per-node list is in [`ARCH_FREEZE_COVERAGE_MATRIX.md`](ARCH_FREEZE_COVERAGE_MATRIX.md), rows marked `S1.6`. Nodes named explicitly here because no task row below names them: T-IGX-078-A and T-AF2-VALIDATOR-INDEP-REVIEW (PARTIAL) are dispositioned by S1.6a and, if RESIDUAL, closed in S1.6d; T-IGX-041-P is verified in S6.4 (EX-L-12, PT-Q11/Q12).

| Task | Kind | Content | Depends |
|---|---|---|---|
| S1.6a | R | Disposition recon at the current pin, one row per S1.6 node. Classify each as `LANDED` (write set merged; cite merge commit), `RESIDUAL` (what is left, owning ticket), `VOID` (DAG optional, decision cited) or `SUPERSEDED` (successor node cited). Sources: ticket, `git log --grep`, DAG row, ledger row. Output to `.tmp/session/arch-freeze-orch/s16_dispositions.md`. Takes no writer slot | — (runs with L-01) |
| S1.6b | V | Independent check of the S1.6a table against the cited commits | S1.6a |
| S1.6c | W (docs) | The ledger writer (L-03, later S1.4) records the dispositions in `ARCH_FREEZE_NODE_LEDGER.md` and fixes the stale ticket lifecycle fields (042-A..D, 044-A/B/C/E, 046-A/B/C/E, 047-A, 050-D/F/L). Authority: OD-AF-20 covers only the 050-D/F/L fields; the 044/046 fields go under P-2 (OD-AF-23) only if its merged record names them; the 042 and 047 fields, and any field the record does not name, go to the Operator | S1.6b |
| S1.6d | W | Pre-G2 residuals, each under its own ticket. **PT-G01** (046-H, `plan_pending`; G2-only gate) needs a plan digest, so it joins the P-4 list. PT-G02 is S1.3d (046-G). PT-E04 (044-E) and PT-E05 (044-F, S1.5a) close before PT-Q02. **T-AF2-CLOSED-WORLD** has no ticket (050-E absent), so S1.4b adds one; BND-CLOSURE re-runs on it at the implementation pin. TYP-MEASURE has one owner: L-06 (051-G) runs it at its implementation pin and that output is the P-1b baseline count. PT-WA, T-IGX-078-A and T-AF2-VALIDATOR-INDEP-REVIEW residuals close here | S1.6c, S1.4a, S1.4b; P-4 for 046-H |
| S1.6e | W (docs) | Docs residuals: the PT-D/PT-R batches and PT-E00..E03, FRZ-MATRIX, SSOT-RECONCILE-B and RM499-ENTRY. These are docs paths, which G2 does not freeze. They land before T-B7-LOCK-FREEZE-SHA (M3); EDER (PT-R*) before the S5 pin | S1.6c |
| S1.6f | R + I | CI-HEAD-RUN and EXPECTED-RED-PROBE re-run at the G2 candidate. Their output is the expected-red set that S3.1 uses | S1.6d, before S3.1 |
| S1.6g | O | PT-S01 (enforcement trial), PT-S02 (Stage 1 required checks) and PT-S03 (Stage 2) change GitHub rulesets on `development`. That is human-only, packet item P-9. PT-S07 auto-merge is optional (DP-67) and void unless the Operator enables it | S1.6a, S1.6b, P-9 |
| S1.6h | A | PT-AUD-ENF1 (after PT-E01/E02/E03/R02) and PT-AUD-ENF12 (after PT-S01..S03, before Stage 3 = PT-S04 in S4.6). Both are independent auditors and need P-6 START | S1.6e, S1.6g, P-6 |
| S1.6i | V | Diagnostic runs PT-V02..V06 and the B-1/B-2 alpha campaigns (PT-B01/B02). PT-B01/B02 are marked PREDECESSOR_CONTRACT_SATISFIED at SCOPE (ledger :9); they are only recorded, not re-run. PT-V0x are re-run only where S1.6a finds no recorded run | S1.6a |

## S2. Pre-G2 items (RW_PLAN.md:1877)

| Task | Ticket | Depends | Note |
|---|---|---|---|
| S2.1 | 052-I (FRZ-FRZ-10 guard prep) | P-4 | first |
| S2.2 | 053-H PT-S05 | S2.1, P-4 | scripts/.github, must land before G2; + mandatory ticket-less docs-only PR trial (MEP:482) |
| S2.3 | 053-I PT-S06 | S2.2 | |
| S2.4 | 052-B manifest drift gate | P-4 | |
| S2.5 | K3 CI held-path guard | S1.4a, P-4 | |
| S2.6 | 052-E ECAP-EXEC scripts/.github part | 052-E plan + Operator approval (P-4) | DP-54 = YES (ODR:63) |
| S2.7 | OD-AF-17 option A allowlist edit + independent DP-60 review | P-7 | scripts frozen from G2 |
| S2.8 | PT-C01 ENT manifest/engine part (product, `intergrax/platform/enterprise_audit/`) | P-4 | must land before G2 (MEP:466-467); W6 052-G keeps only the runs |

## S3. G2

| Task | Kind | Content |
|---|---|---|
| S3.1 | V | Full G2 readiness check: S1.6c dispositions recorded, S1.6d done, S1.6f expected-red set refreshed; `verify_rw_plan_phase_check3.py --pre-g2` exit 0 (12/12), every W3 ticket landed, §17 items merged, CI green except expected-red set (ACT-N11 red until RB-2), SCOPE predecessors (§18); EC campaign F group B and AF-CLOSE absorbed scope (EC-V7-A residuals, T-IGX-077-* — no ticket files found, confirm in S0.2 —, ownerless PT-*) landed or dispositioned (RW_PLAN:1878, MEP:945) |
| S3.2 | I | Last product merge → record G2 SHA (docs commit in ledger). From here held paths (incl. `scripts/`, `.github/`) frozen |

## S4. W4: wave audit, RB-2, R, FCS

| Task | Kind | Content | Depends | Who closes |
|---|---|---|---|---|
| S4.1 | A | PT-Q02 independent wave + IIAC delta audit `a73d15ab3..G2`; needs exactly PASS | G2, P-6 | auditor #1 |
| S4.2 | W (fixes) | Any PT-Q02 finding → back to W3 (new G2) | S4.1 FAIL | |
| S4.3 | A + delegate | PT-Q03 / RB-2: certifier + activation-delegate sessions, IIAC-GOV-1 manifest | S4.1 PASS | certifier; OD-AF-12 Operator |
| S4.4 | W (docs) | R = RB-2 phase-2 docs commit; `git diff G2 R` docs only | S4.3 | |
| S4.5 | O | FCS product-freeze confirmation docs commit; `verify_iiac_policy_activation.py --require-in-force` exit 0; governance-fast green | S4.4 | Operator |
| S4.6 | W | PT-S04 after ≥20 green runs | S4.5, S1.6h (ENF12 PASS), P-9 | |

## S5. W5: pre-pin preparation

Parallel set (max 2 writers), all docs/tests/governance — no product paths (`git diff G2 <tip>` empty on product paths):
- PT-Q04 (053-A), PT-PB (053-C, Path-B flags per row), PT-D09 roadmap (053-D), PT-D10 checklist A/B (053-E), PT-AUD-DOC (053-F), PT-D11 (053-G), PT-AUD-ENFA (053-J).
- T-B7-PFP-ACTIVATE (before LOCK), T-AF2-MANIFESTS final (052-B), T-AF2-ECAP-REVISION final (052-D, FRZ recount), T-AF2-VBN-DOSSIER final, T-AF2-ENT-BASELINE-PREFREEZE (after PT-S06, RED-CLASSES; 5-step delegated chain).
- Operator: OD-AF-06 / OD-AF-16a (A) in the pre-pin packet (OD-AF-17 is answered by P-7 before G2).
Exit: all merged and reviewed before the pin (MEP:522).

## S6. W6: requalification → M3

| Task | Ticket | Content |
|---|---|---|
| S6.1 | 052-F | PT-B1W, PT-B2W, PT-BA (Campaign B ω at FCS), PT-Q08 TOOL-LIFE-X, PT-Q09 DIST-SCALE-X |
| S6.2 | 052-G | PT-C01, PT-Q05 ROADMAP-REPLAY-X (=0), PT-Q06 STATE-X/TRACE-X, PT-Q07 TENANT-X/TEN-REVAL, PT-Q12 family suites |
| S6.3 | — | W6 identity probe on pre-pin tip (MEP:480) |
| S6.4 | 052-H | PT-D13 → PT-Q11 EBH-7 final pin + independent B6 = **M3**; also verifies T-IGX-041-P (EX-L-12) together with PT-Q11, and PT-Q12 in S6.2 |
| S6.5 | O | OD-AF-14 M3 confirmation |
Exit: known-red set at M3 contains only ENV/OUT rows; verdicts published.

## S7. W7: freeze certification at M3 → ENTRY (docs only, under `qualification/`)

Order: T-B7-LOCK-FREEZE-SHA (=M3) → PT-Q13 (L1-L3, FULL, FREEZE run, clean checkout, AUD-10) → T-B7-ECAP-2C (auditor #2, ≠ PT-Q02) → PT-VBN (auditor #3, 7 verdicts) → certifier: REQUAL-HIST-PASS, TEN-REVAL, CMP-REVAL, 13× PROMOTE-* (PROMOTE-RPL after VBN-ACCEPT; DEBT/BND/TYP blockers resolved by S1) → T-B7-COORD-ARCH-FRZ → **ENTRY** (Operator L499 check). OD-AF-08 label normalization.
Exit: architecture-scoped OPEN = 0 except W8 set {FRZ-FRZ-01, -02, -09, -10, -13}.

## S8. W8: admission

T-B7-PFP-VERIFY (CHANGED-SINCE M3) → T-AF2-POST-BASELINE (PT-Q13, ENTRY, OD-AF-16b, OD-AF-17) → T-AF2-W8-INDEP-CONFIRM (auditor #4) → T-B7-FRZ-FRZ §15 dossier → DS-ADM / OD-ARCH-FREEZE-01 (Operator) → T-B8-ROADMAP → T-B8-ECAP-16.
Invariant: `executable_identity_violations(M3, HEAD)` empty at every W8 commit.

## S9. Closure N1-N13

Terminal check per `continuation/w8/W8_N13_TERMINAL_PREP.md`: N1 ladder, N2 ancestry/docs-only G2..R/identity, N3 predecessors + RM@499, N4 FRZ OPEN/BLOCKED = 0 (Path-B excepted), N5 VBN, N6 ECAP §2.C, N7 EDER frozen, N8 manifests drift-gated, N9 IIAC IN_FORCE, N10 required checks live, N11 PFP verified, N12 ODs recorded, N13 terminal consistency. Operator OD-AF-15 closure text → **ARCH-FREEZE CLOSED**.

## 4. Launch sequence and wave-1 launch cards

Writer slots: AF-A4 (051-A, 2 commits, regression running) holds 1 slot until it reports DONE and stops; AF-A5 is stopped (branch held, P-8), so it holds none. Packet to sign: [`ARCH_FREEZE_OPERATOR_PACKET.md`](ARCH_FREEZE_OPERATOR_PACKET.md).

Every launch: `start_session` (Operator-selected model, plan mode, fresh), brief = the card below + ticket path + the pytest lock rule; the session creates its worktree under `D:\Projekty\_wt\intergrax\<slug>` (V sessions: detached at the reviewed SHA, never another session's worktree) per `/igx-worktree` from `origin/development`, never pushes, ends with `DONE: <branch> <sha>` or `BLOCKED: …`. Before each W launch the orchestrator recomputes the write-set intersection with every live W (MEP:560).

| Card | Task | Kind / slot | Gate to launch | Write scope | Tests / checks | Exit |
|---|---|---|---|---|---|---|
| L-01 | S0.2 + S0.3 recon | R, no slot | now | none | none (read-only; `git log`/`git diff` only) | table per quality_gate ticket and per unmerged branch: DONE-on-dev / gap / integrate / discard; plus the S1.6a disposition table for the S1.6 nodes (68 matrix rows citing S1.6); 043-I residuals and the 8 Embedding tests classified |
| L-02 | V review of `af-a5-078d` @ `b4a2070f4` | V, no slot | now (pytest only after AF-A4's regression releases the lock) | none | diff vs T-IGX-078-D A1 plan; `verify_plan_approval.py` on 078-D; one pytest over `tests/unit/scripts/test_t01_runtime_event_tenant_propagation_emitters.py tests/unit/governance/test_build_rw_plan.py` | PASS / FAIL report; integration still waits for P-8 and 051-A |
| L-03 | S0.1 then S0.4; then **ledger writer** | W docs, slot 2 | now | ticket files 043-A, 051-B, 051-H, 051-N (stale digest paragraph); the shared ledger files via `build_rw_plan.py`; `ARCH_FREEZE_NODE_LEDGER.md` and the lifecycle fields of 042-A..D, 044-A/B/C/E, 046-A/B/C/E, 047-A, 050-D/F/L (S1.6c, only after S1.6b and with the S1.6c authority); `Approved:` lines for P-1/P-4 items whose digest matches the decision record; `RW_TRAIN_STANDING_DELEGATION_RECORD.md` (OD-AF-23 re-scope) | one pytest (under the lock) over `tests/unit/governance/test_build_rw_plan.py tests/unit/governance/test_verify_rw_plan_phase_check3.py`; `--pre-g2` count unchanged (6/12) | branch for V + I; OD-AF-23 record for P-2; stays the single ledger writer until S1.4 takes over |
| L-04 | Amendment drafts 043-A (PLG-05), 051-H (DEBT-03), 051-G (TYP-05 OP-B red-first + baseline JSON shape; each amendment adds its own `continuation/RED_FIRST_EXECUTION_FRZ-<row>_*.log` files to the write set) | plan-only (`igx-architect`), no slot | now | `.tmp/session/arch-freeze-orch/amendments/` only | none | three amendment plans + digests for P-1 |
| L-05 | V review of AF-A4 `af-a4-051a` | V, no slot | AF-A4 DONE and stopped | none | AF-A4's own regression record; `igx_gov ticket` | PASS / FAIL; integration held by D-05 |
| L-06 | S1.1d 051-G TYP-05 | W, slot freed by AF-A4 | P-1 051-G (baseline, target, amended digest); runs TYP-MEASURE at its pin (sole owner of the P-1b baseline count) | amended 051-G write set (scripts `*typ*`, `governance/qualification/typ_ratchet_baseline.v1.json`, 4 tests) + own ticket file + own `RED_FIRST_EXECUTION_FRZ-TYP-05_*.log`; **no ledger files** | one pytest over `tests/unit/architecture/test_rw_typ05_string_dispatch_reduction.py tests/unit/architecture/test_rw_typ_ratchet_baseline_unchanged_passes.py tests/unit/architecture/test_rw_typ_ratchet_new_any_fails.py tests/unit/architecture/test_rw_typ_ratchet_new_object_fails.py`; `check_frozen_contract_typ_ratchet.py`; `igx_gov ticket` | TYP-05 red-first evidence; ledger writer settles it after V PASS |
| L-07 | S1.1b 051-H DEBT-03 | W, the AF-A4 slot after L-06 has ended (one ledger writer stays live at all times; never L-06 and L-07 together) | P-1 051-H amendment digest | amended write set (seam inventory gate script + test) + own ticket file + own logs; **no ledger files** | per amendment, one pytest under the lock; `igx_gov ticket` | DEBT-03 seeded red-first evidence; ledger writer settles it after V PASS |

Live-session budget (max 6, MEP:558): at launch AF-A4 + L-01 + L-02 + L-03 + L-04 = 5; L-05 replaces AF-A4; L-06/L-07 start only when L-01/L-02/L-04 have ended. The orchestrator recounts before every `start_session`.

051-G may be implemented before 051-F, but its integration waits for 051-F (landing order 051-F → 051-G → 078-C). Then, as slots free (max 2 W): S1.1e 051-F (after 051-N), S1.1a 043-A amendment (serialized with S1.1c/S1.2c/S1.3a), S1.1c 043-J, S1.4 docs batch (takes a slot), S1.2/S1.3 lanes in §9 order, S2 after P-4/P-7. Integration batches go out through P-5 (AF-CLOSE lane, Operator merge) as soon as a V PASS and the ledger settlement exist; 051-A (D-05) and `af-a5-078d` (P-8, after 051-A) stay held.

Dashboard: `https://claude.ai/artifact/XstRvjjHk6rA6ndjppBknE`, updated at every task state change.

## 5. Risks

| Risk | Mitigation |
|---|---|
| Out-of-order 051-A (in flight before predecessors) | D-05 hold; merge `development` into branch and re-review |
| Shared main checkout with other sessions | never edit tracked files there; all writers in `_wt` worktrees |
| Late FIX known-red rows block M3 | D-10 owners before G2 |
| PT-Q02 FAIL resets G2 | treat S3.1 as a dry-run of PT-Q02 criteria |
| scripts/.github frozen after G2 | all script/CI work (S2, incl. S2.6 ECAP-EXEC and S2.7 OD-AF-17) lands before G2 |
| Pre-existing red app tests (EmbeddingProviderConfigurationError, 8 tests) | classify in known-red register (ENV/FIX) in S0.2 |

## 6. Verification of this plan

- Every stage exit maps to a MEP/RW_PLAN condition cited above.
- Independent review of this plan by a fresh read-only reviewer (2026-12-04): REVIEW_FAIL (1 blocker DP-54, 5 major, 5 minor); all 11 findings applied in revision 2. Stage order, §9 lane dependencies and G2 conditions confirmed.
- Revision 3 (2026-12-04, base `3334f1706`): digests recomputed and checked with `verify_plan_approval.py` (051-N moved to OK); launch cards and Operator packet added. Second independent review: NOT_READY (2 blockers: 051-G Operator baseline/target missing; parallel writers on shared ledger files; 4 major: global pytest lock, 051-F → 051-G → 078-C order, 051-G test list, 051-G amendment; 5 minor: OD-AF-23 wording, AF-CLOSE merge path, packet minimums, 6-session cap, model neutrality). All applied in revision 3. Re-check: READY_WITH_FINDINGS (3 minor, 1 info), all applied.
- No PASS, G2, FRZ, G6 or IIAC claim is made by this plan.
- Revision 4 (2026-12-04): full-roadmap coverage check. 218 node IDs were extracted mechanically from `MEP-AF2_v2.1.md` and `ARCH_FREEZE_NODE_LEDGER.md` (`T-AF2-*`, `T-B*-*`, `PT-*`, `T-IGX-*`), then matched against this plan, `RW_PLAN.md` tickets and the MEP disposition table (MEP:132-165).
  - W3 (all `RW_PLAN.md` tickets) and W4-W8 (by node or family) were already covered.
  - Gap: the W1/W2 nodes (68 matrix rows citing S1.6) outside SCOPE's hard edges had no stage. They are now covered by S1.6, P-9 and S3.1.
  - Result, one row per node, in [`ARCH_FREEZE_COVERAGE_MATRIX.md`](ARCH_FREEZE_COVERAGE_MATRIX.md): 0 unmapped.
- Revision 5 (2026-12-04): independent review of revision 4 returned FAIL (9 major, 6 minor). All 15 findings applied: unnamed nodes 078-A, VALIDATOR-INDEP-REVIEW, 041-P and PT-E01..E03, PT-WA given owners; S4.6 and S1.6g dependencies; L-03 write scope and S1.6c authority; 046-H in S1.4a and CLOSED-WORLD in S1.4b; single TYP-MEASURE owner (L-06); decision record narrowed (053-H/I, 052-B, 046-H, K3, KR-FIX, P-2, P-7); integration is Operator-only; ENF auditors in P-6/D-12; L-07 slot; S1.6 count; V worktrees detached at the reviewed SHA.
- Revision 5 re-review (2026-12-04): PASS_WITH_FINDINGS (13/15 fixed; 2 partial, 1 new major, 3 minor). Applied: L-06 → L-07 serialized on one slot; S0.5 updated; 041-P in S6.4; 042/047 lifecycle fields to the Operator; "59" removed; OD-AF-17 needs an explicit one-word answer.

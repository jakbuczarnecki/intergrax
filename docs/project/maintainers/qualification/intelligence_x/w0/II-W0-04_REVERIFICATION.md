# II-W0-04 re-verification at the candidate baseline (IIS-W0-04)

Specification: `docs/project/maintainers/delivery-specifications/INTERGRAX_INTELLIGENCE_DELIVERY_SPECIFICATION.md` (task block IIS-W0-04, "Ownership model"; C-DOC / V-DOC).

This record re-verifies the documentary closure of II-W0-04 (OD-II-W0-A-CLOSURE-01, formal G6 `II-W0-A-FORMAL-G6-01`). It does not redo the work and does not change any closure, gate, register or qualification status (Operator-reserved). All PASS results below are producer results, not an independent review.

## 1. Candidate identity

- Baseline: `origin/development` = `94f571c60dfd562678b12587a7e79d02c145782d`.
- Checked tree: the baseline tree plus this record only. The record branch is based directly on the baseline and adds only `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-04_REVERIFICATION.md`. All blob readings are `git rev-parse <baseline>:<path>`, so they read the baseline itself.
- Accepted document: `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-04_SEMANTIC_OWNERSHIP.md` (evidence baseline commit of the accepted record: `79e978feb280614e35daf2c8f09d83c9634ed348`, an ancestor of the baseline).
- Accepted blob (register line 61 and closure matrix line 12): `2aee4593fdba959e449ba5fa6c6bffe3b53071e2`.
- Current blob at baseline: `2aee4593fdba959e449ba5fa6c6bffe3b53071e2`. Delta: none (identical blob). Last commits touching the file: `a6e3a6e63` (integration), `3a3bfcb70` (implementation). The same blob is read at `a6e3a6e631d1e72aaeb779a189fa331fc5542938`.
- Register row (read only, line 61): `II-W0-04 | T-IGX-079-D | closed`, formal G6 `II-W0-A-FORMAL-G6-01` PASS (documentary with W1 deferral); closure matrix line 40 carries the same result (candidate `00ae3f6b5a882021f500b6424f8213b26263111a`, publication `a6e3a6e631d1e72aaeb779a189fa331fc5542938`). Not edited.

### 1.1 Pin table

The accepted record pins exactly one source blob: the Intelligence architecture `c89c4ccb...` at commit `79e978fe...`, repeated on all 23 matrix rows and all 17 II-OPR-06 rows (the "Source blob SHA" column; 40 rows, one distinct value). Together with its own blob that is 2 pinned blobs. Current blob against pinned blob, compared with `git rev-parse`:

| # | Document | Pinned (accepted) blob | Current blob | Status |
|---|----------|------------------------|--------------|--------|
| 0 | `docs/project/maintainers/qualification/intelligence_x/w0/II-W0-04_SEMANTIC_OWNERSHIP.md` (the accepted record) | `2aee4593fdba959e449ba5fa6c6bffe3b53071e2` | `2aee4593fdba959e449ba5fa6c6bffe3b53071e2` | UNCHANGED |
| 1 | `docs/project/capabilities/architecture/INTEGRAX_INTELLIGENCE.md` | `c89c4ccb9e253108de70b126c62c1c206063ab83` | `c89c4ccb9e253108de70b126c62c1c206063ab83` | UNCHANGED |

Counts: 2 pins compared; 2 UNCHANGED; 0 DRIFT. No drift analysis is required for the pinned set. Because the architecture blob is identical, the 23 concern rows and the 17 II-OPR-06 rows are compared against the very text the record was written from (section 2).

### 1.2 Supplementary sources (not pinned by the accepted record)

The accepted record names AHI, ERI, Autonomous Work and Self-Healing in its overlap table without pinning a blob. To re-review the overlap against current sources (spec scope), the eight owner documents were compared against their blob at the evidence baseline commit `79e978fe...`. This is supplementary and is not a pin check.

| Document | At `79e978fe` | At baseline | Status |
|----------|---------------|-------------|--------|
| `docs/project/architecture/UNIFIED_EXECUTION_ARCHITECTURE.md` | `dc99950e58d77e48fa390527909b13c50ec8632d` | `dc99950e58d77e48fa390527909b13c50ec8632d` | UNCHANGED |
| `docs/project/maintainers/architecture/AUTONOMOUS_ENTERPRISE_SELF_HEALING_STRATEGY_ARCHITECTURE_R1.md` | `805edb6d73291917956a58913ee45a4a8b7715db` | `805edb6d73291917956a58913ee45a4a8b7715db` | UNCHANGED |
| `docs/project/maintainers/architecture/SELF_HEALING_ORCHESTRATION_AND_LEARNING_ARCHITECTURE_R2.md` | `28b5d0ab74f3a09e56361dbc3a9af9a57db15bb3` | `28b5d0ab74f3a09e56361dbc3a9af9a57db15bb3` | UNCHANGED |
| `docs/project/architecture/ADAPTIVE_HARNESS_INTELLIGENCE.md` | `9bcd8581f63f5870e0c8e701f3749a73e30b9231` | `7b912f2c08482babfb6e1e51227b48436a0b75e0` | DRIFT |
| `docs/project/architecture/ENTERPRISE_RUNTIME_INTELLIGENCE.md` | `f01517585d278a39c513e9b3183f1041a8b2664e` | `f7c4b1f4f8f74368bf2fda7ce29ea3e210123a9c` | DRIFT |
| `docs/project/architecture/AUTONOMOUS_WORK.md` | `078b2c0e3d87470b5052652fa2e94864788b2601` | `c8e8cd32ffa1bd87bbacfa7cbd274f81c7ac8e36` | DRIFT |
| `docs/project/architecture/ENTERPRISE_RELIABILITY_LAYER.md` | `c2daca2e3a7d158f169c254cb6456057435d1224` | `71b65382f2b999878178124e1ab4759ef4d241ac` | DRIFT |
| `docs/project/architecture/DIAGNOSTICS.md` | `bc708b98a74a29afc32dd64261ab7c0b8ff4ca59` | `36ab87271427c9ac56fe6f84282e42cd6cc3e1ab` | DRIFT |

Counts: 8 compared; 3 UNCHANGED; 5 DRIFT. Method: `git diff -w --ignore-space-at-eol -U0 <old> <new>` (raw diffs are whole-file because of CRLF to LF; the whitespace-ignored line counts are 8/8, 1/1, 8/8, 1/1, 1/1 for the five).

| Source | What changed | Judgement |
|--------|--------------|-----------|
| AHI | ADAS status wording ("docs/ADR only / Planned" became "LAB configuration-only subset integrated, not accepted, not wired as production runtime; remaining target only", lines 65, 237, 373, 375, 399, 758), last-updated line (478), Intelligence banner (837). | Consistent. AHI "proposes and evaluates"; Governed Execution and product gates decide (line 185) is untouched, so row 18 and the AHI overlap rule hold. |
| ERI | Intelligence banner only (line 224). | Consistent. The "ERI is advisory" statement (line 27) and the W6-E "does not drive execution, apply retries, mutate lifecycle, bypass governance" limit (line 142) are untouched. |
| AW | Maturity wording moved from "runtime implementation has not started" to "partially implemented" (AW-1, AW-2, AW-3, AW-5, AW-6 done; lines 37-59), one asset link and one cross-link retargeted (66, 74, 169), one sentence of line 191, Intelligence banner (1055). | Consistent for ownership. The "Autonomous Work owns / does not own" lists (lines 291-320; lifecycle left to UER, policy left to Governed Execution) and the worker-level recovery boundary (line 573) are untouched. The status change means the AW worker-recovery slice now exists as library code (section 4, negative oracle); it does not move ownership. |
| ERL | Intelligence banner only (line 296). | Consistent. |
| Diagnostics | Intelligence banner only (line 1163). | Consistent. |

## 2. First acceptance clause: "Single owner per concern; overlap and conflict matrix"

Result (producer): met at documentary level, with the two deferrals the accepted record already declares (row 9 message-extension owner, row 23 record-only). Line numbers are baseline lines of `INTEGRAX_INTELLIGENCE.md` (UNCHANGED): §7.1 table lines 497-519, II-OPR-06 heading line 776, table header line 780, 17 failure rows lines 782-798.

### 2.1 Concern rows (23 of 23)

Accountable owner = the architecture §7.1 owner cell (cited line); "Record owner" = the accepted record's owner cell. "Match" means the record's owner is the §7.1 owner without a second or competing owner.

| # | Concern (§7.1) | Accountable owner at baseline (line) | Record owner | Match |
|---|----------------|--------------------------------------|--------------|-------|
| 1 | Admission, execution identity, lifecycle, parent/child | Execution Engine / Unified Execution Runtime (497) | Execution Engine / UER | yes |
| 2 | Single-execution goal semantics | Execution/Cognition; reuse resolved in W1 before adding types (498) | Execution / Cognition | yes (W1 reuse resolution recorded) |
| 3 | Persistent responsibility, long-lived goals | Autonomous Work (499) | Autonomous Work | yes |
| 4 | Plan proposal, validation, revision | Reasoning & Cognition on NexusPlan; topology stays Orchestration (500) | Reasoning & Cognition; topology Orchestration | yes |
| 5 | Accepted graph and delegation structure | Orchestration (501) | Orchestration | yes |
| 6 | Scheduling and interpretation | Nexus, private to Execution (502) | Nexus (private to Execution) | yes |
| 7 | Agent-step behavior | UAEP / Agent runtime (503) | UAEP / Agent runtime | yes |
| 8 | Agent definition, assembly, discovery | Agent Contracts and Assembly / Capability Catalog / canonical registry (504) | same | yes |
| 9 | Inter-agent coordination | Orchestration/Nexus shared context and handoff; message-extension owner resolved in W1 (505) | Orchestration / Nexus; W1 exact message-extension owner | yes; explicit W1 decision before implementation |
| 10 | Tool selection and invocation | Existing tool cognition; ToolRuntime owns execution (506); permission check at §7.3 line 562 | Tool cognition (selection); ToolRuntime (execution); Governance decides permission | yes (see O-3) |
| 11 | Context assembly, retrieval, retention | Context Engineering, UCL, Memory, RAG under existing owners (507) | same | yes (decomposed) |
| 12 | Principal, policy, permission, approval | Governance and canonical security boundaries; Execution applies UEA-INV-022 consequences (508) | Governance; Execution applies UEA-INV-022 | yes (see O-2) |
| 13 | RunBudget accounting and enforcement | Budget subsystem; no competing ledger (509) | Budget subsystem; single ledger | yes (see O-2) |
| 14 | Capacity admission and workload allocation | Capacity; AW owns its worker envelope, Context Engineering the input budget (510) | Capacity | yes |
| 15 | Semantic decisions and deliberation | Decision System / Decision Deliberation (511) | same | yes |
| 16 | Semantic verification | Decision Verification; criteria stay domain/product-owned (512) | Decision Verification | yes |
| 17 | Retry, recovery, uncertainty, compensation | Execution / ERL / Self-Healing; worker-level recovery stays Autonomous Work (513) | Execution / ERL / Self-Healing; AW worker recovery | yes |
| 18 | Durable configuration adaptation | AHI (514) | AHI | yes |
| 19 | Evidence interpretation | ERI / Diagnostics, read-only with respect to authority (515) | ERI / Diagnostics | yes |
| 20 | Experience retention and reuse | Memory / existing AHI and Self-Healing strategy owners, no duplicate truth (516) | Memory; AHI; Self-Healing strategy owners (distinct scopes) | yes |
| 21 | Model/provider selection and capacity | Existing routing, integration and capacity owners (517) | same | yes |
| 22 | Facts, receipts, evidence | Canonical execution records, proof receipts, governed evidence stores (518) | same | yes (see O-2) |
| 23 | Cross-domain capability acceptance | Proposed Platform Architecture owner; takes no runtime ownership (519) | Proposed Platform Architecture owner; record-only | yes; the owner is "Proposed" until adoption (F-W0A-10) |

Counts: 23 rows read; 23 owner cells match; 20 concern names are identical to §7.1 and 3 are abbreviated (rows 12, 13, 22; O-2); 2 rows carry an explicit W1 or adoption decision (rows 9 and 23, the same two the closure matrix line 31 names).

### 2.2 II-OPR-06 reproduction (17 of 17)

The accepted record states its 17 failure-class rows are a faithful reproduction. At the baseline the architecture holds 17 failure-class rows (heading line 776). Comparing the first seven cells (failure class, detection, canonical owner, permitted recovery, evidence, safe stop, forbidden behavior) of each record row with the architecture row after trimming cell whitespace: 17 of 17 identical. The supplementary column "Authority boundary" is the record's own addition and is not in the architecture.

### 2.3 Overlap re-review against current sources

| Overlap (record) | Current source and line | Result |
|------------------|-------------------------|--------|
| AHI: proposes; Governance and owners decide; Execution admits | `ADAPTIVE_HARNESS_INTELLIGENCE.md` 185 ("AHI proposes and evaluates ... Governed Execution and product gates determine whether it may proceed ... must not self-expand authority"), 517, 703 (auto-apply disabled by default) | Holds. ADAS wording drift does not touch this. |
| ERI: read-only interpretation, not admission authority | `ENTERPRISE_RUNTIME_INTELLIGENCE.md` 27 (ERI is advisory relative to Problems), 89 (Advisory), 142 (does not drive execution, apply retries, mutate lifecycle, bypass governance); Intelligence line 515 | Holds. |
| Autonomous Work: durable responsibility; Execution owns per-attempt lifecycle | `AUTONOMOUS_WORK.md` 291-320 (owns worker semantics and worker-level recovery orchestration; does not own `Task`, `Run`, `Attempt`, `Execution` lifecycle, policy, memory), 573 (does not own every underlying recovery mechanism); Intelligence lines 499, 510, 513 | Holds. |
| Self-Healing: strategies within authorized recovery; no execution identity | `SELF_HEALING_ORCHESTRATION_AND_LEARNING_ARCHITECTURE_R2.md` 11-21 (strategy is "Decision only (R1)"; execution passes safety, governance and `ExternalOperationExecutionGate`; Central Diagnostic Engine "no healing execution"); R1 line 64 (platform execution identity required) | Holds. Strategy is not an identity minter. |
| Governance / Execution | Intelligence 508; `UNIFIED_EXECUTION_ARCHITECTURE.md` UEA-INV-022 (UNCHANGED, cited by II-W0-03 re-verification) | Holds. |
| Budget / Capacity | Intelligence 509-510 | Holds. |
| Memory / Context Engineering | Intelligence 507, 516 | Holds. |

The record's row title "AHI / AHE" uses AHE (Adaptive Harness Evolution, `architecture/satellites/ADAPTIVE_HARNESS_EVOLUTION.md`); AHE does not appear in the Intelligence architecture. This is an editorial label, not an ownership defect.

## 3. Procedure

Commands run in the record worktree on the baseline tree; exit codes as observed. The grep patterns are extended regular expressions (`-E`); `intergrax agents` are paths relative to the repository root.

| # | Command | Exit | Result |
|---|---------|------|--------|
| 1 | `git fetch origin development` then `git rev-parse origin/development` | 0 | `94f571c60dfd562678b12587a7e79d02c145782d` |
| 2 | `git merge-base --is-ancestor 79e978feb280614e35daf2c8f09d83c9634ed348 HEAD` | 0 | evidence baseline is an ancestor |
| 3 | `git rev-parse HEAD:<path>` for the record and the architecture | 0 | both pins UNCHANGED (section 1.1) |
| 4 | `git rev-parse 79e978fe:<path>` and `HEAD:<path>` for the 8 supplementary sources | 0 | 3 UNCHANGED, 5 DRIFT (section 1.2) |
| 5 | `git diff -w --ignore-space-at-eol -U0 <old> <new>` for the 5 DRIFT sources, read in full | 0 | judgements in section 1.2 |
| 6 | Script: split the 23 §7.1 rows and the 17 II-OPR-06 rows of the baseline architecture, compare with the record's 23 matrix rows (concern name) and 17 reproduction rows (first seven cells) | 0 | 20 of 23 concern names identical; 17 of 17 failure rows identical |
| 7 | `git log -n3 --format=%h <baseline> -- <record path>` | 0 | `a6e3a6e63`, `3a3bfcb70` |

Grep commands (outside the table; each was run from the repository root on the baseline tree):

```text
grep -rnE '^\s*(from|import) (agents|applications)\b' intergrax --include=*.py        -> exit 1, 0 lines
grep -rnE '^\s*(from|import) applications\b' agents --include=*.py                    -> exit 1, 0 lines
grep -rnE '^class [A-Za-z]*Recovery[A-Za-z]*(Controller|Manager|Engine|Orchestrator|Service)\b' intergrax agents --include=*.py   -> exit 0, 5 lines
grep -rnE 'class [A-Za-z]*(RecoveryController|RunStore|ExecutionStore|ExecutionRegistry)\b' intergrax agents --include=*.py        -> exit 0, 4 lines
grep -rnE '(run_id|execution_id)\s*(:\s*str\s*)?=\s*(f?"|str\()?.*(uuid[14]|uuid\.uuid)' intergrax agents --include=*.py          -> exit 0, 10 lines
grep -rnE 'class [A-Za-z]*(PermissionAuthority|PolicyEngine|BudgetLedger|RunBudgetLedger)\b' intergrax agents --include=*.py      -> exit 0, 7 lines
```

## 4. Oracle results

Producer results; neither is a runtime proof or an independent review.

- Positive oracle ("every concern has one accountable owner, or an explicit blocking ownership decision before implementation"): PASS (documentary, producer result). 23 of 23 §7.1 rows have one accountable owner that matches the architecture cell (section 2.1); rows 9 (message-extension owner, W1) and 23 (record-only until adoption, F-W0A-10) carry the explicit decision; the 17 II-OPR-06 rows are identical to the architecture (section 2.2); the four named overlaps (AHI, ERI, AW, Self-Healing) hold against current sources (section 2.3). The accepted record's own positive-oracle line ("rows 9, 23") agrees with the closure matrix line 31.
- Negative oracle ("no duplicate execution identity, store, recovery or control authority; no invented owner resolution"): PASS (documentary, producer result), with observations and without a claim about runtime.
  - Documentary: the accepted record's negative-qualification table rejects the nine competing mechanisms (execution identity, store, recovery controller, RunBudget ledger, permission authority, validation authority, second control plane, unauthorized adaptation, unsubstantiated ownership resolution = BLOCK). No owner is assigned to row 9 or to the II-OPR-06 classes beyond the architecture text (17 of 17 identical), so no owner resolution is invented.
  - Dependency direction: 0 imports of `agents`/`applications` from `intergrax/` and of `applications` from `agents/` (both greps exit 1).
  - Recovery authority: 5 `*Recovery*` service classes. Four are in `intergrax/autonomous_work/` (`WorkerRecovery*`, the worker-level recovery that row 17 and AW line 573 assign to Autonomous Work) and one is `FanOutPartialRecoveryService` in `intergrax/runtime/execution/` (Execution). No second recovery controller outside those two owners was found by this pattern.
  - Execution identity and store: the run/execution-id minting scan returned 10 sites and the store/registry scan 4 classes. I read `fastapi_core/runs/store_memory.py` (in-memory `RunStore`, documented for development, tests and dry-run), `store_runtime.py` (dry-run `RuntimeRunStore`) and `runtime_request_bridge.py` (fallback `run_id` for a legacy `RuntimeAnswer`); the remaining sites (HTTP correlation header, qualification, enterprise-audit sandbox, ADAS search runs, CodeCraft runs, prevention recommendation run) were classified by name only. None was shown to be a second authoritative execution root, and none was shown not to be one; see O-4. These existed before and independently of this package and are inputs for the W1 admission and store-inventory audits the accepted record already lists (negative table, rows "Duplicate execution identity" and "Duplicate authoritative store").
  - Budget and permission: `ExecutionBudgetLedger` is one protocol under `intergrax/runtime/execution/budget/` with an in-memory and a durable implementation (one ledger family). Four `*PolicyEngine` classes exist (`runtime/agent_governance`, `runtime/policy` x2, `runtime/replay`); I did not judge them (O-4).
- Closure-matrix negatives for II-W0-04 (`II-W0-A_CLOSURE_MATRIX.md` line 40, "Duplicate identity/store/recovery/budget/permission planes"; result "negative qualification REJECT"): PASS (documentary, producer result). The five planes are rejected in the accepted record's negative table (rows 1, 8 and 22, 17, 13, 12); the architecture rows and the supporting overlap rules still say so at the baseline (Intelligence lines 497, 509, 508, 513, 504, 518); the code scan above found no parallel recovery or budget ledger and left identity, store and permission as the W1 audit items in O-4.

## 5. Spec Regression and Risk/rollback

- Spec Regression (UEA, Nexus, domain contracts, dependency rules): UEA unchanged (`dc99950e...`); Nexus remains "private to Execution" (row 6, line 502); domain owners (AHI, ERI, AW, ERL, Diagnostics) drifted only in status wording and banners, no ownership text; dependency rules hold (0 reverse imports, section 4). Producer result.
- Risk and rollback: this record adds one document and no runtime change; if an ownership allocation is disputed, withdraw the allocation and request owner resolution (spec rollback), and drop this file; no status moves back or forth.

## 6. Observations on the accepted record (non-blocking; the record is not edited)

- O-1 (row 23): the record names the owner "Proposed Platform Architecture owner" with "no runtime owner until adoption" (F-W0A-10). The closure counts this as one of the two "explicit blocking decisions", although the owner cell is a named but not yet adopted owner. Not a defect; adoption is a W0-05/06 matter.
- O-2 (concern wording): rows 12, 13 and 22 abbreviate the §7.1 concern name ("Principal, policy, permissions and approvals"; "RunBudget accounting and enforcement", dropping reservations, consumption and release/reconciliation; "Facts, receipts and evidence"). The owner cells are unaffected.
- O-3 (row 10): the record's "Decision authority" cell says Governance decides tool permission; §7.1 row 10 (line 506) does not say so itself, the control flow does (§7.3, line 562, ToolRuntime checks effect permission with Governance). Binding is real but sits in §7.3, and the record cites it ("§7.1 row 10; §7.3 sequence").
- O-4 (code scan, not a record defect): items for the W1 owner audit (IIS-W1-04): the 10 run-id mint sites and the `RunStore` pair in `fastapi_core/runs`, and the four `*PolicyEngine` classes, none judged here.
- O-5 (editorial): the overlap row "AHI / AHE" uses a label absent from the architecture (section 2.3).

## 7. Carried accepted limitations and deferred duties

Carried non-blocking, source `II-W0-A_CLOSURE_MATRIX.md` lines 13-18:

- F-W0A-43: premature older-candidate publication; resolved with history preserved (corrective publication `a6e3a6e631d1e72aaeb779a189fa331fc5542938`).
- F-W0A-44: itemized evidence limitations (BOM/CRLF exports, workspace preservation not independently proven, historical Q07 at `a6e3a6e` 1894/45/1w); partially resolved. The CRLF/LF difference met in section 1.2 is the same class.
- F-W0A-45: historical non-reconstructable qualification-binding limitation.
- F-W0A-46, F-W0A-47: resolved through immutable Git reconstruction.
- F-W0A-48: resolved through subsequent independent checks.
- F-W0A-10 (accepted record, row 23): record-only acceptance pending W0-05/06 adoption; W1 deferral of the row 9 message-extension owner.

Deferred runtime duties (X-22): the documentary closure carries no runtime test of ownership. Runtime and executable verification (admission audit, store inventory, recovery routing tests, budget integration, permission negative suite, topology validator audit, owner audit, AHI promotion gates, and the row 9 message-extension owner) is deferred to IIS-W1-04 and IIS-W4-04. Nothing in this record claims it as satisfied. O-4 is carried to IIS-W1-04 as an input.

## 8. Limitations of this re-verification

Source comparisons are textual and read the blobs at one baseline; the five drifted supplementary sources were judged on the changed lines, not re-read in full. The code scans are pattern-based and read three of the ten mint sites. Documents cited by the record but not pinned (ERL beyond the banner, Memory, Capacity) were not compared. The register row and the closure matrix were read, not edited; no status cell, gate, closure or qualification status was changed. `origin/development` advances continuously (it moved between the first fetch and branch creation of this work); this record binds to the baseline SHA in section 1 only.

## 9. Independent review: PENDING

A party other than the producer of this record must review it. No review result is claimed here.
